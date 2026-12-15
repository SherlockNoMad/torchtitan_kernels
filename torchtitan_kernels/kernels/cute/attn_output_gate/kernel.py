"""Attention output gate, forward and backward, in CuTe DSL (nvidia-cutlass-dsl 4.8), bitwise equal
to eager PyTorch (problem/reference.py):

    forward(out_THV, gate_THV)           -> out_TD = (out_THV * sigmoid(gate_THV)).reshape(T, H * V)
    backward(out_THV, gate_THV, grad_TD) -> (grad_out_THV, grad_gate_THV)

Eager rounding points (ATen CUDA kernels, bf16 in/out, fp32 opmath; t = grad_TD.view(T, H, V)):
    s        = bf16(1.0f / (1.0f + expf(-g)))          sigmoid_kernel_cuda
    out      = bf16(float(o) * float(s))               mul
    grad_out = bf16(float(t) * float(s))               mul backward wrt out
    a        = bf16(float(t) * float(o))               mul backward wrt sigmoid(gate)
    grad_g   = bf16(bf16(a * bf16(1 - s)) * s)         sigmoid_backward: a * (1 - b) * b in c10::BFloat16

How the kernels produce the same bits. Every claim below is checked over its entire input domain on
the GPU by exhaustive_check.py, which runs this file's own device helpers against torch:
  * Each bf16 x bf16 -> bf16 product above is mul.rn.bf16x2 (_mul2). The exact product of two bf16
    fits in fp32, so fp32 mul + cvt.rn.bf16 rounds the exact product once, which is what
    mul.rn.bf16x2 does (all 2^32 operand pairs vs torch.mul, NaN -> 0x7fff included).
  * bf16(1 - s) is fma.rn.bf16x2(s, -1, 1) (_one_minus2); the whole grad_g chain is checked on all
    2^32 (a, s) pairs vs torch.ops.aten.sigmoid_backward.
  * sigmoid has a 16-bit input. _sigmoid2_exact is ATen's formula: libdevice expf
    (cute.math.exp, fastmath=False), add.rn, rcp.rn (== IEEE 1/x), cvt.rn.bf16x2 (all 2^16 inputs).
    _sigmoid2_fast is bf16(rcp.approx(1 + ex2.approx(g * -log2(e)))): equal to torch.sigmoid for
    every bf16 g >= -87 and every NaN (on sm_103; it differs only at g = -87.5, -88, -88.5). A
    thread uses it when the NaN-ignoring min.bf16x2 of all its gate values is >= _FAST_MIN (both
    halves), otherwise the exact path; archs other than _FAST_ARCHS always use the exact path.
No FMA contraction (every fp32 op is an explicit .rn op) and no ftz on any value that reaches an
output (ex2.approx.ftz only sees |g * log2(e)| inputs whose flush does not change 1 + e).

Layout and launch: rows r = t * H + h of V elements; out, grad and the outputs have rows at r * V,
gate rows are at r * S (gate stride (H * S, S, 1)). A CTA is bx x by threads with bx = min(V / 8,
threads) column vectors of 8 bf16 (16 B) and by = threads // bx row slots; thread (x, y) of CTA
(i, j) handles column vector j * bx + x of rows (i * U + u) * by + y, u < U. No integer division.
Forward: 256 threads, U = 1; backward: 1024 threads, U = 1 (tuned at T=16384 H=16 V=256, GB300).
Loads are ld.global.nc.v4 (L1-allocating beat L1::no_allocate by ~4% here), stores st.global.v4.
T, H, V and S are runtime values: one compile per (entry point, device), cached in-process, called
through TVM-FFI on torch's current stream (CUDA-graph capturable, no host sync). TVM-FFI checks
dtype, rank, shape agreement, unit inner strides, out/grad row strides and 16-byte base alignment;
_check covers the rest of the contract.
"""

import struct

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_FWD_CFG = (256, 1)  # (threads per CTA, rows per thread)
_BWD_CFG = (1024, 1)
_FAST_MIN = -64.0  # fast sigmoid is exact for every bf16 g >= -87 (and NaN); this keeps a margin
_FAST_ARCHS = {(10, 3)}  # archs where exhaustive_check.py verified _sigmoid2_fast
_FAST_MIN_PTX = "0f" + struct.pack(">f", _FAST_MIN).hex().upper()
_I32_MAX = 2**31 - 1


def _vals(args, loc, ip):
    return [a.ir_value(loc=loc, ip=ip) for a in args]


def _asm1(ty, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ty, _vals(args, loc, ip), text, cons,
        has_side_effects=side, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


def _asmN(tys, args, text, cons, loc, ip, side=False):
    st = ir.Type.parse("!llvm.struct<(" + ", ".join(str(t) for t in tys) + ")>")
    res = llvm.inline_asm(
        st, _vals(args, loc, ip), text, cons,
        has_side_effects=side, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return [llvm.extractvalue(t, res, [k], loc=loc, ip=ip) for k, t in enumerate(tys)]


@dsl_user_op
def _ld_v4(addr, pred, *, loc=None, ip=None):
    """16 B load of 4 packed bf16 pairs (zeros when pred == 0)."""
    r = _asmN([T.i32()] * 4, [Int64(addr), Int32(pred)],
              "{ .reg .pred p; setp.ne.b32 p, $5, 0;\n"
              "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;\n"
              "@p ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4]; }",
              "=r,=r,=r,=r,l,r", loc, ip)
    return [Uint32(v) for v in r]


@dsl_user_op
def _st_v4(addr, w, pred, *, loc=None, ip=None):
    """16 B store of 4 packed bf16 pairs (skipped when pred == 0)."""
    _asm1(None, [Int64(addr)] + [Uint32(x) for x in w] + [Int32(pred)],
          "{ .reg .pred p; setp.ne.b32 p, $5, 0;\n"
          "@p st.global.v4.b32 [$0], {$1, $2, $3, $4}; }",
          "l,r,r,r,r,r", loc, ip, side=True)


@dsl_user_op
def _mul2(a, b, *, loc=None, ip=None):
    """bf16x2 product, one rounding (== bf16(float(a) * float(b)) per half)."""
    return Uint32(_asm1(T.i32(), [Uint32(a), Uint32(b)], "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", loc, ip))


@dsl_user_op
def _one_minus2(s, *, loc=None, ip=None):
    """bf16x2 1 - s, one rounding (== bf16(1.0f - float(s)) per half)."""
    return Uint32(_asm1(T.i32(), [Uint32(s)],
                        "{ .reg .b32 m, o; mov.b32 m, 0xbf80bf80; mov.b32 o, 0x3f803f80;\n"
                        "fma.rn.bf16x2 $0, $1, m, o; }", "=r,r", loc, ip))


@dsl_user_op
def _min2(a, b, *, loc=None, ip=None):
    """bf16x2 minimum (a NaN operand is ignored)."""
    return Uint32(_asm1(T.i32(), [Uint32(a), Uint32(b)], "min.bf16x2 $0, $1, $2;", "=r,r,r", loc, ip))


@dsl_user_op
def _fast_ok(m, *, loc=None, ip=None):
    """1 if both halves of bf16x2 m are >= _FAST_MIN (a NaN half fails), else 0."""
    return Int32(_asm1(T.i32(), [Uint32(m)],
                       "{ .reg .f32 l, h; .reg .pred p, q;\n"
                       "shl.b32 l, $1, 16; and.b32 h, $1, 0xffff0000;\n"
                       f"setp.ge.f32 p, l, {_FAST_MIN_PTX}; setp.ge.and.f32 q, h, {_FAST_MIN_PTX}, p;\n"
                       "selp.b32 $0, 1, 0, q; }", "=r,r", loc, ip))


@dsl_user_op
def _sigmoid2_fast(g, *, loc=None, ip=None):
    """bf16x2 sigmoid on the MUFU path; equals ATen's for every bf16 g >= -87 and NaN (sm_103)."""
    return Uint32(_asm1(T.i32(), [Uint32(g)],
                        "{ .reg .f32 xl, xh, al, ah, el, eh, dl, dh, rl, rh;\n"
                        "shl.b32 xl, $1, 16; and.b32 xh, $1, 0xffff0000;\n"
                        "mul.rn.f32 al, xl, 0fBFB8AA3B; mul.rn.f32 ah, xh, 0fBFB8AA3B;\n"
                        "ex2.approx.ftz.f32 el, al; ex2.approx.ftz.f32 eh, ah;\n"
                        "add.rn.f32 dl, el, 0f3F800000; add.rn.f32 dh, eh, 0f3F800000;\n"
                        "rcp.approx.ftz.f32 rl, dl; rcp.approx.ftz.f32 rh, dh;\n"
                        "cvt.rn.bf16x2.f32 $0, rh, rl; }", "=r,r", loc, ip))


@dsl_user_op
def _lo(w, *, loc=None, ip=None):
    """fp32 value of the low bf16 of a packed pair."""
    return Float32(_asm1(T.f32(), [Uint32(w)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def _hi(w, *, loc=None, ip=None):
    """fp32 value of the high bf16 of a packed pair."""
    return Float32(_asm1(T.f32(), [Uint32(w)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip))


@dsl_user_op
def _rcp_one_plus_pack(eh, el, *, loc=None, ip=None):
    """bf16x2 {1 / (1 + eh), 1 / (1 + el)} with IEEE add and division (rcp.rn)."""
    return Uint32(_asm1(T.i32(), [Float32(eh), Float32(el)],
                        "{ .reg .f32 dl, dh, rl, rh;\n"
                        "add.rn.f32 dh, $1, 0f3F800000; add.rn.f32 dl, $2, 0f3F800000;\n"
                        "rcp.rn.f32 rh, dh; rcp.rn.f32 rl, dl;\n"
                        "cvt.rn.bf16x2.f32 $0, rh, rl; }", "=r,f,f", loc, ip))


def _sigmoid2_exact(g):
    """bf16x2 sigmoid, ATen's formula bf16(1.0f / (1.0f + expf(-g)))."""
    el = cute.math.exp(-_lo(g), fastmath=False)
    eh = cute.math.exp(-_hi(g), fastmath=False)
    return _rcp_one_plus_pack(eh, el)


def _rows(nrows, nvr, row_stride_g, U):
    """(pred, dense byte offset, gate byte offset) for each of this thread's U rows."""
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_dim()
    bid, cid, _ = cute.arch.block_idx()
    r0 = bid * by * U + ty
    c = cid * bx + tx  # column vector
    col_ok = c < nvr
    col = Int64(c) * 16
    out = []
    for u in range(U):  # plain Python helper: unrolled at trace time
        r = r0 + u * by
        out.append((Int32((r < nrows) & col_ok), Int64(r) * (nvr * 16) + col, Int64(r) * row_stride_g + col))
    return out


def _gate_min(loads):
    gates = [w for ld in loads for w in ld[1]]
    m = gates[0]
    for w in gates[1:]:
        m = _min2(m, w)
    return m


def _fwd_body(sig, py, rows, loads):
    for (pred, dense, _), (ow, gw) in zip(rows, loads):
        _st_v4(py + dense, [_mul2(ow[k], sig(gw[k])) for k in range(4)], pred)


def _bwd_body(sig, pgo, pgg, rows, loads):
    for (pred, dense, _), (ow, gw, tw) in zip(rows, loads):
        rgo = []
        rgg = []
        for k in range(4):
            s = sig(gw[k])
            rgo.append(_mul2(tw[k], s))
            a = _mul2(tw[k], ow[k])
            v = _mul2(a, _one_minus2(s))
            rgg.append(_mul2(v, s))
        _st_v4(pgo + dense, rgo, pred)
        _st_v4(pgg + dense, rgg, pred)


@cute.kernel
def _fwd_kernel(o: cute.Tensor, g: cute.Tensor, y: cute.Tensor, nrows: Int32, nvr: Int32,
                row_stride_g: Int64, U: cutlass.Constexpr, fast: cutlass.Constexpr):
    po = o.iterator.toint()
    pg = g.iterator.toint()
    py = y.iterator.toint()
    rows = _rows(nrows, nvr, row_stride_g, U)
    loads = [(_ld_v4(po + dense, pred), _ld_v4(pg + gate, pred)) for pred, dense, gate in rows]
    if cutlass.const_expr(fast):
        if _fast_ok(_gate_min(loads)) != 0:
            _fwd_body(_sigmoid2_fast, py, rows, loads)
        else:
            _fwd_body(_sigmoid2_exact, py, rows, loads)
    else:
        _fwd_body(_sigmoid2_exact, py, rows, loads)


@cute.kernel
def _bwd_kernel(o: cute.Tensor, g: cute.Tensor, t: cute.Tensor, go: cute.Tensor, gg: cute.Tensor,
                nrows: Int32, nvr: Int32, row_stride_g: Int64, U: cutlass.Constexpr, fast: cutlass.Constexpr):
    po = o.iterator.toint()
    pg = g.iterator.toint()
    pt = t.iterator.toint()
    pgo = go.iterator.toint()
    pgg = gg.iterator.toint()
    rows = _rows(nrows, nvr, row_stride_g, U)
    loads = [(_ld_v4(po + dense, pred), _ld_v4(pg + gate, pred), _ld_v4(pt + dense, pred))
             for pred, dense, gate in rows]
    if cutlass.const_expr(fast):
        if _fast_ok(_gate_min(loads)) != 0:
            _bwd_body(_sigmoid2_fast, pgo, pgg, rows, loads)
        else:
            _bwd_body(_sigmoid2_exact, pgo, pgg, rows, loads)
    else:
        _bwd_body(_sigmoid2_exact, pgo, pgg, rows, loads)


def _launch_cfg(o, g, threads, U):
    nrows = o.shape[0] * o.shape[1]
    nvr = o.shape[2] // 8
    bx = cutlass.min(nvr, threads)
    by = threads // bx
    grid = [(nrows + by * U - 1) // (by * U), (nvr + bx - 1) // bx, 1]
    return nrows, nvr, Int64(g.stride[1]) * 2, [bx, by, 1], grid


@cute.jit
def _fwd_launch(o: cute.Tensor, g: cute.Tensor, y: cute.Tensor, stream, fast: cutlass.Constexpr):
    threads, U = _FWD_CFG
    nrows, nvr, rsg, block, grid = _launch_cfg(o, g, threads, U)
    _fwd_kernel(o, g, y, nrows, nvr, rsg, U, fast).launch(
        grid=grid, block=block, max_number_threads=[threads, 1, 1], stream=stream)


@cute.jit
def _bwd_launch(o: cute.Tensor, g: cute.Tensor, t: cute.Tensor, go: cute.Tensor, gg: cute.Tensor, stream,
                fast: cutlass.Constexpr):
    threads, U = _BWD_CFG
    nrows, nvr, rsg, block, grid = _launch_cfg(o, g, threads, U)
    _bwd_kernel(o, g, t, go, gg, nrows, nvr, rsg, U, fast).launch(
        grid=grid, block=block, max_number_threads=[threads, 1, 1], stream=stream)


def _compile(name, device):
    sym = cute.sym_int
    t, h, v = sym(symbol="T"), sym(symbol="H"), sym(symbol="V")
    o_t, g_t, g_h, d_t = sym(), sym(), sym(), sym()
    bf = cutlass.BFloat16
    mk = cute.runtime.make_fake_tensor
    o = mk(bf, (t, h, v), stride=(o_t, v, 1), assumed_align=16)
    g = mk(bf, (t, h, v), stride=(g_t, g_h, 1), assumed_align=16)
    dense_thv = mk(bf, (t, h, v), stride=(o_t, v, 1), assumed_align=16)
    dense_td = mk(bf, (t, d_t), stride=(d_t, 1), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    fast = torch.cuda.get_device_capability(device) in _FAST_ARCHS
    with torch.cuda.device(device):
        if name == "fwd":
            fn = cute.compile(_fwd_launch, o, g, dense_td, stream, fast, options="--enable-tvm-ffi")
        else:
            fn = cute.compile(_bwd_launch, o, g, dense_td, dense_thv, dense_thv, stream, fast,
                              options="--enable-tvm-ffi")
    return fn.__tvm_ffi_object__()  # raw tvm_ffi.Function: skips the Python kwargs wrapper


_COMPILED = {}


def _kernel(name, dev):
    fn = _COMPILED.get((name, dev))
    if fn is None:
        fn = _COMPILED[(name, dev)] = _compile(name, dev)
    return fn


_BF16 = torch.bfloat16


def _contract_error(out_THV, gate_THV, grad_TD=None):
    """Why the inputs break the contract (slow path, only called once a cheap check failed)."""
    if out_THV.dtype != _BF16 or gate_THV.dtype != _BF16 or (grad_TD is not None and grad_TD.dtype != _BF16):
        return "attn_output_gate: all tensors must be bf16"
    if out_THV.dim() != 3 or gate_THV.shape != out_THV.shape:
        return (f"attn_output_gate: out {tuple(out_THV.shape)} and gate {tuple(gate_THV.shape)} must both be "
                "[T, H, V]")
    t, h, v = out_THV.shape
    if v % 8 or not out_THV.is_contiguous() or out_THV.stride(1) != v:
        return (f"attn_output_gate: out_THV must be contiguous with V % 8 == 0; got shape "
                f"{tuple(out_THV.shape)}, stride {out_THV.stride()}")
    sg = gate_THV.stride()
    if sg[2] != 1 or sg[1] < v or sg[1] % 8 or sg[0] != h * sg[1]:
        return (f"attn_output_gate: gate_THV stride {sg} must be (H * S, S, 1) with S >= V and S % 8 == 0")
    devs = {x.get_device() for x in (out_THV, gate_THV, grad_TD) if x is not None}
    if len(devs) != 1 or -1 in devs:
        return "attn_output_gate: all tensors must be on the same CUDA device"
    if t * h > _I32_MAX or h * sg[1] > _I32_MAX:
        return "attn_output_gate: T * H and H * S must fit in int32"
    if grad_TD is not None:
        return (f"attn_output_gate: grad_TD must be a contiguous [T, H * V] = [{t}, {h * v}] tensor; got "
                f"shape {tuple(grad_TD.shape)}, stride {grad_TD.stride()}")
    return "attn_output_gate: unsupported inputs"


def forward(out_THV, gate_THV):
    if out_THV.dim() != 3:
        raise ValueError(_contract_error(out_THV, gate_THV))
    t, h, v = out_THV.shape
    sg = gate_THV.stride()
    dev = out_THV.get_device()
    # TVM-FFI also checks dtypes, ranks, matching shapes, out's inner strides and 16-byte alignment.
    if (out_THV.dtype is not _BF16 or len(sg) != 3 or v & 7 or sg[1] & 7 or sg[1] < v or sg[0] != h * sg[1]
            or sg[2] != 1 or not out_THV.is_contiguous() or dev < 0 or gate_THV.get_device() != dev
            or t * h > _I32_MAX or h * sg[1] > _I32_MAX):
        raise ValueError(_contract_error(out_THV, gate_THV))
    y = torch.empty((t, h * v), dtype=_BF16, device=out_THV.device)
    if t * h * v:
        _kernel("fwd", dev)(out_THV, gate_THV, y)
    return y


def backward(out_THV, gate_THV, grad_TD):
    if out_THV.dim() != 3 or grad_TD.dim() != 2:
        raise ValueError(_contract_error(out_THV, gate_THV, grad_TD))
    t, h, v = out_THV.shape
    sg = gate_THV.stride()
    dev = out_THV.get_device()
    # TVM-FFI also checks dtypes, ranks, matching T/H/V, unit inner strides, grad's row stride ==
    # grad.shape[1] and 16-byte alignment.
    if (out_THV.dtype is not _BF16 or len(sg) != 3 or v & 7 or sg[1] & 7 or sg[1] < v or sg[0] != h * sg[1]
            or sg[2] != 1 or not out_THV.is_contiguous() or dev < 0 or gate_THV.get_device() != dev
            or t * h > _I32_MAX or h * sg[1] > _I32_MAX or grad_TD.shape[1] != h * v
            or not grad_TD.is_contiguous() or grad_TD.get_device() != dev):
        raise ValueError(_contract_error(out_THV, gate_THV, grad_TD))
    grad_out = torch.empty((t, h, v), dtype=_BF16, device=out_THV.device)
    grad_gate = torch.empty((t, h, v), dtype=_BF16, device=out_THV.device)
    if t * h * v:
        _kernel("bwd", dev)(out_THV, gate_THV, grad_TD, grad_out, grad_gate)
    return grad_out, grad_gate
