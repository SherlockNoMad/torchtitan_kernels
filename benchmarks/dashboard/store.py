# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where bench.py runs are kept: an S3 bucket, or any store that speaks S3.

A store is an ``s3://bucket[/prefix]`` URL; boto3 finds the endpoint and the
credentials the usual way (``~/.aws/config``, ``AWS_*`` variables). Each run is
one object, ``<prefix>/runs/<date>/<started>-<run id>.json``, written only if
the key is new: any number of runners upload at once, and none overwrites
another. Since a run never changes, reading caches each one on disk
(``~/.cache/torchtitan_kernels/bench_store``) and fetches only new runs.
``render.py`` reads every run in the store::

    python benchmarks/bench.py --all --upload s3://bucket/prefix
    python benchmarks/dashboard/store.py upload run.json --store s3://bucket/prefix
    python benchmarks/dashboard/store.py list s3://bucket/prefix
    python benchmarks/dashboard/render.py s3://bucket/prefix

Without a URL, each takes the store from ``$TORCHTITAN_KERNELS_BENCH_STORE``.
"""

import argparse
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = "TORCHTITAN_KERNELS_BENCH_STORE"
CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "torchtitan_kernels"
    / "bench_store"
)


def resolve(url: str | None) -> str:
    """The store URL, from the argument or ``$TORCHTITAN_KERNELS_BENCH_STORE``."""
    url = url or os.environ.get(ENV)
    if not url:
        raise ValueError(f"no store: pass an s3://bucket[/prefix] URL or set ${ENV}")
    parse(url)
    return url


def parse(url: str) -> tuple[str, str]:
    """``s3://bucket/a/b`` -> ``("bucket", "a/b")``."""
    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    if not url.startswith("s3://") or not bucket:
        raise ValueError(f"a store is an s3://bucket[/prefix] URL, not {url!r}")
    return bucket, prefix.strip("/")


def _client():
    import boto3
    from botocore.config import Config

    # Path-style addressing: S3-compatible stores support it, not always the
    # virtual-hosted style.
    return boto3.client("s3", config=Config(s3={"addressing_style": "path"}))


def _key(prefix: str, *parts: str) -> str:
    return "/".join(p for p in (prefix, *parts) if p)


def upload(run: dict, url: str, client=None) -> str:
    """Write ``run`` (``bench.py --json``'s format) as a new object; return
    its URL. Fails, rather than overwrite, if the key exists."""
    bucket, prefix = parse(url)
    (src,) = run["sources"].values()
    stamp = src["started"].replace(":", "").replace("+0000", "Z")
    run_id = src.get("run_id") or uuid.uuid4().hex[:8]
    key = _key(prefix, "runs", src["started"][:10], f"{stamp}-{run_id}.json")
    (client or _client()).put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(run).encode(),
        ContentType="application/json",
        IfNoneMatch="*",
    )
    return f"s3://{bucket}/{key}"


def keys(url: str, client=None) -> list[str]:
    """The keys of every run in the store, oldest first."""
    bucket, prefix = parse(url)
    client = client or _client()
    found = set()  # a listing may repeat a key
    pages = client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=_key(prefix, "runs") + "/"
    )
    for page in pages:
        found.update(o["Key"] for o in page.get("Contents", []))
    return sorted(k for k in found if k.endswith(".json"))


def runs(url: str, client=None, cache: Path | None = CACHE) -> list[dict]:
    """Every run in the store, oldest first. Runs never change, so each is
    downloaded once into ``cache`` (``None``: no cache)."""
    bucket, _ = parse(url)
    client = client or _client()

    def read(key: str) -> dict:
        path = cache / bucket / key if cache else None
        if path and path.exists():
            return json.loads(path.read_bytes())
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
            tmp.write_bytes(body)
            tmp.replace(path)
        return json.loads(body)

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(read, keys(url, client)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upload", help="upload bench.py --json runs")
    up.add_argument("runs", type=Path, nargs="+")
    up.add_argument("--store", help=f"s3://bucket[/prefix] (default: ${ENV})")
    ls = sub.add_parser("list", help="list the runs in a store")
    ls.add_argument("store", nargs="?", help=f"s3://bucket[/prefix] (default: ${ENV})")
    args = parser.parse_args()
    try:
        url = resolve(args.store)
    except ValueError as e:
        parser.error(str(e))
    if args.command == "upload":
        for path in args.runs:
            print(upload(json.loads(path.read_text()), url))
    else:
        bucket, _ = parse(url)
        for key in keys(url):
            print(f"s3://{bucket}/{key}")


if __name__ == "__main__":
    sys.exit(main())
