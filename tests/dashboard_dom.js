// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// A minimal DOM for running the perf dashboard's page script in node, without
// a browser: elements and text, attributes, events, the light theme's CSS
// variables, location.hash and history. tests/test_dashboard.py renders
// pages with it:
//
//   const { loadPage } = require("./dashboard_dom.js");
//   const page = loadPage(fs.readFileSync("dashboard.html", "utf8"), "#/?base=roofline");
//   page.text(page.view)               // what the page shows
//   page.click(page.find(n => ...))    // a button, a row
//   page.go("#/op/swiglu")             // another route
"use strict";
const vm = require("vm");

class TextNode {
  constructor(data) { this.data = String(data); this.parentNode = null; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
}

class Element {
  constructor(doc, tag, ns) {
    this.ownerDocument = doc;
    this.tagName = String(tag).toLowerCase();
    this.namespaceURI = ns || null;
    this.childNodes = [];
    this.parentNode = null;
    this.attrs = {};
    this.listeners = {};
    this.style = {};
    this.dataset = {};
    this.hidden = false;
  }
  get className() { return this.attrs.class || ""; }
  set className(v) { this.attrs.class = String(v); }
  get classList() {
    const names = () => this.className.split(/\s+/).filter(Boolean);
    return {
      contains: c => names().includes(c),
      add: c => { if (!names().includes(c)) this.className = [...names(), c].join(" "); },
      remove: c => { this.className = names().filter(n => n !== c).join(" "); },
    };
  }
  get id() { return this.attrs.id || ""; }
  get type() { return this.attrs.type || ""; }
  get value() { return this._value !== undefined ? this._value : (this.attrs.value || ""); }
  set value(v) { this._value = String(v); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn); }
  dispatch(type, init) {
    const ev = Object.assign({ type, target: this, clientX: 0, clientY: 0, preventDefault() {}, stopPropagation() {} }, init);
    for (const fn of (this.listeners[type] || []).slice()) fn(ev);
  }
  appendChild(c) {
    if (!(c instanceof Element || c instanceof TextNode)) throw new TypeError("appendChild: not a node");
    if (c.parentNode) c.parentNode.removeChild(c);
    c.parentNode = this;
    this.childNodes.push(c);
    return c;
  }
  removeChild(c) {
    const i = this.childNodes.indexOf(c);
    if (i >= 0) this.childNodes.splice(i, 1);
    c.parentNode = null;
    return c;
  }
  replaceChildren(...kids) {
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    // As in a browser, anything but a node becomes text (null too: "null").
    for (const k of kids) this.appendChild(k instanceof Element || k instanceof TextNode ? k : new TextNode(String(k)));
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  after(n) {
    const p = this.parentNode;
    if (n.parentNode) n.parentNode.removeChild(n);
    p.childNodes.splice(p.childNodes.indexOf(this) + 1, 0, n);
    n.parentNode = p;
  }
  get nextSibling() {
    const p = this.parentNode;
    return p ? p.childNodes[p.childNodes.indexOf(this) + 1] || null : null;
  }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get children() { return this.childNodes.filter(c => c instanceof Element); }
  get textContent() { return this.childNodes.map(c => c.textContent).join(""); }
  set textContent(v) { this.replaceChildren(); if (v != null && v !== "") this.appendChild(new TextNode(v)); }
  // Selectors: "tag", ".class", "tag.class.other".
  matches(sel) {
    const [tag, ...classes] = sel.split(".");
    return (!tag || this.tagName === tag.toLowerCase()) && classes.every(c => this.classList.contains(c));
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = n => { for (const c of n.children) { if (c.matches(sel)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  getBoundingClientRect() { return { left: 0, top: 0, right: 560, bottom: 230, width: 560, height: 230 }; }
  focus() { this.ownerDocument.activeElement = this; }
  blur() { if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = null; }
  setSelectionRange() {}
}

// The page's light-theme CSS variables: the first ".viz-root { ... }" block.
function cssVars(html) {
  const block = html.slice(html.indexOf(".viz-root {"), html.indexOf("}", html.indexOf(".viz-root {")));
  const vars = {};
  for (const m of block.matchAll(/(--[\w-]+):\s*([^;]+);/g)) vars[m[1]] = m[2].trim();
  return vars;
}

// Runs the rendered page's script (render.py's output) at `hash`.
function loadPage(html, hash) {
  const between = (start, end) => { const i = html.indexOf(start) + start.length; return html.slice(i, html.indexOf(end, i)); };
  const data = between('id="data">', "</script>");
  const script = between("<script>\n", "</script>");
  const vars = cssVars(html);
  const byId = {};
  const document = {
    activeElement: null,
    createElement: tag => new Element(document, tag),
    createElementNS: (ns, tag) => new Element(document, tag, ns),
    createTextNode: s => new TextNode(s),
    getElementById: id => {
      if (!byId[id]) { byId[id] = new Element(document, "div"); byId[id].setAttribute("id", id); }
      return byId[id];
    },
  };
  document.documentElement = new Element(document, "html");
  document.getElementById("data").textContent = data;
  const location = { hash: hash || "" };
  const winListeners = {};
  const window = {
    innerWidth: 1440, innerHeight: 900,
    addEventListener: (type, fn) => { (winListeners[type] = winListeners[type] || []).push(fn); },
    scrollTo() {},
  };
  const history = {
    pushState: (s, t, h) => { location.hash = h; },
    replaceState: (s, t, h) => { location.hash = h; },
  };
  const sandbox = {
    document, window, location, history, URLSearchParams, console, setTimeout, clearTimeout,
    getComputedStyle: () => ({ getPropertyValue: name => vars[name] || "" }),
    matchMedia: () => ({ matches: false, addEventListener() {} }),
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox, { filename: "dashboard.html" });
  const page = {
    document, location,
    get view() { return document.getElementById("view"); },
    get filters() { return document.getElementById("filters"); },
    // Another route, as following a link or the back button does.
    go(h) { location.hash = h; for (const fn of winListeners.hashchange || []) fn(); },
    click(node) { node.dispatch("click"); },
    // Every element under `root` (default: the view and the filters) that
    // `pred` accepts.
    findAll(pred, root) {
      const out = [];
      const walk = n => { for (const c of n.children) { if (pred(c)) out.push(c); walk(c); } };
      for (const r of root ? [root] : [page.filters, page.view]) walk(r);
      return out;
    },
    find(pred, root) { return page.findAll(pred, root)[0] || null; },
    button(text) { return page.find(n => n.tagName === "button" && n.textContent === text); },
    text(node) { return node.textContent; },
    // The tree as text, one element per line: to compare two renderings.
    serialize(node, depth = 0) {
      if (node instanceof TextNode) return "  ".repeat(depth) + JSON.stringify(node.data) + "\n";
      const attrs = Object.keys(node.attrs).sort().map(k => ` ${k}=${JSON.stringify(node.attrs[k])}`).join("");
      return "  ".repeat(depth) + `<${node.tagName}${attrs}${node.hidden ? " hidden" : ""}>\n`
        + node.childNodes.map(c => page.serialize(c, depth + 1)).join("");
    },
  };
  return page;
}

module.exports = { loadPage, Element, TextNode };
