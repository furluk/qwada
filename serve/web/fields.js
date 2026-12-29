"use strict";
// Form fields of the setup page and the settings dialog. Each writes one value of the settings and calls `changed`; an empty
// one means automatic.
function formFields(changed) {
  function el(tag, props = {}, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null) continue;
      if (k === "data") Object.assign(e.dataset, v); else if (k in e && k !== "list") e[k] = v; else e.setAttribute(k, v);
    }
    e.append(...kids.filter(k => k !== null && k !== undefined));
    return e;
  }
  const gib = v => `${v >= 10 ? Math.round(v) : v.toFixed(1)} GiB`;
  const count = n => n >= 1048576 ? `${n / 1048576}M` : n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : n.toLocaleString("en");

  const field = (label, input, note) => el("label", { className: "fd" }, el("span", { textContent: label }), input, note ? el("small", { textContent: note }) : null);
  function number(target, name, o = {}) {
    const i = el("input", { type: "number", min: o.min ?? 0, max: o.max, step: o.step ?? 1, placeholder: o.auto || "", required: !o.auto });
    const k = o.unit || 1;
    i.value = target[name] === null ? "" : target[name] / k;
    i.oninput = () => { if (i.checkValidity()) { target[name] = i.value === "" ? null : o.exact ? Number(i.value) : Math.round(Number(i.value) * k); changed(); } };
    if (o.auto) i.dataset.auto = o.path || "";
    return i;
  }
  function select(target, name, options, o = {}) {
    const s = el("select", {}, ...options.map(([v, text]) => el("option", { value: JSON.stringify(v), textContent: text })));
    const now = JSON.stringify(target[name]);
    if (![...s.options].some(x => x.value === now)) s.append(el("option", { value: now, textContent: typeof target[name] === "number" ? count(target[name]) : String(target[name]) }));
    s.value = now;
    s.onchange = () => { target[name] = JSON.parse(s.value); changed(); };
    if (o.path) s.dataset.auto = o.path;
    return s;
  }
  function check(target, name, label, note) {
    const i = el("input", { type: "checkbox", checked: target[name] });
    i.onchange = () => { target[name] = i.checked; changed(); };
    return el("label", { className: "su-ck wide" }, i, el("span", {}, label, note ? el("small", { textContent: note }) : null));
  }
  const contexts = m => {
    const out = [];
    for (let n = 8192; n <= m.max_context; n *= 2) out.push([n, `${count(n)} tokens`]);
    return out;
  };
  const imageSizes = m => [[0, "No images"], ...[1024, 2048, 3080, 4096, 8192, 16384].filter(n => n <= m.image_tokens && (n !== 3080 || m.image_tokens === 3080)).map(n => [n, count(n)])];

  // what the settings take: one stacked bar, a mark for what is free now, a legend
  const COLORS = { "Experts": "#78EACD", "n-gram table": "#81B8FF", "Long conversations (K/V)": "#D0ACFF", "K/V": "#D0ACFF", "Conversation cache": "#F3C6AA",
                   "Image encoder": "#F2A8D2", "Engine and server": "#A9B9CB", "Weights and buffers": "#A9B9CB", "Kept free": "#58718B" };
  function bar(name, uses, all, free) {
    const sum = uses.reduce((a, u) => a + u[1], 0), scale = Math.max(sum, all);
    return el("div", { className: "su-bar" }, el("p", {}, el("span", { textContent: name }), el("span", {}, el("b", { textContent: gib(sum) }), ` of ${gib(all)}`)),
      el("div", { className: "su-track" }, ...uses.map(u => el("i", { style: `width:${u[1] / scale * 100}%;background:${COLORS[u[0]]}`, title: `${u[0]}: ${gib(u[1])}` })),
        free === undefined ? null : el("u", { style: `left:${Math.min(free / scale * 100, 99.5)}%`, title: `Free now: ${gib(free)}` })),
      el("div", { className: "su-leg" }, ...uses.map(u => el("span", { style: `--c:${COLORS[u[0]]}`, textContent: `${u[0]} ${gib(u[1])}` }))));
  }
  const STATUS = { ok: "Fits", close: "Needs more free RAM", over: "Does not fit" };
  return { el, gib, count, field, number, select, check, contexts, imageSizes, bar, STATUS };
}
