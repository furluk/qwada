"use strict";
// The speed test's charts: lines over the length of the prompt, bars by the kind of text. A color belongs to a number of requests.
const SLOT_COLOR = { 1: "#338ced", 2: "#d28e05", 3: "#00a888", 4: "#e76624", 5: "#9887ef", 6: "#e24d8b", 7: "#0aac23", 8: "#c050c0" };
const atOnce = n => n === 1 ? "1 request" : `${n} parallel requests`;
const chartNum = v => v === null || v === undefined ? "-" : v >= 100 ? Math.round(v).toLocaleString("en") : v >= 10 ? v.toFixed(1) : v.toFixed(2);

function charts(el) {
  const NS = "http://www.w3.org/2000/svg", W = 480, H = 230, L = 46, R = 52, T = 14, B = 26;
  const svg = (tag, props, ...kids) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(props)) e.setAttribute(k, v); e.append(...kids); return e; };
  function ticks(top) {
    let step = 10 ** Math.floor(Math.log10(top / 3));
    step *= [1, 2, 2.5, 5, 10].find(m => top / (step * m) <= 4.6);
    return Array.from({ length: Math.ceil(top / step - 1e-9) + 1 }, (_, i) => i * step);
  }
  const short = v => v >= 10000 ? `${v / 1000}K` : v.toLocaleString("en");
  const frame = (title, unit, plot, legend) => el("figure", { className: "ct" }, el("figcaption", {}, title, el("small", { textContent: unit })), plot,
    legend.length > 1 ? el("div", { className: "ct-leg" }, ...legend.map(([color, name]) => el("span", {}, color ? el("i", { className: "ct-key", style: `--c:${color}` }) : null, name))) : null);
  function grid(g, top) {
    const tk = ticks(top), Y = v => H - B - (H - B - T) * v / tk.at(-1);
    for (const v of tk) g.append(svg("line", { x1: L, x2: W - 8, y1: Y(v), y2: Y(v), stroke: v ? "var(--line-soft)" : "var(--raised)" }), svg("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, short(v)));
    return Y;
  }
  function tip(plot, show) {                                  // `show(event)`: what it says and where, or null
    const box = el("div", { className: "ct-tip", hidden: true });
    plot.append(box);
    plot.onpointermove = plot.onpointerdown = e => {
      const at = plot.getBoundingClientRect(), said = show((e.clientX - at.left) / at.width * W, (e.clientY - at.top) / at.height * H);
      box.hidden = !said;
      if (!said) return;
      box.replaceChildren(el("b", { textContent: said.title }), ...said.rows.map(([color, text]) => el("div", {}, el("i", { className: "ct-key", style: `--c:${color}` }), text)));
      const x = said.x / W * at.width;
      box.style.left = `${Math.max(0, Math.min(x + 12, at.width - box.offsetWidth))}px`; box.style.top = `${T}px`;
    };
    plot.onpointerleave = () => { box.hidden = true; show(null); };
  }

  // series: [{ slots, name, values: { length: value }, dashed }]
  function lines(title, unit, series, lengths, size) {
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}, ${unit}` });
    const Y = grid(g, Math.max(...series.flatMap(s => Object.values(s.values))) * 1.05), X = i => L + 14 + (W - L - R - 14) * (lengths.length > 1 ? i / (lengths.length - 1) : .5);
    lengths.forEach((n, i) => g.append(svg("text", { x: X(i), y: H - 6, "text-anchor": "middle" }, size(n))));
    const cross = svg("line", { y1: T, y2: H - B, stroke: "var(--fg-3)", "stroke-width": 1, visibility: "hidden" });
    g.append(cross);
    const ends = [];
    for (const s of series) {
      const pts = lengths.map((n, i) => [X(i), s.values[n], i]).filter(p => p[1] !== undefined).map(([x, v, i]) => [x, Y(v), v, i]);
      if (!pts.length) continue;
      g.append(svg("polyline", { points: pts.map(p => `${p[0]},${p[1]}`).join(" "), fill: "none", stroke: SLOT_COLOR[s.slots], "stroke-width": 2, "stroke-linejoin": "round", ...(s.dashed ? { "stroke-dasharray": "5 5", opacity: .75 } : {}) }));
      const mark = s.dashed ? { r: 3.5, fill: "var(--panel)", stroke: SLOT_COLOR[s.slots] } : { r: 4.5, fill: SLOT_COLOR[s.slots], stroke: "var(--panel)" };
      g.append(...pts.map(p => svg("circle", { cx: p[0], cy: p[1], "stroke-width": 2, ...mark })));
      if (!s.dashed) ends.push([...pts.at(-1)]);
    }
    ends.sort((a, b) => a[1] - b[1]);
    for (let k = 0; k < 40; k++) for (let i = 1; i < ends.length; i++) if (ends[i][0] === ends[i - 1][0] && ends[i][1] - ends[i - 1][1] < 14) { ends[i][1] += .5; ends[i - 1][1] -= .5; }
    for (const [x, y, v] of ends) g.append(svg("text", { x: x + 9, y: y + 4, class: "val" }, chartNum(v)));
    const plot = el("div", { className: "ct-plot" }, g);
    tip(plot, x => {
      cross.setAttribute("visibility", x === null ? "hidden" : "visible");
      if (x === null) return null;
      const i = lengths.reduce((best, _, k) => Math.abs(X(k) - x) < Math.abs(X(best) - x) ? k : best, 0);
      cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i));
      return { x: X(i), title: `${size(lengths[i])} tokens`, rows: series.filter(s => s.values[lengths[i]] !== undefined).map(s => [SLOT_COLOR[s.slots], `${s.name}: ${chartNum(s.values[lengths[i]])}`]) };
    });
    return frame(title, unit, plot, [...series.filter(s => !s.dashed).map(s => [SLOT_COLOR[s.slots], s.name]), ...(series.some(s => s.dashed) ? [["", "hollow, dashed: the compared test"]] : [])]);
  }

  // groups: [{ name, bars: [{ slots, name, value }] }]
  function bars(title, unit, groups) {
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}, ${unit}` });
    const Y = grid(g, Math.max(...groups.flatMap(x => x.bars.map(b => b.value))) * 1.1), wide = (W - L - 16) / groups.length, places = [];
    groups.forEach((group, i) => {
      const w = Math.min(38, (wide - 14) / group.bars.length - 2), x0 = L + 8 + wide * (i + .5) - (w + 2) * group.bars.length / 2;
      group.bars.forEach((b, k) => {
        const x = x0 + k * (w + 2), y = Y(b.value), r = Math.min(4, w / 2, Y(0) - y);
        g.append(svg("path", { d: `M${x} ${Y(0)}V${y + r}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}V${Y(0)}z`, fill: SLOT_COLOR[b.slots] }));
        if (w > 24) g.append(svg("text", { x: x + w / 2, y: y - 5, "text-anchor": "middle", class: "val" }, chartNum(b.value)));
      });
      places.push(L + 8 + wide * (i + .5));
      g.append(svg("text", { x: places.at(-1), y: H - 6, "text-anchor": "middle" }, group.name));
    });
    const plot = el("div", { className: "ct-plot" }, g);
    tip(plot, x => {
      if (x === null || x < L) return null;
      const i = Math.min(groups.length - 1, Math.max(0, Math.floor((x - L - 8) / wide)));
      return { x: places[i], title: groups[i].name, rows: groups[i].bars.map(b => [SLOT_COLOR[b.slots], `${b.name}: ${chartNum(b.value)}`]) };
    });
    return frame(title, unit, plot, [...new Map(groups.flatMap(x => x.bars.map(b => [b.name, [SLOT_COLOR[b.slots], b.name]]))).values()]);
  }
  // the last `span` values as a small curve that ends at the right; 0 is a pause
  function spark(values, span, color) {
    const top = Math.max(1, ...values), at = values.map((v, i) => [100 - (values.length - 1 - i) * 100 / (span - 1), 29 - 27 * v / top]);
    const g = svg("svg", { viewBox: "0 0 100 30", preserveAspectRatio: "none", "aria-hidden": "true" });
    if (values.some(Boolean)) g.append(svg("path", { d: `M${at[0][0]} 30${at.map(p => `L${p[0]} ${p[1]}`).join("")}L100 30z`, fill: color, opacity: .14 }),
      svg("polyline", { points: at.map(p => p.join()).join(" "), fill: "none", stroke: color, "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }));
    return g;
  }
  return { lines, bars, spark };
}
