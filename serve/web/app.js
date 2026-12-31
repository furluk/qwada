"use strict";
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const num = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-";
const p2 = n => String(n).padStart(2, "0");
const clock = ms => { const d = new Date(ms); return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`; };
const gib = n => num(n) ? (n / 1024 ** 3).toFixed(1) : "-";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const drawn = new WeakMap();
const html = (el, h) => { if (drawn.get(el) !== h) { el.innerHTML = h; drawn.set(el, h); } };   // skip unchanged redraws
const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const HIST = 60;
const kt = n => n >= 100000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);   // 41.2k, 262k
const lim = n => n >= 10000 ? kt(n) : fmt(n);   // token limit: 8,192, 41.2k, 262k
const tick = n => n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n));
const API = { openai: "OpenAI", anthropic: "Anthropic" };
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();

let apiKey = sessionStorage.getItem("qwada.key") || "";
let M = null;          // the last /metrics reading, with .slots from /slots

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} });
  if (r.status === 401) throw Object.assign(new Error("locked"), { locked: true });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/* ---- series and charts ---- */
// the last HIST samples, padded at the start with null (no line) so the newest sample sits at the right edge
const tail = a => { const v = (a || []).slice(-HIST).map(x => num(x) ? x : null); while (v.length < HIST) v.unshift(null); return v; };
const stats = a => {
  const v = a.filter(num);
  return v.length ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] } : null;
};
const busyStats = a => stats(a.map(x => x > 0 ? x : null));     // over the samples that ran
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000,
  8000, 10000, 16000, 20000, 32000, 50000];
const nice = v => STEPS.find(s => s >= v * 1.15) || Math.ceil(v * 1.15 / 10000) * 10000;
// polyline points in a 0..W x 0..100 box; a null sample breaks the line
function lines(a, y, W = 100) {
  const out = []; let cur = [];
  a.forEach((v, i) => {
    if (v == null) { if (cur.length) out.push(cur); cur = []; return; }
    cur.push(`${(i / (a.length - 1) * W).toFixed(2)},${y(v).toFixed(2)}`);
  });
  if (cur.length) out.push(cur);
  return out.map(c => c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, x => String(+x + .01))] : c);
}
const poly = (pts, attrs) => `<polyline points="${pts.join(" ")}" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" ${attrs}/>`;
const area = (pts, fill, opacity = 1) => `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="${fill}" fill-opacity="${opacity}"/>`;
const baseLine = `<line x1="0" y1="100" x2="100" y2="100" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
let gid = 0;
// a sidebar chart: filled line between lo and hi; `limit` draws a dashed line at the top
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "var(--accent)" : "var(--fg-2)";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="${tint}" stop-opacity=".13"/><stop offset="1" stop-color="${tint}" stop-opacity=".02"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--qwada-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${tint}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
function spark(a, max) {
  const segs = lines(a.map(v => v == null ? null : v), v => 100 - Math.min(v, max) / max * 96 - 2);
  return `<div class="spark"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}`
    + segs.map(p => area(p, "var(--fg-2)", .08) + poly(p, `stroke="var(--fg-2)" stroke-width="1.4"`)).join("") + `</svg></div>`;
}
const gy = t => t ? 100 - t * 92 - 4 : 4;             // gridline height for a fraction of the axis
const grid = fr => fr.map(t => `<line x1="0" x2="100" y1="${gy(t)}" y2="${gy(t)}" stroke="var(--line-soft)" vector-effect="non-scaling-stroke"/>`).join("");
// small tick labels at the right edge, at the top and middle gridlines, skipped where an end label sits
const ticks = (max, labels) => [[4, max], [50, max / 2]].filter(t => !labels.some(l => Math.abs(l - t[0]) < 12))
  .map(t => `<span class="tk" style="top:${t[0]}%">${tick(t[1])}</span>`).join("");

/* ---- top bar ---- */
function setState(s, label) { $("#state").dataset.s = s; text($("#state"), label); }

/* ---- sidebar ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = "Load") {
  const s = stats(h);
  return `<div class="sb-met grow">${sbRow(label, num(now) ? `${Math.round(now)}%` : "-", "", s ? `Min ${Math.round(s.min)} · Avg ${Math.round(s.avg)}%` : "")}${sbChart(h, 0, 100, true)}</div>`;
}
function sbPower(h, now, lim) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  return `<div class="sb-met grow">${sbRow("Power", `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? `Avg ${Math.round(s.avg)} W` : "")}${sbChart(h, 0, top, false, num(lim))}</div>`;
}
function sbTemp(h, now) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  return `<div class="sb-met grow">${sbRow("Temp", r0(now), "°C", s ? `Min ${Math.round(s.min)} · Max ${Math.round(s.max)} °C` : "")}${sbChart(h, lo, hi, false)}</div>`;
}
const link = g => num(g.pcie_gen_max ?? g.pcie_gen) ? `Gen${g.pcie_gen_max ?? g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const vramRow = g => `<div class="sb-met">${sbRow("VRAM", num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, alone) {
  const right = alone ? `<span class="num">${esc(link(g))}</span>`
    : `<span class="num">${num(g.temp) ? `<b>${Math.round(g.temp)}</b><span class="u">°C</span>` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}</span>`;
  return `<div class="sb-gpu"><div class="sb-gt"><span>${esc(name)}</span>${right}</div>${vramRow(g)}`
    + sbLoad(tail(h.util), g.util) + sbPower(tail(h.power), g.power, g.power_limit) + (alone ? sbTemp(tail(h.temp), g.temp) : "") + `</div>`;
}
function sbTable(G, H, names) {
  let h = `<div class="sb-tbl"><div class="h l">Load</div><div class="h">VRAM GiB</div><div class="h">Power W</div><div class="h">°C</div>`;
  G.forEach(g => {
    h += `<div class="t"><span>${esc(names(g))}</span><span class="num">${esc(link(g))}</span></div>`
      + `<div class="c l">${num(g.util) ? `${Math.round(g.util)}%` : "-"}</div>`
      + `<div class="c"><span>${gib(g.mem_used)}<span class="u">/${gib(g.mem_total)}</span></span></div>`
      + `<div class="c"><span>${r0(g.power)}<span class="u">/${r0(g.power_limit)}</span></span></div>`
      + `<div class="c">${r0(g.temp)}</div>`;
  });
  // the mean load and total power of all cards, sample by sample
  const series = k => tail(H[0] ? H[0][k] : []).map((_, i) => {
    const v = H.map(x => tail(x[k])[i]).filter(num);
    return v.length ? v.reduce((t, x) => t + x, 0) / (k === "util" ? v.length : 1) : null;
  });
  const sum = k => G.reduce((t, g) => t + (num(g[k]) ? g[k] : 0), 0);
  const load = G.filter(g => num(g.util)), mean = load.length ? load.reduce((t, g) => t + g.util, 0) / load.length : null;
  return h + `</div><div class="sb-agg"><div class="sb-gt"><span>All ${G.length} GPUs</span></div>`
    + sbLoad(series("util"), mean, "Mean load") + sbPower(series("power"), sum("power"), sum("power_limit") || null) + `</div>`;
}
function drawSide(hw, st, hist, eng, r) {
  gid = 0;
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  html($("#gpus"), !G.length ? `<div class="sb-none">No GPU readings.</div>`
    : G.length >= 3 ? sbTable(G, G.map(g => H[g.index] || {}), title)
    : G.map(g => sbGpu(g, H[g.index] || {}, G.length === 1 ? named[g.index] || title(g) : title(g), G.length === 1)).join(""));

  const cpu = shortCpu(st.cpu_name);
  text($("#cpu-name"), cpu); $("#cpu-name").title = st.cpu_name || "";
  html($("#sys"), sbRow("CPU", num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "-")
    + `<div class="sb-met">${sbRow("RAM", num(hw.ram_total) ? `${gib(hw.ram_used)} / ${gib(hw.ram_total)}` : "-", "GiB")}${bar(num(hw.ram_total) ? hw.ram_used / hw.ram_total : 0)}</div>`
    + sbRow("Disk read", num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-", "MB/s")
    + (st.driver ? `<div class="sb-foot">Driver ${esc(st.driver)}${st.cuda ? ` · CUDA ${esc(st.cuda)}` : ""}</div>` : ""));

  // the tier split of the last request's routed lookups; the peer tier shows only when the engine reports it, the SSD
  // tier and the warning only while experts are read from the SSD
  // every expert in VRAM: no lookup ledger exists to read, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const peer = r && num(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", "var(--fg)", hit == null ? null : hit * (1 - (peer || 0))]];
  if (peer != null) tiers.push(["Peer", "var(--fg-3)", peer]);
  tiers.push(["CPU", "var(--qwada-500)", hit == null ? null : Math.max(0, (1 - hit) * (1 - (peer || 0)) - (ssd || 0))]);
  if (spill) tiers.push(["SSD", "var(--warn)", ssd]);
  $(".sb-exp").classList.toggle("spill", !!spill);
  text($("#exp-note"), spill ? "SSD in use" : resident ? "All in VRAM" : "Last request");
  const gb = spill ? `${(spill.bytes / 1024 ** 3).toFixed(1)} GiB` : "";
  html($("#experts"), `<div class="sb-stack" aria-hidden="true">${tiers.map(t => `<i style="width:${((t[2] || 0) * 100).toFixed(1)}%;background:${t[1]}"></i>`).join("")}</div>`
    + `<div class="sb-leg${spill ? " q" : ""}">${tiers.map(t => `<div style="--c:${t[1]}"><span>${t[0]}</span><b>${t[2] == null ? "-" : `${(t[2] * 100).toFixed(1)}%`}</b></div>`).join("")}</div>`
    + (spill ? `<div class="sb-note"><span><b>${spill.experts} experts on SSD (${gb})</b> ·</span> <span>free ${gb} RAM</span></div>` : ""));
}

/* ---- Speed ---- */
const SC = ["#338ced", "#d28e05", "#00a888", "#e76624", "#9887ef", "#e24d8b", "#0aac23", "#c050c0"];
const off = new Set();       // slots switched off in both charts
// the slots' series on top of each other: [the tops of all, sample by sample; the bands from the bottom up]
function stacked(series, shown) {
  const n = series[0]?.length || 0, tops = Array.from({ length: n }, (_, i) => series.some(a => a[i] != null) ? 0 : null), bands = [];
  series.forEach((a, k) => {
    if (!shown[k] || !a.some(v => v > 0)) return;
    const from = tops.slice(); a.forEach((v, i) => { if (tops[i] !== null) tops[i] += v || 0; });
    bands.push({ k, from, to: tops.slice() });
  });
  return [tops, bands];
}
const band = (b, y) => { const at = b.to.flatMap((v, i) => v === null ? [] : [i]), x = i => (i / (b.to.length - 1) * 100).toFixed(2);
  return `<polygon points="${at.map(i => `${x(i)},${y(b.to[i]).toFixed(2)}`).concat(at.toReversed().map(i => `${x(i)},${y(b.from[i]).toFixed(2)}`)).join(" ")}" fill="${SC[b.k % 8]}" fill-opacity=".8"/>`
    + lines(b.to, y).map(p => poly(p, `stroke="var(--panel)" stroke-width="1"`)).join(""); };
let offFor = 0;              // the slot count `off` was set up for
const readOf = x => (x.prompt_tokens || 0) - (x.reused || 0);
// A running server may still expose only the short request list. Keep contiguous
// completions seen by this page until server-side averages are available.
function observedAverages(m, prev) {
  const rows = m.requests || [];
  const added = m.totals?.requests - prev?.totals?.requests;
  const continuous = prev?.engine?.model === m.engine?.model && prev?.totals?.since === m.totals?.since
    && added >= 0 && added <= rows.length && prev.observed;
  m.observed = continuous ? rows.slice(0, added).concat(prev.observed).slice(0, 50) : rows.slice(0, 50);
  const mean = a => {
    const rates = a.filter(v => num(v) && v > 0);
    return { count: rates.length, tok_s: rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : null };
  };
  return { requests: m.observed.length, decode: mean(m.observed.map(x => x.decode_tok_s)),
    prefill: mean(m.observed.map(x => x.prompt_ms > 0 ? readOf(x) * 1000 / x.prompt_ms : null)) };
}
function drawHero(live, hist, reqs, best, averages, slots, total) {
  const multi = total > 1, generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  text($("#dec-k"), liveDec ? (multi ? "Decode · All slots" : "Decode") : last != null ? "Decode · Last request" : "Decode");
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);

  if (offFor !== total) { offFor = total; off.clear(); }
  const ss = multi ? Array.from({ length: total }, (_, k) => tail((hist.slot_tok_s || [])[k])) : [tail(hist.tok_s)];
  $("#chips").hidden = !multi;
  if (multi) {
    const items = ss.map((_, k) => [String(k), `Slot ${k + 1}`, SC[k % 8]]);
    html($("#chips"), `<div class="cks" role="group" aria-label="Slots in both charts">${items.map(x => `<button type="button" class="ck" data-k="${x[0]}" aria-pressed="${!off.has(x[0])}" ><i class="bx" style="color:${x[2]}"></i>${x[1]}</button>`).join("")}</div>`);
  }
  const vis = ss.map((_, k) => !multi || !off.has(String(k))), [tops, bands] = multi ? stacked(ss, vis) : [ss[0], []];
  const peak = a => Math.max(0, ...a.filter(num));
  const max = nice(Math.max(peak(tops), 40)), y = v => 100 - 4 - Math.min(v, max) / max * 92;
  const newest = stats(tops), end = newest ? y(newest.last) : null;
  html($("#dec-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Decode tokens per second, last 60 seconds${multi ? ", the slots on top of each other" : ""}">${grid([0, .25, .5, .75])}${bands.map(b => band(b, y)).join("")}`
    + lines(tops, y).map(p => poly(p, `stroke="${multi ? "var(--fg)" : "var(--accent)"}" stroke-width="1.7"`)).join("") + `</svg>`
    + (end === null ? "" : `<span class="cl" style="top:${end.toFixed(1)}%;color:${multi ? "var(--fg)" : "var(--accent)"}">${!multi ? "s1" : vis.every(Boolean) ? "All" : "Sum"}</span>`) + ticks(max, end === null ? [] : [end]));

  // the live read rate while reading, else the newest finished request's that read part of its prompt
  const rp = reqs.find(x => x.prompt_ms > 0 && readOf(x) > 0), lastPre = rp ? readOf(rp) / (rp.prompt_ms / 1000) : null;
  const livePre = (reading || slots.some(s => s.state === "prefill" && s.prefill_tok_s > 0)) && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  text($("#pre-k"), livePre ? "Prefill" : lastPre != null ? "Prefill · Last request" : "Prefill");
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  const [ptops, pbands] = multi ? stacked(ss.map((_, k) => tail((hist.slot_prefill_tok_s || [])[k])), vis) : [tail(hist.prefill_tok_s_mean), []];
  const pmax = nice(Math.max(1000, peak(ptops))), py = v => 100 - 4 - Math.min(v, pmax) / pmax * 92;
  html($("#pre-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Prefill tokens per second, last 60 seconds${multi ? ", divided among the slots that read" : ""}">${grid([0, .5])}${pbands.map(b => band(b, py)).join("")}`
    + lines(ptops, py).map(p => poly(p, `stroke="var(--fg)" stroke-width="1.6"`)).join("") + `</svg>${ticks(pmax, [])}`);
  html($("#pre-last"), r && num(r.prompt_tokens) ? `<b>${fmt(r.prompt_tokens)}</b> tok${num(r.prompt_ms) ? ` in <b>${(r.prompt_ms / 1000).toFixed(2)}</b> s` : ""}` : "-");
  text($("#pre-hit"), r && r.prompt_tokens > 0 && num(r.reused) ? `${Math.round(r.reused / r.prompt_tokens * 100)}%` : "-");

  const bd = best.decode, bp = best.prefill, busy = slots.filter(s => s.is_processing).length;
  const footer = (el, label, record, avg, digits, tip) => {
    const detail = `Average of ${fmt(avg.count)} measured ${label.toLowerCase()} rates in the last ${fmt(averages.requests)} completed requests (up to 50)`;
    html(el, `<span class="stage">${label}</span><span class="best" title="${esc(tip)}">Best <b>${fmt(record?.tok_s, digits)}</b></span>`
      + `<span title="${detail}">Avg <b>${fmt(avg.tok_s, digits)}</b> tok/s</span>`);
  };
  text($("#slot-note"), multi ? `${busy} of ${total} slots busy` : "Single slot");
  footer($("#foot-dec"), "Decode", bd, averages.decode, 1,
    bd ? `Fastest whole request since the server started: ${bd.id}, ${fmt(bd.output_tokens)} tokens, ${clock(bd.time * 1000)}` : "");
  footer($("#foot-pre"), "Prefill", bp, averages.prefill, 0,
    bp ? `Fastest prompt read since the server started: ${bp.id}, ${fmt(bp.read_tokens)} tokens read, ${clock(bp.time * 1000)}` : "");
}
$("#chips").addEventListener("click", e => {
  const b = e.target.closest(".ck"); if (!b) return;
  off.has(b.dataset.k) ? off.delete(b.dataset.k) : off.add(b.dataset.k);
  draw();
});

/* ---- main card: Slots (Context for one slot) | Requests | Queue ---- */
let tab = sessionStorage.getItem("qwada.tab") || "slots";
$("#tabs").addEventListener("click", e => {
  const b = e.target.closest("button[data-t]"); if (!b) return;
  tab = b.dataset.t; try { sessionStorage.setItem("qwada.tab", tab); } catch (err) { /* private mode */ }
  draw();
});
const accept = s => s.drafts_offered > 20 ? Math.round(s.drafts_accepted / s.drafts_offered * 100) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
const ACC_NOTE = "Accept: drafts accepted over offered, from the slot's last finished request";
// every slot keeps its row: an idle one shows its last figures dimmed, so the grid never changes shape
function slotRows(rows, series) {
  const dense = rows.length > 4, max = nice(Math.max(20, ...rows.flatMap(s => series[s.id].filter(num))));
  let h = `<div class="sl${dense ? " dense" : ""}"><div class="rw h"><span style="grid-column:1">Slot</span><span class="e" style="grid-column:2" title="Prompt tokens read per second: now, or in the slot's last request">Prefill</span><span class="e" style="grid-column:3" title="Tokens written per second">Decode</span><span class="sk" style="grid-column:4">Decode, 60 s</span><span class="e" style="grid-column:5">Output tok</span><span class="e cx" style="grid-column:6">Context</span><span class="e" style="grid-column:7" title="${ACC_NOTE}">Accept</span></div>`;
  rows.forEach(s => {
    const a = series[s.id], st = busyStats(a), api = API[s.api] || s.api || "", acc = accept(s), hit = prefixHit(s);
    const pre = s.state === "prefill", run = s.is_processing;
    const rate = !run || pre ? "-" : fmt(s.tok_s), share = pre ? num(s.prefill_done) && s.prompt_tokens ? Math.min(1, s.prefill_done / s.prompt_tokens) : null : 1;
    const out = run ? s : s.last_reply;                       // an idle slot keeps its last reply
    h += `<div class="rw${run ? "" : " idle"}"${pre ? ` title="Reading the prompt"` : ""}><span class="p nm" style="grid-column:1">Slot ${s.id + 1}${dense ? `<span class="u"> · ${run ? esc(api) : "Idle"}</span>` : ""}</span>`
      + `<span class="p e${pre ? " rate" : ""}" style="grid-column:2">${num(s.prefill_tok_s) && s.prefill_tok_s > 0 ? fmt(s.prefill_tok_s) : pre ? "…" : "-"}${pre || out ? bar(share || 0) : ""}</span>`
      + `<span class="p e${pre ? "" : " rate"}" style="grid-column:3">${rate}</span>${spark(a, max)}`
      + `<span class="p e" style="grid-column:5">${out ? `${fmt(out.generated)}${num(out.max_tokens) ? `<span class="u">/${lim(out.max_tokens)}</span>${bar(out.generated / out.max_tokens)}` : ""}` : "-"}</span>`
      + `<span class="p e cx" style="grid-column:6">${kt(s.ctx_used || 0)}<span class="u">/${kt(s.n_ctx || 0)}</span>${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</span>`
      + `<span class="p e" style="grid-column:7">${acc != null ? `${acc}<span class="u">%</span>` : "-"}</span>`
      + (dense ? "" : `<span class="s" style="grid-column:1">${run ? esc(api) : "Idle"}</span>`
        + `<span class="s e" style="grid-column:2">${share === null ? "Waits" : pre || out ? `Read ${Math.round(share * 100)}%` : ""}</span>`
        + `<span class="s e opt" style="grid-column:3">${st && !pre ? `Avg ${Math.round(st.avg)}` : ""}</span>`
        + `<span class="s e" style="grid-column:5">${num(s.ttft_s) ? `TTFT ${s.ttft_s.toFixed(1)} s` : ""}</span>`
        + `<span class="s e cx" style="grid-column:6">${hit != null ? `Hit ${hit}%` : ""}</span>`
        + `<span class="s e opt" style="grid-column:7">${num(s.draft_len) ? `Draft ${s.draft_len.toFixed(1)}` : ""}</span>`) + `</div>`;
  });
  return h + `</div>`;
}
function requestsPane(live, reqs, multi) {
  const rows = [];
  if (!multi && (live.state === "reading" || live.state === "generating"))
    rows.push({ t: Date.now() / 1000 - (live.elapsed_s || 0), id: "Running", path: "", out: live.generated, tps: live.tok_s, dur: live.elapsed_s, live: true });
  reqs.forEach(r => rows.push({ t: r.time, id: r.id, slot: r.slot, path: r.path, out: r.output_tokens, tps: r.decode_tok_s, dur: r.duration_s, finish: r.finish }));
  if (!rows.length) return `<div class="empty">No requests yet.</div>`;
  const ep = p => String(p || "-").replace("/v1/", "").replace("chat/completions", "chat");
  return `<table><thead><tr><th>Time</th><th>ID</th>${multi ? "<th>Slot</th>" : ""}<th>Endpoint</th><th class="r">Output</th><th class="r">Rate</th><th class="r">Duration</th></tr></thead><tbody>`
    + rows.map(r => {
      // a request that did not simply stop is marked on its id, with the reason
      const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "err" : "warn") : "";
      return `<tr${r.live ? ` class="live"` : ""}><td>${clock(r.t * 1000)}</td><td class="${odd}">${esc(r.id)}${odd ? ` · ${esc(r.finish)}` : ""}</td>`
        + (multi ? `<td class="dim">${num(r.slot) ? `s${r.slot + 1}` : "-"}</td>` : "")
        + `<td>${r.live ? "-" : esc(ep(r.path))}</td><td class="r">${num(r.out) ? fmt(r.out) : "-"}</td><td class="r">${num(r.tps) ? r.tps.toFixed(1) : "-"}</td>`
        + `<td class="r">${num(r.dur) ? `${r.dur.toFixed(1)} s` : "-"}</td></tr>`;
    }).join("") + `</tbody></table>`;
}
const mss = s => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`;
function queuePane(live) {
  const q = live.queue || [], n = live.queued || 0;
  if (!n && !q.length) return `<div class="empty">No request is waiting.</div>`;
  const toks = q.reduce((t, r) => t + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0);
  return `<div class="qsum"><span><b>${fmt(Math.max(n, q.length))}</b> prompt${Math.max(n, q.length) === 1 ? "" : "s"} waiting</span><span><b>${fmt(toks)}</b> tok to read</span></div>`
    + `<table><thead><tr><th>API</th><th class="r">Prompt tok</th><th class="r">Waiting</th></tr></thead><tbody>`
    + q.map(r => `<tr><td>${esc(API[r.api] || r.api || "-")}</td><td class="r">${num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td><td class="r">${mss(r.waited_s || 0)}</td></tr>`).join("")
    + `</tbody></table>`;
}
/* ---- Context: one slot's window, used against free, and the tokens of each recent request ---- */
const kc = n => n >= 1048576 ? `${n / 1048576 >= 10 ? Math.round(n / 1048576) : +(n / 1048576).toFixed(1)}M` : kt(n).replace("k", "K");
const pctOf = (a, b) => b ? Math.round(a / b * 100) : 0;
// stacked columns, one per recent request, oldest first: prompt read (the uncached part) / generated, scaled to the largest
function ctxHistory(reqs) {
  const h = reqs.slice(0, 24).reverse().map(r => { return { p: (r.prompt_tokens || 0) - clamp(r.reused || 0, 0, r.prompt_tokens || 0), g: r.output_tokens || 0 }; });
  if (!h.length) return "";
  const W = 480, H = 100, step = W / h.length, bw = step * .68;
  const top = nice(Math.max(1, ...h.map(r => r.p + r.g)) / 1.15);
  let g = "";
  h.forEach((r, i) => {
    let y = H; const x = i * step + (step - bw) / 2;
    [["p", "var(--fg-2)", .5], ["g", "var(--accent)", 1]].forEach(([k, col, opacity]) => {
      const hh = r[k] / top * H; y -= hh;
      g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${hh.toFixed(1)}" fill="${col}" fill-opacity="${opacity}"/>`;
    });
  });
  return `<div class="cx-hist"><div class="hh"><b>Tokens per request</b><span>${h.length === 1 ? "Last request" : `Last ${h.length} requests`}</span></div><div class="cx-chart">`
    + `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Tokens per request">`
    + `<line x1="0" x2="${W}" y1="${H}" y2="${H}" stroke="var(--line)"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--line-soft)" stroke-dasharray="2 4"/>${g}</svg>`
    + `<span class="tk" style="top:0">${kc(top)}</span><span class="tk" style="top:50%">${kc(top / 2)}</span><span class="tk" style="top:100%">0</span>`
    + `<div class="xl"><span>Oldest</span><span>Latest</span></div></div></div>`;
}
function contextPane(s, reqs, eng) {
  const n = s.n_ctx || eng.context || 0, used = s.ctx_used || 0;
  return `<div class="cx1"><div class="cx-head"><div class="v">${kc(used)}<small>/ ${kc(n)} · ${pctOf(used, n)}%</small></div></div>`
    + `<div class="cx-bar"><i style="width:${n ? clamp(used / n * 100, 0, 100).toFixed(2) : 0}%"></i></div>`
    + `<div class="cx-scale"><span>0</span><span>${kc(n / 2)}</span><span>${kc(n)}</span></div>`
    + ctxHistory(reqs) + `</div>`;
}
// Conversation saves and restores are separate from prefix hits on an active session.
let activity = new ConversationActivity();
const cacheSize = n => !num(n) ? "–" : n >= 1024 ** 3 ? `${fmt(n / 1024 ** 3, 2)} GiB`
  : n === 0 ? "0 MiB" : n < 1048576 ? "&lt;1 MiB" : `${fmt(n / 1048576)} MiB`;
const cacheTime = ms => !num(ms) ? "–" : ms >= 1000 ? `${fmt(ms / 1000, 2)} s` : `${fmt(ms)} ms`;
function cachePane(eng, live) {
  if (live.state === "unloaded" || live.state === "loading") return '<div class="empty">Waiting for a loaded model.</div>';
  const { ram, evictions, events } = activity;
  const inv = eng.conversation_cache;
  const slots = inv?.ram_slots ?? eng.conversation_cache_slots, cap = (inv?.ram_mib ?? eng.conversation_cache_mib) * 1048576;
  const bytes = inv ? inv.ram_bytes - inv.slot_bytes : ram?.bytes;
  const count = inv ? inv.ram_count - inv.slot_count : ram?.count;
  const restores = events.filter(e => e.restore), timed = restores.filter(e => num(e.ms));
  const mean = timed.length ? timed.reduce((v, e) => v + e.ms, 0) / timed.length : null;
  const meter = (used, limit) => `<div class="ca-track"><i style="width:${num(used) && limit ? clamp(100 * used / limit, 0, 100) : 0}%"></i></div>`;
  const stat = (label, value) => `<div><span>${label}</span><b>${value}</b></div>`;
  let h = '<div class="cache">';
  const stamp = inv ? (inv.dynamic ? "Dynamic RAM" : "Fixed RAM") : ram ? "RAM at " + clock(ram.t * 1000) : "RAM settings";
  h += `<div class="ca-head"><strong>Conversation cache</strong><span>${stamp}</span></div>`;
  if (slots && cap) {
    h += `<div class="ca-line"><span>RAM <b>${fmt(count)}</b> / ${fmt(slots)} parked</span><span><b>${cacheSize(bytes)}</b> / ${cacheSize(cap)}</span></div>`
      + meter(bytes, cap);
  } else h += `<div class="ca-line">${slots === 0 || cap === 0 ? "RAM parking disabled" : "RAM settings unavailable"}</div>`;
  if (inv) {
    if (cap || inv.slot_count) {
      h += `<div class="ca-meta">${fmt(inv.ram_tokens)} tokens · ${cacheSize(inv.ram_retained)} retained · ${fmt(inv.ram_evictions)} evicted`
        + (inv.slot_count ? ` · Includes ${fmt(inv.slot_count)} idle slots (${cacheSize(inv.slot_bytes)} outside budget)` : "") + "</div>";
    }
    if (inv.disk_mib) {
      const limit = inv.disk_mib * 1048576;
      h += `<div class="ca-line"><span>Disk <b>${fmt(inv.disk_count)}</b> saved</span><span><b>${cacheSize(inv.disk_used)}</b> / ${cacheSize(limit)}</span></div>`
        + meter(inv.disk_used, limit)
        + `<div class="ca-meta">${fmt(inv.disk_tokens)} tokens · ${cacheSize(inv.disk_bytes)} this model · ${fmt(inv.disk_queued)} queued · ${fmt(inv.disk_evictions)} evicted</div>`;
    } else h += '<div class="ca-meta">Disk cache disabled</div>';
  }
  if (!events.length) return h + '<div class="empty">No recent conversation cache activity.</div></div>';
  h += `<div class="ca-head"><strong>Recent activity</strong><span>${fmt(events.length)} event${events.length === 1 ? "" : "s"}</span></div>`
    + '<div class="ca-stats">' + stat("Restores", fmt(restores.length)) + stat("Avg restore", cacheTime(mean))
    + stat("Skipped", fmt(events.filter(e => e.skipped).length))
    + (inv ? stat("Restored tokens", fmt(restores.reduce((n, e) => n + (e.tokens || 0), 0))) : stat("RAM evictions", fmt(evictions))) + '</div>'
    + '<table><thead><tr><th>Time</th><th>Event</th><th class="r">Tokens</th><th class="r">Duration</th></tr></thead><tbody>';
  for (const e of events) {
    const note = num(e.copied) ? `${cacheSize(e.copied)} copied · ${fmt(e.blocks)} blocks reused` : num(e.bytes) ? cacheSize(e.bytes) : "";
    h += `<tr><td class="dim">${clock(e.t * 1000)}</td><td class="${e.restore ? "ca-hit" : e.skipped ? "warn" : ""}">${e.label}`
      + `${note ? `<small>${note}</small>` : ""}</td><td class="r">${fmt(e.tokens)}</td><td class="r">${cacheTime(e.ms)}</td></tr>`;
  }
  return h + '</tbody></table><div class="ca-note">Up to 50 recent cache events from the engine log. Evictions are cumulative since model load. RAM includes retained buffers. A dash means no reading.'
    + (inv?.disk_mib ? ' Disk usage includes all models. A conversation can be cached in both tiers.' : '') + '</div></div>';
}

function drawMain(live, hist, reqs, slots, total) {
  const multi = total > 1, n = live.queued || 0;
  const T = (multi ? [["slots", "Slots"]] : reqs.length || (slots[0] && slots[0].ctx_used > 0) ? [["ctx", "Context"]] : []).concat([["req", "Requests"], ["queue", `Queue (${n})`]]);
  T.push(["cache", "Cache"]);
  const cur = T.some(t => t[0] === tab) ? tab : T[0][0];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === cur}">${t[1]}</button>`).join(""));
  let h;
  if (cur === "slots") {
    const series = slots.map((_, k) => tail((hist.slot_tok_s || [])[k]));
    h = slotRows(slots, series);
  } else if (cur === "ctx") h = contextPane(slots[0] || {}, reqs, M.engine || {});
  else if (cur === "cache") h = cachePane(M.engine || {}, live);
  else h = cur === "req" ? requestsPane(live, reqs, multi) : queuePane(live);
  if ($("#pane").dataset.tab !== cur) {
    $("#pane").dataset.tab = cur;
    $("#pane").scrollTop = 0;
  }
  html($("#pane"), h);
}

/* ---- several models: the picker names the model and choosing an unloaded one loads it ---- */
const WORD = { loaded: "Loaded", unloaded: "Load", loading: "Loading", failed: "Failed" };
const rowWord = m => m.asleep && m.status.value === "loaded" ? "Asleep" : WORD[m.status.value] || m.status.value;
function setPicker(open) {
  const root = $("#models");
  open ? root.setAttribute("data-open", "") : root.removeAttribute("data-open");
  root.firstElementChild.setAttribute("aria-expanded", String(open));
}
const post = (path, body) => fetch(path, { method: "POST", body: JSON.stringify(body),
  headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) } });
async function ask(path, body) {
  const r = await (body ? post(path, body) : fetch(path, { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} }));
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error?.message || `HTTP ${r.status}`);
  return data;
}
const F = formFields(() => {});                              // the panels' small elements
function loadModel(id) { post("v1/load", { model: id }).catch(() => {}); }
function buildPicker(root) {
  const btn = document.createElement("button"); btn.type = "button"; btn.setAttribute("aria-haspopup", "true"); btn.setAttribute("aria-expanded", "false");
  btn.append(document.createElement("span"));
  const pop = document.createElement("div"); pop.className = "pop"; pop.setAttribute("role", "menu");
  root.append(btn, pop);
  const live = () => [...pop.children].filter(o => !o.disabled);
  btn.onclick = () => {
    const on = !root.hasAttribute("data-open");
    setPicker(on);
    if (on) (pop.querySelector('[aria-checked="true"]:not(:disabled)') || live()[0])?.focus();
  };
  pop.onclick = e => {
    const o = e.target.closest(".opt"); if (!o || o.disabled) return;
    setPicker(false); btn.focus();
    if (o.classList.contains("go")) loadModel(o.dataset.v);
  };
  root.onkeydown = e => {
    const opts = live(), k = opts.indexOf(document.activeElement);
    if (e.key === "Escape") { setPicker(false); btn.focus(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!root.hasAttribute("data-open")) { setPicker(true); (pop.querySelector('[aria-checked="true"]:not(:disabled)') || opts[0])?.focus(); return; }
      opts[(k + (e.key === "ArrowDown" ? 1 : -1) + opts.length) % opts.length]?.focus();
    }
  };
  document.addEventListener("click", e => { if (!e.target.closest("#models")) setPicker(false); });
}
function drawModels(models, shown) {
  const root = $("#models"), many = models.length > 1;
  root.hidden = !many; $("#crumb-sep").hidden = !many; $("#model").hidden = many;
  if (!many) return;
  if (!root.firstElementChild) buildPicker(root);
  const busy = models.some(m => m.status.value === "loading");
  const name = (models.find(m => m.status.value === "loading") || {}).id || shown || "";
  text(root.firstElementChild.firstElementChild, name);
  const pop = root.querySelector(".pop"), sig = models.map(m => `${m.id}|${rowWord(m)}`).join() + "|" + name;
  if (pop.dataset.sig === sig) return;
  pop.dataset.sig = sig;
  const focused = pop.contains(document.activeElement) ? document.activeElement.dataset.v : null;
  pop.replaceChildren(...models.map(m => {
    const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "menuitemradio");
    const v = m.status.value, go = v === "unloaded" || v === "failed";
    b.className = go ? "opt go" : "opt"; b.dataset.v = m.id; b.disabled = busy;
    b.setAttribute("aria-checked", String(m.id === name));
    const n = document.createElement("b"), w = document.createElement("span");
    n.textContent = m.id; w.textContent = rowWord(m);
    b.append(n, w);
    return b;
  }));
  if (focused) [...pop.children].find(b => b.dataset.v === focused && !b.disabled)?.focus();
}

/* ---- sleep: the idle time that does it, for every model until the server restarts, and now ---- */
let sleepSent = 0;                  // the page's own change shows until the server's next answer
function drawSleep(live, eng) {
  const after = eng.idle_sleep_s, state = live.state;
  $("#sleep").hidden = !num(after);
  if (!num(after)) return;
  if (Date.now() - sleepSent > 2000) {
    $("#sleep-on").checked = after > 0;
    if (after > 0 && document.activeElement !== $("#sleep-min")) $("#sleep-min").value = +(after / 60).toFixed(2);
  }
  const asleep = state === "asleep", b = $("#sleep-now");
  text(b, asleep ? "Wake up" : "Sleep now");
  b.disabled = !(asleep || state === "idle");
  text($("#sleep-note"), asleep ? "Asleep" : "");
}
async function setSleep() {
  const min = Number($("#sleep-min").value);
  if (!$("#sleep-min").checkValidity() || !min) return $("#sleep-min").reportValidity();
  sleepSent = Date.now();
  await post("v1/sleep", { idle_seconds: $("#sleep-on").checked ? Math.round(min * 60) : 0 }).catch(() => {});
}
$("#sleep").onsubmit = e => { e.preventDefault(); setSleep(); };
$("#sleep-on").onchange = setSleep;
$("#sleep-min").onchange = () => { if ($("#sleep-on").checked) setSleep(); };
$("#sleep-now").onclick = async () => {
  const wake = M?.live?.state === "asleep";
  $("#sleep-now").disabled = true;
  await post(wake ? "v1/load" : "v1/sleep", {}).catch(() => {});
};

/* ---- the whole page ---- */
function draw() {
  if (!M) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const name = (live.state || "idle")[0].toUpperCase() + (live.state || "idle").slice(1);
  const ld = live.state === "loading" ? live.load || {} : null, weights = ld && ld.kind !== "wake";
  const models = M.models || [];
  const none = models.length > 0 && !models.some(m => m.status.value === "loaded" || m.status.value === "loading");
  setState(live.state || "idle", weights ? "Loading" : ld ? "Waking up" : live.queued > 0 ? `${name} · ${live.queued} queued` : none ? models.some(m => m.status.value === "failed") ? "Load failed" : "No model" : name);
  const pct = weights && num(ld.percent) ? ld.percent : null;
  text($("#pct"), pct === null ? "" : `${pct}%`); $("#pct").hidden = pct === null;
  $("#pbar").hidden = !weights; $("#pbar").classList.toggle("wait", !pct); $("#pbar").firstElementChild.style.width = `${pct || 0}%`;
  $("#open-speed").hidden = $("#open-settings").hidden = !M.settings;
  if (M.speedtest) setState("loading", "Speed test");
  text($("#model"), eng.model || "");
  drawModels(models, eng.model);
  drawSide(M.hardware || {}, M.hardware_static || {}, hist, eng, reqs[0]);
  drawSleep(live, eng);
  drawClaim(M.gpu_claim, live.state); drawStop();
  drawHero(live, hist, reqs, M.best || {}, M.averages, slots, total);
  drawMain(live, hist, reqs, slots, total);
}

/* ---- logs ---- */
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, follow = true;
function lineEl(e) {
  const d = document.createElement("div");
  if (e.lvl !== "info") d.className = e.lvl;
  const t = document.createElement("i"); t.textContent = clock(e.t * 1000);
  d.append(t, `  ${e.src === "srv" ? "[server] " : ""}${e.msg}`);
  return d;
}
function append(lines) {
  for (const line of lines) activity.add(line);
  logEl.querySelector(".empty")?.remove();
  logEl.append(...lines.map(lineEl));
  while (logEl.childElementCount > MAXLOG) logEl.firstChild.remove();
  logCount += lines.length; text($("#log-count"), `${fmt(logCount)} lines`);
  if (follow) logEl.scrollTop = logEl.scrollHeight;
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 12; });
function clearLog(note) {
  activity = new ConversationActivity();
  logCount = 0; text($("#log-count"), "");
  const d = document.createElement("div"); d.className = "empty"; d.textContent = note; logEl.replaceChildren(d);
}

/* ---- polling ---- */
let lastLog = 0;
async function pollMetrics() {
  try {
    const m = await get("metrics");
    m.slots = await get("slots").catch(() => []);
    m.averages ??= observedAverages(m, M);
    if (M && (M.engine?.model !== m.engine?.model || M.totals?.since !== m.totals?.since))
      activity = new ConversationActivity();
    M = m; $("#auth").hidden = true; draw();
  } catch (e) {
    $("#auth").hidden = !e.locked; M = null;
    setState("offline", e.locked ? "Locked" : "Offline");
    if (!e.locked) drawStop();
  }
  setTimeout(pollMetrics, 1000);
}
async function pollLog() {
  try {
    const r = await get(`api/logs?after=${lastLog}`);
    if (r.last < lastLog) { lastLog = 0; clearLog("The server restarted."); }
    else if (r.lines.length) { lastLog = r.last; append(r.lines); }
    else if (!logCount && !logEl.firstChild) clearLog("No log lines yet.");
  } catch (e) { /* the metrics poll reports the connection */ }
  setTimeout(pollLog, 1000);
}
$("#auth").onsubmit = e => {
  e.preventDefault(); apiKey = $("#key").value.trim(); sessionStorage.setItem("qwada.key", apiKey);
};

let PV = {};                                                 // the PermiVox dashboard as last asked: {online, port, pending}, or {} without one
function openPermiVox() { window.open(`http://127.0.0.1:${PV.port}/#suggestions`, "_blank", "popup,noopener,width=1200,height=860"); }
$("#permivox").onclick = openPermiVox;
async function pollPermiVox() {
  const link = $("#permivox");
  try {
    const status = PV = await get("api/permivox");
    link.hidden = !status.online;                            // Settings tells why one that is switched on does not run
    const count = status.pending || 0;
    link.toggleAttribute("data-pending", count > 0);
    text($("#pv-count"), String(count));
    link.title = `Open the PermiVox dashboard · ${count} pending suggestions`;
    link.setAttribute("aria-label", link.title);
  } catch { link.hidden = true; PV = {}; }
  setTimeout(pollPermiVox, 2000);
}
if (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) pollPermiVox();
$("#host").textContent = location.host;
fetch("health").then(r => r.json()).then(h => { $("#keyed").hidden = !h.api_key; }).catch(() => {});
pollMetrics(); pollLog();
