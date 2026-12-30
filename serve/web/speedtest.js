"use strict";
// The Speed test page: what to run, the test under way and the results kept on this PC.
const F = formFields(() => replan()), { el, gib, count } = F, C = charts(el), live = liveView(el, C, $("#now-live"));
let M = null, Q = null, P = null, planned = 0, planTimer = 0, busy = "";   // the server's view, the form, its plan
let open = null, other = null, kind = "";                                  // the result shown, the one beside it, its kind of text

const when = s => new Date(s * 1000).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
const lasting = s => { const m = Math.max(1, Math.round(s / 60)); return m < 90 ? `${m} min` : `${(m / 60).toFixed(1)} h`; };
// A time as people say it: 6.55 s, 15 min 03 s, 1 h 02 min
function clock(s) {
  if (s === null || s === undefined) return "-";
  if (s < 59.95) return `${chartNum(s)} s`;
  const whole = Math.round(s), minutes = Math.round(s / 60), two = v => String(v).padStart(2, "0");
  return whole < 3600 ? `${Math.floor(whole / 60)} min ${two(whole % 60)} s` : `${Math.floor(minutes / 60)} h ${two(minutes % 60)} min`;
}
const title = alias => M.models.find(m => m.alias === alias)?.title || alias;
const kindName = k => M.texts.find(t => t.key === k)?.title || k;
const upper = s => s ? s[0].toUpperCase() + s.slice(1) : "";
function say(why) { $("#say").hidden = !why; text($("#say"), why ? `${upper(why)}${/[.!?]$/.test(why) ? "" : "."}` : ""); }
function fail(why) { $("#error").hidden = !why; text($("#error"), why ? `${upper(why)}.` : ""); }
function question(head, body, yes) {
  text($("#ask-title"), head); text($("#ask-text"), body); text($("#ask-yes"), yes);
  $("#ask").showModal();
  return new Promise(done => {
    $("#ask-yes").onclick = () => { done(true); $("#ask").close(); };
    $("#ask-no").onclick = () => $("#ask").close();
    $("#ask").onclose = () => done(false);
  });
}

/* ---- the form ---- */
function drawForm() {
  const steps = m => [...new Set([...M.lengths.filter(n => n <= m.longest), m.longest])];
  Q = { models: Object.fromEntries(M.models.map((m, i) => [m.alias, { on: i === 0, longest: Math.min(65536, m.longest) }])), slots: new Set([1, 4]), texts: new Set([M.wiki.there ? "prose" : "code"]),
        shortest: 1024, repeat: null, ram: "free", keep: M.keep_free_gib, gib: Math.floor(M.ram.total * .75), own: M.own[0] || null };
  const row = (on, name, note, extra) => {
    const box = el("input", { type: "checkbox", checked: on, id: `r${row.n = (row.n || 0) + 1}` });
    return [box, el("div", { className: "sp-row" }, box, el("label", { htmlFor: box.id }, name, note ? el("small", {}, note) : null), extra)];
  };
  $("#models").replaceChildren(...M.models.map(m => {
    const q = Q.models[m.alias], pick = el("select", { "aria-label": `${m.title}: longest prompt` }, ...steps(m).map(n => el("option", { value: n, textContent: `up to ${count(n)} tokens`, selected: n === q.longest })));
    const [box, line] = row(q.on, m.title, m.title === m.alias ? "" : m.alias, pick);
    box.onchange = () => { q.on = box.checked; replan(); };
    pick.onchange = () => { q.longest = Number(pick.value); q.on = box.checked = true; replan(); };
    return line;
  }));
  $("#slots").replaceChildren(...Array.from({ length: M.slots_max }, (_, i) => i + 1).map(n => {
    const box = el("input", { type: "checkbox", checked: Q.slots.has(n), "aria-label": atOnce(n) });
    box.onchange = () => { box.checked ? Q.slots.add(n) : Q.slots.delete(n); replan(); };
    return el("label", {}, box, String(n));
  }));
  drawTexts();
  const more = $("#more"), number = (value, set) => { const i = el("input", { type: "number", min: 0, step: 1, value }); i.oninput = () => { if (i.value !== "") { set(Number(i.value)); replan(); } }; return i; };
  const choice = (options, now, set) => { const s = el("select", {}, ...options.map(([v, t]) => el("option", { value: String(v), textContent: t, selected: v === now }))); s.onchange = () => { set(s.value); replan(); }; return s; };
  const field = (name, input, note) => el("label", { className: "fd" }, el("span", { textContent: name }), input, note ? el("small", { textContent: note }) : null);
  const amount = field("Take at most, in GiB", number(Q.gib, v => { Q.gib = v; }), "More than what is free is never taken."), keep = field("Keep free, in GiB", number(Q.keep, v => { Q.keep = v; }), "Left to Windows and other programs.");
  amount.hidden = true;
  if (navigator.platform && !/^win/i.test(navigator.platform)) keep.querySelector("small").textContent = "Left to the system and other programs.";
  more.replaceChildren(
    field("Shortest prompt", choice(M.lengths.map(n => [n, `${count(n)} tokens`]), 1024, v => { Q.shortest = Number(v); }), "From here, each step is four times as long."),
    field("Repetitions", choice([["", "3, fewer for long prompts"], ["1", "1, a quick look"], ["5", "5"]], "", v => { Q.repeat = v ? Number(v) : null; }), "The results are the medians."),
    field("RAM", choice([["free", "All that is free"], ["most", "A fixed amount"]], "free", v => { Q.ram = v; amount.hidden = v === "free"; }), "Steers the space for long conversations, the conversation cache and the n-gram table."), keep, amount);
}
function drawTexts() {
  $("#texts").replaceChildren(...M.texts.map(t => {
    const box = el("input", { type: "checkbox", checked: Q.texts.has(t.key), id: `t-${t.key}` });
    let extra = null;
    if (t.key === "prose" && !M.wiki.there) extra = el("button", { type: "button", className: "quiet", textContent: "Download", onclick: getWiki });
    if (t.key === "own") {
      const file = el("input", { type: "file", accept: ".txt,.md,.csv,.json,.py,text/*", hidden: true });
      file.onchange = () => file.files[0] && sendText(file.files[0]);
      extra = el("span", {}, M.own.length ? el("select", { "aria-label": "Text file", onchange: e => { Q.own = e.target.value; replan(); } }, ...M.own.map(n => el("option", { textContent: n, selected: n === Q.own }))) : null,
        " ", el("button", { type: "button", className: "quiet", textContent: "Choose a file…", onclick: () => file.click() }), file);
    }
    box.disabled = t.key === "prose" && !M.wiki.there || t.key === "own" && !M.own.length;
    box.onchange = () => { box.checked ? Q.texts.add(t.key) : Q.texts.delete(t.key); replan(); };
    const note = t.key === "prose" && !M.wiki.there ? `${t.about}. The text, WikiText-2, is not on this PC: ${(M.wiki.bytes / 1e6).toFixed(1)} MB from Hugging Face, CC BY-SA.` : `${t.about}.`;
    return el("div", { className: "sp-row" }, box, el("label", { htmlFor: box.id }, t.title, el("small", { textContent: note })), extra);
  }));
}
async function getWiki(e) {
  e.target.disabled = true; e.target.textContent = "Downloading…"; fail("");
  try { M = await ask("v1/speedtest/wiki", {}); Q.texts.add("prose"); } catch (x) { fail(x.message); }
  drawTexts(); replan();
}
async function sendText(file) {
  fail("");
  try { const r = await ask("v1/speedtest/text", { name: file.name, text: await file.text() }); M.own = r.own; Q.own = r.name; Q.texts.add("own"); } catch (x) { fail(x.message); }
  drawTexts(); replan();
}
const wanted = () => ({ models: Object.fromEntries(Object.entries(Q.models).filter(([, m]) => m.on).map(([a, m]) => [a, Math.max(m.longest, Q.shortest)])), slots: [...Q.slots].sort((a, b) => a - b), texts: M.texts.map(t => t.key).filter(k => Q.texts.has(k)),
  shortest: Q.shortest, repeat: Q.repeat, keep_free_gib: Q.keep, own: Q.own, ...(Q.ram === "most" ? { ram_gib: Q.gib } : {}) });

/* ---- the plan and its RAM ---- */
function replan() { clearTimeout(planTimer); planTimer = setTimeout(makePlan, 200); }
async function makePlan() {
  if (!Q || M.running) return;
  const n = ++planned;
  try {
    const p = await ask("v1/speedtest/plan", wanted());
    if (n !== planned) return;
    P = p; fail("");
  } catch (e) { if (n !== planned) return; P = null; fail(e.message); }
  drawPlan();
}
const WORDS = { ok: "Enough RAM", tight: "Tight", unknown: "RAM not known", over: "Too little RAM" };
const change = ([k, v]) => `${k} ${v === null ? "left out" : v === true ? "on" : v}`;
function drawPlan() {
  $("#start").disabled = !P || !!busy || !P.combos.some(c => c.loads.length);
  text($("#start"), busy || "Start");
  if (!P) { $("#plan").replaceChildren(); text($("#time"), ""); return; }
  text($("#time"), P.seconds ? `About ${lasting(P.seconds)}` : "");
  text($("#limit"), `Up to ${gib(P.limit)}`);
  $("#ram-now").replaceChildren(el("b", { textContent: gib(P.ram.free) }), " free now", ...(P.ram.held ? [" + about ", el("b", { textContent: gib(P.ram.held) }), " that the running model gives back"] : []), `, of ${gib(P.ram.total)}. The real figure is read again before each model starts.`);
  $("#plan").replaceChildren(...P.combos.flatMap(c => [
    ...c.loads.map(l => el("div", { data: { s: l.status } }, el("h4", {}, `${title(c.alias)}, ${atOnce(c.slots)}`, el("span", { textContent: WORDS[l.status] })),
      el("p", { textContent: `Prompts of ${l.lengths.map(count).join(", ")} tokens${l.need ? `, ${gib(l.need)}` : ""}.${l.status === "tight" ? " Close other programs, or free up RAM." : ""}` }),
      Object.keys(l.change).length ? el("p", { textContent: `Differs from the config: ${Object.entries(l.change).map(change).join(", ")}.` }) : null, ...l.notes.map(t => el("p", { textContent: t })))),
    ...(c.left_out.length ? [el("div", { data: { s: "over" } }, el("h4", {}, `${title(c.alias)}, ${atOnce(c.slots)}`, el("span", { textContent: WORDS.over })),
      el("p", { textContent: `Left out: ${c.left_out.map(x => `${count(x.n)} (needs ${gib(x.need)})`).join(", ")}. Free up RAM, or choose shorter prompts or fewer requests.` }))] : [])]));
}
$("#start").onclick = async () => {
  busy = "Starting"; drawPlan(); fail("");
  try { const r = await ask("v1/speedtest/start", wanted()); await look(); show(r.id); } catch (e) { fail(e.message); }
  busy = ""; drawPlan();
};
$("#form").onsubmit = e => e.preventDefault();
document.addEventListener("ram-freed", replan);

/* ---- the test under way ---- */
function drawNow() {
  const r = M.running, n = r?.now;
  $("#now").hidden = !r; $("#new").hidden = !!r;
  if (!r) return;
  text($("#now-title"), r.stopping ? "Stopping the speed test" : "Speed test running");
  text($("#now-left"), n?.left_s && !r.stopping ? `About ${lasting(n.left_s)} left` : "");
  const of = n?.alias ? `${title(n.alias)}, ${atOnce(n.slots)}` : "";
  text($("#now-text"), r.stopping ? "The engine ends and gives its memory back. What was measured is kept." : r.waiting ? r.requests ? `Waits for ${r.requests === 1 ? "the running request" : `${r.requests} running requests`} to end.` : "The running model ends."
    : !n || n.step === "starting" ? "Starting." : n.step === "measuring" ? `${of}: ${kindName(n.text)}, prompts of ${count(n.n)} tokens, ${n.rep + 1} of ${n.of}${{ prompts: ": preparing the prompts", first: ": first message", next: ": next message in the same chats" }[n.part] || ""}.` : `${of}: ${n.step}.`);
  $("#stop").disabled = r.stopping;
  live.draw(r.stopping || r.waiting ? null : n, r.results, engine);
}
let engine = null;                                           // what the server under test does, as last read
async function follow() {
  if (M?.running) {
    try { const r = await ask("v1/speedtest/live"); if (r.running) { M.running = r.running; engine = r.engine; drawNow(); } } catch { /* look() tells */ }
  } else engine = null;
  setTimeout(follow, 1000);
}
$("#tune-copy").onclick = async () => {
  try { await navigator.clipboard.writeText(M.tune); text($("#tune-copy"), "Copied"); setTimeout(() => text($("#tune-copy"), "Copy"), 2000); }
  catch { getSelection().selectAllChildren($("#tune")); }    // without https only this PC may use the clipboard
};
$("#stop").onclick = async () => { $("#stop").disabled = true; try { await ask("v1/speedtest/stop", {}); await look(); } catch (e) { say(e.message); } };

/* ---- the results ---- */
const STATE = { done: "", stopped: "Stopped", failed: "Failed", running: "Running", waiting: "Running" };
function drawRuns() {
  $("#runs").replaceChildren(...(M.runs.length ? M.runs.map(r => {
    const b = el("button", { type: "button", data: { s: r.state } }, el("i", { textContent: STATE[r.state] }), when(r.started),
      el("small", { textContent: `${r.models.map(title).join(", ")} · ${r.slots.join(", ")} at once · ${r.texts.map(kindName).join(", ")}` }), el("small", { textContent: r.config }));
    b.setAttribute("aria-current", String(open?.id === r.id)); b.onclick = () => show(r.id);
    return b;
  }) : [el("p", { textContent: "No tests yet." })]));
}
async function show(id) {
  try { open = await ask(`v1/speedtest/run?id=${encodeURIComponent(id)}`); say(""); } catch (e) { open = null; say(e.message); }
  if (other?.id === id) other = null;
  drawRuns(); drawResult();
}
function save(name, type, data) {
  const a = el("a", { href: URL.createObjectURL(new Blob([data], { type })), download: name });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
function csv(run) {
  const names = ["alias", "slots", "text", "n", "rep", "prompt", "prefill", "decode", "first_of_all", "first", "last", "next", "reply"];
  const head = ["model", "parallel_requests", "text", "length", "repetition", "prompt_tokens_per_request", "read_tokens_per_s_all_requests", "write_tokens_per_s_all_requests", "earliest_first_token_s", "last_first_token_s", "last_reply_done_s", "follow_up_last_first_token_s", "reply_tokens_per_request"];
  return [head, ...run.results.map(r => names.map(k => typeof r[k] === "number" && !Number.isInteger(r[k]) ? +r[k].toFixed(3) : k === "rep" ? r[k] + 1 : r[k] ?? ""))].map(r => r.map(v => /[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v).join(",")).join("\n") + "\n";
}
const fact = (name, value) => value ? [el("div", {}, el("dt", { textContent: name }), el("dd", { textContent: value }))] : [];
function facts(r) {
  const m = r.machine || {}, gpu = r.loads.map(l => l.gpu).filter(Boolean), most = k => Math.max(...gpu.map(g => g[k]));
  return el("dl", { className: "sp-facts" }, ...fact("Config file", `${r.config.name}${r.config.changed ? ", with changes that were not saved" : ""}`), ...fact("QwAda", (r.version || "").replace(/^qwada /, "")),
    ...fact("GPU", m.gpu && `${m.gpu.replace(/^NVIDIA (GeForce )?/, "")}${m.power_limit ? ` at ${Math.round(m.power_limit)} W` : ""}, driver ${m.driver}`), ...fact("CPU and RAM", m.cpu && `${m.cpu.trim()}, ${Math.round(m.ram)} GiB${m.dram ? ` ${m.dram.name}, ${m.dram.modules} ${m.dram.modules === 1 ? "module" : "modules"}` : ""}`),
    ...fact("Under load", gpu.length && `GPU ${chartNum(most("core_mhz"))} MHz, VRAM ${chartNum(most("memory_mhz"))} MHz, up to ${Math.round(most("power_w"))} W and ${Math.round(most("temperature"))} °C`),
    ...fact("Time", r.ended ? lasting(r.ended - r.started) : ""), ...fact("Text file", r.ask.own));
}
function modelCard(r, alias) {
  const rows = r.rows.filter(x => x.alias === alias), mine = rows.filter(x => x.text === kind), twin = x => other?.rows.find(y => y.alias === x.alias && y.slots === x.slots && y.text === x.text && y.n === x.n);
  const lengths = [...new Set(mine.map(x => x.n))].sort((a, b) => a - b), slots = [...new Set(rows.map(x => x.slots))].sort((a, b) => a - b), figures = [];
  const line = (from, s, key, dashed) => ({ slots: s, name: `${atOnce(s)}${dashed ? ", compared" : ""}`, dashed, values: Object.fromEntries(from.filter(x => x.alias === alias && x.text === kind && x.slots === s && x[key] !== null && lengths.includes(x.n)).map(x => [x.n, x[key]])) });
  const has = s => Object.keys(s.values).length > 0;
  if (lengths.length > 1) for (const [key, name] of [["prefill", "Reading the prompt"], ["decode", "Writing the reply"]]) {
    const series = [...slots.map(s => line(r.rows, s, key, false)), ...(other ? slots.map(s => line(other.rows, s, key, true)) : [])].filter(has);
    if (series.some(s => !s.dashed)) figures.push(C.lines(name, "Tokens per second, all requests together, by the prompt's length", series, lengths, count));
  }
  const kinds = [...new Set(rows.map(x => x.text))];
  if (kinds.length > 1 || lengths.length === 1) {
    const n = lengths.includes(16384) ? 16384 : lengths[0], groups = (key, list, name) => list.map(k => ({ name: name(k), bars: rows.filter(x => x.n === n && x.text === k && x[key] !== null).sort((a, b) => a.slots - b.slots).map(x => ({ slots: x.slots, name: atOnce(x.slots), value: x[key] })) })).filter(g => g.bars.length);
    const what = `Tokens per second, all requests together, prompts of ${count(n)} tokens`;
    for (const [key, name] of lengths.length === 1 ? [["prefill", "Reading the prompt"], ["decode", "Writing the reply"]] : [["decode", "Writing, by kind of text"]]) {
      const found = groups(key, kinds, kindName);
      if (found.length) figures.push(C.bars(name, what, found));
    }
  }
  const cell = (x, key, better, say) => {
    const v = x[key], was = twin(x)?.[key], part = v && was ? Math.round((v / was - 1) * 100) : null;
    return el("td", {}, say(v), part === null ? null : el("small", { textContent: `${say(was)}, ${part > 0 ? "+" : ""}${part} %`, style: Math.abs(part) < 3 ? "" : `color:${part > 0 === better ? "var(--accent)" : "var(--warn)"}` }));
  };
  const many = mine.some(x => x.slots > 1), first = many ? "All first tokens" : "First token";
  const heads = [["Tokens per request", "Prompt", "Reply"], ["Parallel requests"], ["Tokens per second, all together", "Read", "Write"],
    ["Time from sending until", first, many ? "All replies done" : "Reply done"], [`Follow-up${many ? "s" : ""}: time from sending until`, first], ["Measured"]];
  return el("section", { className: "card" }, el("div", { className: "hd" }, el("b", { textContent: title(alias) }), el("span", { textContent: kindName(kind) })),
    figures.length ? el("div", { className: "sp-charts" }, ...figures) : null,
    el("div", { className: "sp-scroll" }, el("table", { className: "sp-table" }, el("thead", {},
        el("tr", {}, ...heads.map(([group, ...of]) => el("th", { textContent: group, scope: of.length ? "colgroup" : "col", colSpan: of.length || 1, rowSpan: of.length ? 1 : 2 }))),
        el("tr", {}, ...heads.flatMap(([, ...of]) => of.map(t => el("th", { textContent: t, scope: "col" }))))),
      el("tbody", {}, ...mine.sort((a, b) => a.n - b.n || a.slots - b.slots).map(x => el("tr", {}, el("td", { textContent: count(x.n) }), el("td", { textContent: x.reply ? chartNum(x.reply) : "-" }), el("td", { textContent: x.slots }), cell(x, "prefill", true, chartNum), cell(x, "decode", true, chartNum), cell(x, "first", false, clock), cell(x, "last", false, clock), cell(x, "next", false, clock), el("td", { textContent: `${x.reps}×` })))))),
    el("p", { className: "sp-note", textContent: "A follow-up is a second message of about 40 tokens in the same chat. The prompt and the reply before it are not read again." }));
}
function drawResult() {
  if (!open) return $("#result").replaceChildren();
  const r = open, kinds = [...new Set(r.rows.map(x => x.text))], aliases = [...new Set(r.rows.map(x => x.alias))], active = r.state === "running" || r.state === "waiting";
  if (!kinds.includes(kind)) kind = kinds[0] || "";
  const compare = el("select", { "aria-label": "Compare with another test" }, el("option", { value: "", textContent: "Compare with…" }), ...M.runs.filter(x => x.id !== r.id && x.results).map(x => el("option", { value: x.id, textContent: `${when(x.started)}, ${x.config}`, selected: other?.id === x.id })));
  compare.onchange = async () => { try { other = compare.value ? await ask(`v1/speedtest/run?id=${encodeURIComponent(compare.value)}`) : null; } catch (e) { other = null; say(e.message); } drawResult(); };
  const button = (name, run, off) => el("button", { type: "button", textContent: name, onclick: run, disabled: !!off });
  const raw = `${JSON.stringify(r.config.raw, null, 2)}\n`, base = `qwada-speedtest-${r.id}`, used = $("#used")?.open;
  const bad = [...r.problems.map(p => el("li", { textContent: p.text })), ...r.left_out.map(x => el("li", { data: { k: "out" }, textContent: `${title(x.alias)}, ${atOnce(x.slots)}: prompts of ${count(x.n)} tokens left out. They need ${gib(x.need)} of RAM, and ${gib(x.free)} was free.` }))];
  $("#result").replaceChildren(
    el("section", { className: "card" }, el("div", { className: "hd" }, el("b", { textContent: `Test of ${when(r.started)}` }), kinds.length > 1 ? el("span", { className: "sp-tabs" }, ...kinds.map(k => { const b = button(kindName(k), () => { kind = k; drawResult(); }); b.setAttribute("aria-pressed", String(k === kind)); return b; })) : el("span", { textContent: STATE[r.state] })),
      facts(r), bad.length ? el("ul", { className: "sp-bad" }, ...bad) : null,
      el("div", { className: "sp-act" }, compare, el("i", { className: "grow" }), r.state === "stopped" || r.state === "failed" ? button("Continue", goOn, M.running) : null,
        button("CSV", () => save(`${base}.csv`, "text/csv", csv(r)), !r.results.length), button("JSON", () => save(`${base}.json`, "application/json", JSON.stringify(r, null, 1))), button("Delete…", remove, active))),
    ...aliases.map(a => modelCard(r, a)),
    el("details", { className: "card", id: "used", open: !!used }, el("summary", { className: "hd" }, el("b", { textContent: "Settings used" }), el("span", { textContent: r.config.name })),
      el("div", { className: "sp-used" }, r.loads.some(l => Object.keys(l.change).length) ? el("ul", {}, ...r.loads.filter(l => Object.keys(l.change).length).map(l => el("li", { textContent: `${title(l.alias)}, ${atOnce(l.slots)}: ${Object.entries(l.change).map(change).join(", ")} for this test` }))) : null,
        el("div", {}, `${r.config.path} as it was at that time. `, button("Download", () => save(r.config.name, "application/json", raw))), el("pre", { textContent: raw }))));
}
async function goOn() { say(""); try { await ask("v1/speedtest/continue", { id: open.id }); await look(); show(open.id); } catch (e) { say(e.message); } }
async function remove() {
  if (!await question("Delete this test?", `The results of ${when(open.started)} are deleted from this PC.`, "Delete")) return;
  try { M = await ask("v1/speedtest/delete", { id: open.id }); open = null; drawRuns(); drawResult(); } catch (e) { say(e.message); }
}

/* ---- polling ---- */
let seen = "", shown = false;                                // the newest result opens by itself once
async function look() {
  const was = M?.running;
  try { M = await ask("v1/speedtest"); } catch (e) { say(e.message); return; }
  $("#auth").hidden = true;
  if (!$("#say").hidden && !open) say("");
  text($("#config"), `${M.config}${M.saved ? "" : ", changed"}`); text($("#tune"), M.tune);
  if (!Q) { drawForm(); if (!M.running) makePlan(); }
  drawNow();
  const now = JSON.stringify(M.runs);
  if (now !== seen) { seen = now; drawRuns(); }
  if (was && !M.running) replan();
  const following = M.running?.id || was?.id;
  if (!open && (following || !was && M.runs.length && !shown)) { shown = true; await show(following || M.runs[0].id); }
  else if (open && open.id === following && (!M.running || M.running.results !== open.results.length)) await show(open.id);
}
follow();
async function poll() { await look(); setTimeout(poll, M?.running ? 2000 : 10000); }
$("#auth").onsubmit = e => { e.preventDefault(); keep($("#key").value.trim()); look(); };
poll();
