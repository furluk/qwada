"use strict";
// The Settings page, which shows the server's draft of a config.
const form = $("#set-form");
let M = null, PV = {};                                       // the last /metrics reading; the PermiVox dashboard: {online, port}, or {} without one
let V = null, now = {}, bad = false, busy = "", phase = null;    // the draft as last answered, as edited here, an edit refused, what is being done, the reload's state
let editTimer = 0, editAsked = 0, answerAsk = null;
const F = formFields(() => { clearTimeout(editTimer); editTimer = setTimeout(sendEdits, 150); drawSettings(); });

const differs = (a, b) => JSON.stringify(a) !== JSON.stringify(b);
const edits = () => Object.fromEntries(Object.entries(now).filter(([k, v]) => differs(v, V.values[k])));
const key = name => name.replaceAll("-", "_");               // a setting's name in PARAMS

/* ---- the fields ---- */
const LIVE_FIELDS = { "temperature": { step: .05, exact: true }, "top-p": { step: .01, min: .01, max: 1, exact: true }, "top-k": { min: -1 },
                      "min-p": { step: .01, max: 1, exact: true }, "repetition-penalty": { step: .01, min: .01, exact: true },
                      "presence-penalty": { step: .05, min: -2, max: 2, exact: true }, "frequency-penalty": { step: .05, min: -2, max: 2, exact: true },
                      "max-tokens": {}, "reasoning-budget-tokens": {}, "thinking-loop-tokens": {} };
const IDLE = ["idle-sleep", "idle-unload"];
const live = (name, o) => {
  const d = V.defaults ? V.defaults[name] / (o.unit || 1) : NaN;
  return F.field(key(name), F.number(now, name, { ...o, auto: num(d) ? `Default (${+d.toFixed(3)})` : "Default" }));
};
function loadFields() {
  const m = V.facts, pick = (name, options, note) => F.field(name, F.select(now, name, options), note);
  return [
    pick("slots", [1, 2, 3, 4, 5, 6, 7, 8].map(n => [n, String(n)])),
    pick("context", F.contexts(m)),
    pick("image_tokens", F.imageSizes(m)),
    m.video ? F.field("video_tokens", F.number(now, "video_tokens", { min: 2048 })) : null,
    m.table ? pick("table_in_ram", [[true, "In RAM"], [false, "On the SSD"]], F.gib(m.table)) : null,
    m.drafters.length ? pick("drafter", [["pack", "In the pack (MTP)"], ...m.drafters.map(d => [d.key, d.title])]) : null,
    pick("kv", [...(now.kv === null ? [[null, "The model's default"]] : []), ...m.kv.map(k => [k, k])]),
    F.field("kv_ram_mib", F.number(now, "kv_ram_mib", { auto: "Automatic" })),
  ].filter(Boolean);
}
let cards = [];                                              // [number, name] of each GPU, once the server has asked
function gpuField() {
  const all = now.gpu === "auto" || cards.length > 1 ? [["auto", "All cards"]] : [];
  return F.field("gpu", F.select(now, "gpu", [...cards.map(([n, name]) => [n, `${n}: ${name}`]), ...all]));
}
const serverFields = () => [
  F.field("port", F.number(now, "port", { min: 1, max: 65535 })),
  F.field("host", F.select(now, "host", [["127.0.0.1", "This PC only"], ["0.0.0.0", "The whole network"]])),
  F.field("allowed_host", F.list(now, "allowed-host")),
  F.check(now, "lazy", "lazy"),
];
function reviewFields() {
  const on = now["local-tool-review"], out = [F.check(now, "local-tool-review", "local_tool_review"),
    F.field("permivox_backend", F.select(now, "permivox-backend", [["auto", "Automatic"], ["embedded", "Embedded"], ["classic", "Classic"]])),
    F.check(now, "permivox-dashboard", "permivox_dashboard")];
  const lock = (x, off) => { x.querySelector("input, select").disabled = off; };
  lock(out[0], !!V.permivox && !on);
  lock(out[1], !!V.permivox || !on);
  lock(out[2], !!V.permivox || !on || now["permivox-backend"] === "classic");
  const run = [V.runs, now].every(x => x?.["local-tool-review"] && x["permivox-dashboard"]);
  if (run) out.push(F.el("div", { className: "wide" }, F.el("button", { type: "button", id: "pv-open", textContent: "Open the dashboard", disabled: !PV.online, onclick: openPermiVox }),
    PV.online ? null : F.el("small", { textContent: ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) ? "It does not run. The server's log says why." : "Only on the PC that the server runs on." })));
  return V.permivox ? [...out, F.el("p", { className: "su-say wide", textContent: V.permivox })] : out;
}
function lockFixed() {
  for (const name of V.fixed) {
    const box = form.querySelector(`[data-name="${key(name)}"]`);
    if (!box) continue;
    box.querySelector("input, select").disabled = true;
    box.querySelector("small")?.remove();
    box.append(F.el("small", { textContent: "The server's command line sets this" }));
  }
}
function drawFields() {
  now = { ...V.values }; bad = false;
  $("#set-models").replaceChildren(...V.models.map(m => F.el("option", { value: m, textContent: m, selected: m === V.model })));
  $("#set-answers").replaceChildren(...Object.entries(LIVE_FIELDS).map(([name, o]) => live(name, o)), F.check(now, "fit-max-tokens", "fit_max_tokens"));
  $("#set-idle").replaceChildren(...IDLE.map(name => live(name, { unit: 60, step: "any" })), ...(V.cuda ? [F.check(now, "exclusive-cuda", "exclusive_cuda")] : []));
  $("#set-memory").hidden = $("#set-shared").hidden = !V.facts;
  $("#set-load").replaceChildren(...(V.facts ? loadFields() : []));
  $("#set-cache").replaceChildren(...(V.facts ? [F.field("cache_ram_mib", F.number(now, "cache_ram_mib")), F.field("cache_disk_mib", F.number(now, "cache_disk_mib")),
    F.field("cache_slots", F.number(now, "cache_slots", { auto: "Default (4)", min: 1 })),
    F.field("vram_reserve_mib", F.number(now, "vram_reserve_mib", { auto: "Default (700)", min: -2000 })), F.field("ram_reserve_mib", F.number(now, "ram_reserve_mib", { auto: "Default (2048)" })), gpuField()] : []));
  $("#set-server").replaceChildren(...serverFields());
  $("#set-review").replaceChildren(...reviewFields());
  $("#set-files").replaceChildren(...[...new Set([V.file, ...V.files])].map(f => F.el("option", { value: f, textContent: f })), F.el("option", { value: "", textContent: "The running settings" }));
  text($("#set-folder"), V.folder); $("#set-folder").title = V.folder;
  lockFixed();
}

/* ---- what the draft is, beside its fields ---- */
const said = v => v === undefined || v === null ? "not set" : typeof v === "string" ? v : JSON.stringify(v);
function drawNotes() {
  const p = (...x) => F.el("p", {}, ...x), out = [];
  if (V.outside) out.push(p("Another program changed this file. Load reads it again."));
  if (V.command && V.applied) out.push(p("To start the server with this file next time: ", F.el("code", { textContent: V.command })));
  if (V.added.length) out.push(p(`Models that are not served yet: ${V.added.join(", ")}.`));
  if (V.removed.length) out.push(p(`Models that this config does not have: ${V.removed.join(", ")}.`));
  if (V.others.length) out.push(p(`Other settings of ${V.model} that differ from the running ones:`),
    F.el("ul", {}, ...V.others.map(o => F.el("li", { textContent: `${o.name}: ${said(o.value)} (running: ${said(o.was)})` }))));
  if (V.exposed) out.push(p("With this address, every device in the network can use the model. Start the server with --api-key and a key of your own."));
  if (V.restart.length) out.push(p(`${V.saved ? "Restart" : "Save, then restart"} the server to use the changed ${V.restart.join(", ")}.`),
    V.saved ? F.el("button", { type: "button", textContent: "Restart…", onclick: () => askStop(true) }) : null);
  $("#set-notes").replaceChildren(...out.filter(Boolean));
}
function took(answer) {                                      // an answer to an edit: the fields stay, for what is typed meanwhile
  const sent = V?.values;
  V = answer;
  for (const [k, v] of Object.entries(V.values)) if (!sent || !differs(now[k], sent[k]) || k.startsWith("permivox")) now[k] = v;
  $("#set-review").replaceChildren(...reviewFields());
  lockFixed(); drawNotes();
}
let sending = Promise.resolve();                             // one edit after the other: each tells what changed since the last answer
function sendEdits() {
  clearTimeout(editTimer); editTimer = 0;
  return sending = sending.then(async () => {
    if (!V || !bad && !Object.keys(edits()).length) return;
    const sent = { ...now };
    editAsked++; setError("");
    try {
      const answer = await ask("v1/settings", { model: V.model, values: edits() });
      V.values = sent; bad = false; took(answer);
    } catch (e) { bad = true; setError(e.message); }
    drawSettings();
    if (!bad) preview();
  });
}
async function preview() {
  const n = editAsked, model = V.model;
  $("#set-takes-card").hidden = !V.facts;
  if (!V.facts) return;
  try {
    const p = await ask("v1/settings/preview", { model });
    if (n !== editAsked || model !== V.model || !p.ram) return;
    if (differs(cards, p.cards)) { cards = p.cards; form.querySelector('[data-name="gpu"]').replaceWith(gpuField()); lockFixed(); drawSettings(); }
    $("#set-takes").replaceChildren(F.el("div", { className: "su-mem", data: { s: p.status } }, F.el("h3", {}, "What it takes", F.el("span", { textContent: F.STATUS[p.status] })),
      F.bar("RAM", p.ram, p.machine_ram, p.free_ram), p.vram.length ? F.bar("VRAM", p.vram, p.card_vram) : null,
      p.notes.length ? F.el("ul", {}, ...p.notes.map(x => F.el("li", { textContent: x }))) : null));
  } catch (e) { setError(e.message); }
}
document.addEventListener("ram-freed", () => { if (V) preview(); });
function show(answer) { V = answer; drawFields(); drawNotes(); preview(); drawSettings(); }
const refresh = async model => show(await ask(`v1/settings${model ? `?model=${encodeURIComponent(model)}` : ""}`));
function setError(why) { $("#set-error").hidden = !why; text($("#set-error"), why); }

// the footer's state and buttons, on every poll too
function drawSettings() {
  const st = M?.settings || {}, waiting = st.phase === "waiting" || st.phase === "reloading", running = st.running || 0;
  if (phase !== st.phase) {                                  // a reload began or ended
    phase = st.phase;
    if (V && !waiting && !editTimer) ask(`v1/settings?model=${encodeURIComponent(V.model)}`).then(a => { took(a); drawSettings(); }, () => {});
  }
  if (!V) return;
  const pending = editTimer !== 0, wrong = bad || !!$("#set-form").querySelector("input:invalid"), ready = !waiting && !busy && !wrong;
  const { applied, saved } = V;
  text($("#set-file"), V.file);
  text($("#set-status"), busy || (st.phase === "waiting" ? `Reloads when ${running === 1 ? "the running request ends" : `the ${running} running requests end`}.`
    : st.phase === "reloading" ? "Reloading the model."
    : (st.phase === "failed" && !applied ? `The model did not start with these settings, so the ones from before run again. ${st.error} ` : "")
      + (applied ? saved ? "Running and saved." : V.restart.length ? "Not saved." : "Running, not saved." : saved ? "Saved, not applied." : "Not applied, not saved.")));
  text($("#set-apply"), V.reload ? "Reload and apply" : "Apply");
  $("#set-apply").disabled = !ready || applied && !pending;
  $("#set-save").disabled = !!busy || wrong || saved && !pending;
  $("#set-save-as").disabled = !!busy || wrong;
  $("#set-load-file").disabled = !!busy || waiting;
  for (const box of form.querySelectorAll("[data-name]")) {
    const name = Object.keys(now).find(k => key(k) === box.dataset.name);
    if (V.runs && differs(now[name], V.runs[name])) box.dataset.diff = ""; else delete box.dataset.diff;
  }
}

/* ---- a question in the footer: yes, no, or a file name ---- */
function question(what, yes, then, name) {
  answerAsk = then;
  $("#set-ask").hidden = !what; $("#set-do").hidden = !!what;
  if (!what) return;
  text($("#set-question"), what); text($("#set-yes"), yes);
  $("#set-name").hidden = name === undefined; $("#set-name").required = name !== undefined; $("#set-name").value = name || "";
  (name === undefined ? $("#set-yes") : $("#set-name")).focus();
}
$("#set-ask").onsubmit = e => { e.preventDefault(); const then = answerAsk, name = $("#set-name").value.trim(); question(""); then(name); };
$("#set-no").onclick = () => question("");

/* ---- what the buttons do ---- */
async function work(what, run, anyway) {                       // `anyway`: also when the last edit was refused
  busy = what; drawSettings();
  try {
    await sendEdits();
    if (!bad || anyway) { setError(""); await run(); }
  } catch (e) { setError(e.message); }
  busy = ""; drawSettings();
}
const loadFile = file => work("Reading the file.", async () => show(await ask("v1/settings/load", { config: file || null })), true);
$("#set-load-file").onclick = () => {
  const file = $("#set-files").value;
  if (V.applied || V.saved) return loadFile(file);
  question("The changes here are neither running nor saved. Loading replaces them.", "Load anyway", () => loadFile(file));
};
$("#set-apply").onclick = () => work("Checking the settings.", async () => {
  const r = await ask("v1/settings/apply", { model: V.model });
  if (r.status === "reload" && M?.settings) M.settings = { ...M.settings, phase: phase = "waiting", running: M.running };
  await took(await ask(`v1/settings?model=${encodeURIComponent(V.model)}`));
});
const saveFile = (name, overwrite) => work("Saving.", async () => {
  const r = await ask("v1/settings/save", { name, overwrite });
  if (r.status === "exists") return question(`${r.name} exists already.`, "Replace it", () => saveFile(name, true));
  if (r.status === "changed") return question(`Another program changed ${r.name} in the meantime. Saving overwrites that.`, "Overwrite", () => saveFile(name, true));
  await refresh(V.model);
});
$("#set-save").onclick = () => saveFile();
$("#set-save-as").onclick = () => question("New file:", "Save", name => saveFile(name), V.file.replace(/\.json$/i, " 2.json"));
$("#set-models").onchange = () => work("Reading the model's settings.", () => refresh($("#set-models").value), true);
$("#set-form").onsubmit = e => e.preventDefault();
$("#set-form").addEventListener("input", () => drawSettings());
function setState() { /* the bar at the bottom and the question tell it here */ }
function openPermiVox() { window.open(`http://127.0.0.1:${PV.port}/#suggestions`, "_blank", "popup,noopener,width=1200,height=860"); }

/* ---- polling ---- */
async function firstLook() {                                 // the first look: the running model's settings
  $("#none").hidden = !!M.settings;
  if (!M.settings) return;
  if (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) PV = await ask("api/permivox").catch(() => ({}));
  try { await refresh(); } catch (e) { setError(e.message); }
  $("#main").hidden = $("#set-do").hidden = !V;
  $("#set-foot").hidden = false;
}
async function poll() {
  try {
    M = await ask("metrics"); $("#auth").hidden = true;
    if (!V) await firstLook();
  } catch (e) { M = null; }
  drawSettings(); drawStop();
  setTimeout(poll, 1500);
}
$("#auth").onsubmit = e => { e.preventDefault(); keep($("#key").value.trim()); };
addEventListener("load", poll);                              // with the other files there
