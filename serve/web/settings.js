"use strict";
// The settings dialog: the config file's settings for the shown model, and the GPU's reservation in the sidebar.
const dlg = $("#settings");
let V = null, liveNow = {}, loadNow = {}, plan = null, sending = "", inUse = "";    // the file's settings, as edited here, what they take
const F = formFields(() => { clearTimeout(previewTimer); previewTimer = setTimeout(preview, 150); });
let previewTimer = 0, previewAsked = 0;

async function ask(path, body) {
  const r = await (body ? post(path, body) : fetch(path, { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} }));
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error?.message || `HTTP ${r.status}`);
  return data;
}
// the settings that differ from the file's
const edits = (now, was) => Object.fromEntries(Object.entries(now).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(was[k])));

const LIVE_FIELDS = [
  ["temperature", "Temperature", "0 always takes the likeliest token.", { step: .05, exact: true }],
  ["top-p", "Top-p", "Keeps the likeliest tokens up to this total probability. 1: off.", { step: .01, min: .01, max: 1, exact: true }],
  ["top-k", "Top-k", "Keeps this many of the likeliest tokens. 0: off.", { min: -1 }],
  ["min-p", "Min-p", "Drops tokens this much less likely than the likeliest. 0: off.", { step: .01, max: 1, exact: true }],
  ["max-tokens", "Tokens per answer", "0: up to the end of the context.", {}],
  ["reasoning-budget-tokens", "Tokens for thinking", "The answer starts at this many. 0: no limit.", {}],
  ["idle-sleep", "Sleep when idle for", "Minutes, 0: never. All models.", { unit: 60, step: "any" }],
  ["idle-unload", "Unload when idle for", "Minutes, 0: never. All models.", { unit: 60, step: "any" }],
];
function fixed(name, field) {
  if (V.fixed.includes(name)) {
    const i = field.querySelector("input, select");
    i.disabled = true; field.title = "Set on the server's command line";
  }
  return field;
}
function liveFields() {
  return LIVE_FIELDS.map(([name, label, note, o]) => {
    const d = V.defaults[name] / (o.unit || 1);
    return fixed(name, F.field(label, F.number(liveNow, name, { ...o, auto: `Default (${num(d) ? +d.toFixed(3) : "-"})` }), note));
  });
}
function loadFields() {
  const m = V.facts, s = loadNow, f = (name, label, input, note) => fixed(name, F.field(label, input, note));
  return [
    f("slots", "Slots", F.select(s, "slots", [1, 2, 3, 4, 5, 6, 7, 8].map(n => [n, String(n)])), "Requests served at the same time."),
    f("context", "Tokens per slot", F.select(s, "context", F.contexts(m)), "The longest conversation, answers included."),
    f("image_tokens", "Tokens per image", F.select(s, "image_tokens", F.imageSizes(m)), "More tokens show the model finer detail."),
    m.video ? f("video_tokens", "Tokens per video", F.number(s, "video_tokens", { min: 2048 }), "The most one video can take.") : null,
    m.table ? f("table_in_ram", "n-gram table", F.select(s, "table_in_ram", [[true, "In RAM"], [false, "On the SSD"]]), `${F.gib(m.table)}. In RAM, long prompts start sooner.`) : null,
    m.drafters.length ? f("drafter", "Drafter", F.select(s, "drafter", [["pack", "In the pack (MTP)"], ...m.drafters.map(d => [d.key, d.title])]), "Changes the speed, not the answers' quality.") : null,
    f("kv", "K/V format", F.select(s, "kv", [...(s.kv === null ? [[null, "The model's default"]] : []), ...m.kv.map(k => [k, k])]), "Fewer bits take less memory and are less exact."),
    f("kv_ram_mib", "RAM for long conversations", F.number(s, "kv_ram_mib", { auto: "Automatic" }), "MiB, for what does not fit on the card."),
    f("cache_ram_mib", "RAM for idle conversations", F.number(s, "cache_ram_mib"), "MiB. All models."),
    f("cache_disk_mib", "Disk for idle conversations", F.number(s, "cache_disk_mib"), "MiB. All models."),
    f("vram_reserve_mib", "VRAM left to other programs", F.number(s, "vram_reserve_mib", { auto: "Default (700)", min: -2000 }), "MiB. More experts fit on the card with less. All models."),
  ].filter(Boolean);
}
const openSettings = async () => {
  setError("");
  try { V = await ask("v1/settings"); } catch (e) { V = null; setError(e.message); }
  $("#set-form").hidden = !V;
  if (V) {
    liveNow = { ...V.live }; loadNow = { ...V.load }; plan = null;
    const cut = Math.max(V.config.lastIndexOf("/"), V.config.lastIndexOf("\\")), file = inUse = V.config.slice(cut + 1);
    text($("#set-model"), V.model); text($("#set-file"), V.config); text($("#set-folder"), V.config.slice(0, cut));
    $("#set-files").replaceChildren(...[...new Set([file, ...V.files])].map(f => F.el("option", { value: f, textContent: f })));
    fileChosen();
    $("#set-restart").hidden = !V.restart.length;
    text($("#set-restart"), `Restart the server to use this file's ${V.restart.join(", ")}.`);
    if (V.error) setError(V.error);
    $("#set-live-card").hidden = !V.live;
    if (V.live) $("#set-live").replaceChildren(...liveFields());
    $("#set-load-card").hidden = !V.load;
    if (V.load) { $("#set-load").replaceChildren(...loadFields()); preview(); }
  }
  drawSettings();
  if (!dlg.open) dlg.showModal();
};
function fileChosen() { text($("#set-open"), $("#set-files").value === inUse ? "Read again" : "Switch"); }
$("#set-files").onchange = fileChosen;
$("#set-open").onclick = async () => {
  sending = "Checking the file."; drawSettings(); setError("");
  try {
    await ask("v1/settings/open", { config: $("#set-files").value });
    sending = "Switching.";
    while (["waiting", "reloading"].includes((await ask("metrics")).settings.phase)) await new Promise(r => setTimeout(r, 500));
    if (dlg.open) await openSettings();
  } catch (e) { setError(e.message); }
  sending = ""; drawSettings();
};
function setError(why) { $("#set-error").hidden = !why; text($("#set-error"), why); }
async function preview() {
  const n = ++previewAsked;
  setError("");
  if (V?.load) {
    try {
      const p = await ask("v1/settings/preview", { model: V.model, load: edits(loadNow, V.load) });
      if (n !== previewAsked) return;
      plan = p;
      $("#set-takes").replaceChildren(F.el("div", { className: "su-mem", data: { s: p.status } }, F.el("h3", {}, "What it takes", F.el("span", { textContent: F.STATUS[p.status] })),
        F.bar("RAM", p.ram, p.machine_ram, p.free_ram), p.vram.length ? F.bar("VRAM", p.vram, p.card_vram) : null,
        p.notes.length ? F.el("ul", {}, ...p.notes.map(x => F.el("li", { textContent: x }))) : null));
    } catch (e) { if (n === previewAsked) { plan = null; setError(e.message); } }
  }
  drawSettings();
}
// the button and the reload's progress, on every poll too
function drawSettings() {
  $("#open-settings").hidden = !M?.settings;
  const st = M?.settings || {}, waiting = st.phase === "waiting" || st.phase === "reloading";
  const running = st.running || 0;
  text($("#set-status"), st.phase === "waiting" ? `Reloads when ${running === 1 ? "the running request ends" : `the ${running} running requests end`}.`
    : st.phase === "reloading" ? "Reloading the model." : sending ? sending : st.phase === "failed" ? `The model did not start with the new settings, so the old ones are back. ${st.error}` : "");
  if (!V) return;
  $("#set-open").disabled = waiting || sending;
  const changed = Object.keys(edits(liveNow, V.live || {})).length + Object.keys(edits(loadNow, V.load || {})).length;
  text($("#set-save"), plan?.reload ? "Save and reload" : "Save");
  $("#set-save").disabled = !changed || waiting || sending;
}
$("#set-form").onsubmit = async e => {
  e.preventDefault();
  sending = "Saving."; drawSettings(); setError("");
  try {
    await ask("v1/settings", { model: V.model, live: edits(liveNow, V.live || {}), load: edits(loadNow, V.load || {}) });
    await openSettings();
  } catch (err) { setError(err.message); }
  sending = ""; drawSettings();
};
$("#open-settings").onclick = openSettings;
$("#set-close").onclick = () => dlg.close();
dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });    // beside the dialog

/* ---- exclusive CUDA: who sees the card ---- */
let claimError = "";
function drawClaim(c, state) {
  $("#claim").hidden = !c;
  if (!c) return;
  const loaded = state !== "unloaded" && state !== "loading";
  text($("#claim-note"), c.reserved ? "Reserved" : c.left ? "Still hidden" : c.wanted && state === "asleep" ? "Open during sleep" : "Open");
  text($("#claim-text"), claimError || (c.left ? "An engine ended without giving the GPU back. The server is releasing it. If it stays hidden, run: qwada release-gpu"
    : c.note && !loaded ? "The engine ended unexpectedly. The GPU has been given back."
    : c.others.length ? `Another engine has a GPU reserved (process ${c.others.join(", ")}).`
    : c.reserved ? "Programs that start now cannot use CUDA on it."
    : c.wanted ? "Reserved again when the model runs."
    : "Another CUDA program can fill the card, and Windows then slows the engine down."));
  const b = $("#claim-set");
  text(b, c.wanted ? "Give back" : "Reserve");
  b.disabled = state === "loading";
}
$("#claim-set").onclick = async () => {
  $("#claim-set").disabled = true;
  try { await ask("v1/gpu", { reserve: !M.gpu_claim.wanted }); claimError = ""; } catch (e) { claimError = e.message; }
};
