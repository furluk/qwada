"use strict";
// The setup page. It holds the settings; the setup server works out what they take and writes the file.
const $ = s => document.querySelector(s);
const token = location.hash.slice(1);
let S, P = null, busy = false;                  // the page's start data, the last plan, a run in progress
const setup = () => S.setup;

async function call(path, body) {
  const r = await fetch(`api/${path}`, { method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-Setup-Token": token },
                                         body: body ? JSON.stringify(body) : undefined });
  const data = await r.json().catch(() => ({ error: "no answer" }));
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
const { el, gib, count, field, number, select, check, contexts, imageSizes, bar, STATUS } = formFields(() => changed());

const PAGING = "When a program allocates on a card that is full, Windows moves some of the engine's memory from the card to system RAM. "
  + "It stays there, and replies are much slower until the engine restarts. This hides the card from CUDA programs that start while the engine runs, "
  + "such as PyTorch or another AI server, so they cannot cause that. Games, browsers, WSL2 and Docker still see the card: keep them closed, or "
  + "connect the monitor to another graphics card. It changes the NVIDIA driver's global \"CUDA - GPUs\" setting. The engine puts it back when it ends or sleeps.";

function modelCard(m) {
  const s = setup().models[m.key];
  const more = [];
  if (m.table) more.push(field("n-gram table", select(s, "table_in_ram", [[null, "Automatic"], [true, "In RAM"], [false, "On the SSD"]], { path: `${m.key}.table_in_ram` }),
    `${gib(m.table)}. In RAM, long prompts start sooner.`));
  if (m.drafters.length) more.push(field("Drafter", select(s, "drafter", [[null, "Automatic"], ["pack", "In the pack (MTP)"], ...m.drafters.map(d => [d.key, d.title])], { path: `${m.key}.drafter` }),
    "Proposes tokens that the model checks. It changes the speed, not the answers' quality."));
  more.push(field("K/V format", select(s, "kv", [[null, "Automatic"], ...m.kv.map(k => [k, k])], { path: `${m.key}.kv` }), "How conversations are stored. Fewer bits take less memory and are less exact."));
  more.push(field("RAM for long conversations", number(s, "kv_ram_mib", { auto: "Automatic", path: `${m.key}.kv_ram_mib` }), "MiB, shared by all slots, for what does not fit on the card."));
  if (m.video) more.push(field("Tokens per video", number(s, "video_tokens", { min: 2048 }), "The most one video can take."));
  return el("section", { className: "card" }, el("div", { className: "hd" }, el("b", { textContent: m.title }), el("span", { textContent: P?.models?.[m.key]?.pack ? "Downloaded" : "" , data: { pack: m.key } })),
    el("div", { className: "su-body" },
      field("Slots", select(s, "slots", [1, 2, 3, 4, 5, 6, 7, 8].map(n => [n, String(n)])), "Requests served at the same time."),
      field("Tokens per slot", select(s, "context", contexts(m)), "The longest conversation, answers included."),
      field("Tokens per image", select(s, "image_tokens", imageSizes(m)), "More tokens show the model finer detail."),
      el("details", {}, el("summary", { textContent: "More for this model" }), el("div", { className: "su-body" }, ...more))));
}

function build() {
  const m = S.machine, sh = setup().shared;
  $("#machine").textContent = `${m.cards.map(c => c.name).join(", ") || "No usable GPU"} · ${Math.round(m.ram)} GiB RAM`;
  $("#models").replaceChildren(...S.models.map(x => {
    const i = el("input", { type: "checkbox", checked: x.key in setup().models });
    i.onchange = () => {
      if (i.checked) setup().models[x.key] = { ...x.defaults }; else delete setup().models[x.key];
      cards(); changed();
    };
    return el("label", { className: "su-model" }, i, el("span", {}, x.title, el("small", { data: { size: x.key } })));
  }));
  cards();
  $("#config").value = setup().config; $("#models_dir").value = setup().models_dir;
  $("#configs").replaceChildren(...S.configs.map(c => el("option", { value: c })));
  const gpus = [...m.cards.map(c => [String(c.index), `${c.index}: ${c.name}`]), ...(m.cards.length > 1 ? [["auto", "All cards"]] : [])];
  const hosts = el("input", { value: sh.allowed_hosts.join(", "), placeholder: "None", spellcheck: false });
  hosts.oninput = () => { sh.allowed_hosts = hosts.value.split(",").map(x => x.trim()).filter(Boolean); changed(); };
  const minutes = name => number(sh, name, { unit: 60, step: "any" });
  $("#shared").replaceChildren(
    field("GPU", select(sh, "gpu", gpus)),
    field("VRAM left to other programs", number(sh, "vram_reserve_mib", { auto: "Automatic (700)", min: m.windows ? -2000 : 0 }), "MiB. More experts fit on the card with less."),
    m.windows ? check(sh, "exclusive_cuda", "Exclusive CUDA", PAGING) : null,
    field("RAM for idle conversations", number(sh, "cache_ram_mib", { auto: "Automatic", path: "shared.cache_ram_mib" }), "MiB. Going back to one is instant."),
    field("Disk for idle conversations", number(sh, "cache_disk_mib"), "MiB. They also survive a restart."),
    field("Sleep when idle for", minutes("idle_sleep"), "Minutes, 0: never. Frees the card for other programs; the next request wakes the model in about two seconds."),
    field("Unload when idle for", minutes("idle_unload"), "Minutes, 0: never. Frees all memory; the next request loads the model again."),
    field("Port", number(sh, "port", { min: 1, max: 65535 })),
    field("Listen on", select(sh, "host", [["127.0.0.1", "This PC only"], ["0.0.0.0", "The whole network"]])),
    field("Other host names", hosts, "Names clients use for this server, separated by commas, such as host.docker.internal:8080."));
}
const cards = () => $("#cards").replaceChildren(...S.models.filter(m => m.key in setup().models).map(modelCard));

/* ---- what the settings take ---- */
function draw() {
  const errors = P.errors || [];
  $("#error").hidden = !errors.length; $("#error").textContent = errors.join(" ");
  $("#run").disabled = busy || errors.length > 0;
  if (errors.length) return;
  const m = S.machine, card = m.cards.find(c => String(c.index) === setup().shared.gpu.split(",")[0]) || m.cards[0];
  $("#memory").replaceChildren(...S.models.filter(x => P.models[x.key]).map(x => {
    const r = P.models[x.key];
    return el("div", { className: "su-mem", data: { s: r.status } }, el("h3", {}, x.title, el("span", { textContent: STATUS[r.status] })),
      bar("RAM", r.ram, m.ram, P.free_ram), r.vram.length ? bar("VRAM", r.vram, card.vram) : null,
      r.notes.length ? el("ul", {}, ...r.notes.map(n => el("li", { textContent: n }))) : null);
  }));
  $("#free").textContent = `${gib(P.free_ram)} RAM free now`;
  $("#warn-card").hidden = !P.warnings.length;
  $("#warnings").replaceChildren(...P.warnings.map(w => el("li", { textContent: w })));
  $("#disk").textContent = P.disk_need ? `${gib(P.disk_need / 2 ** 30)} to download and build` : "";
  $("#download-row").hidden = !P.todo.length; $("#todo").textContent = P.todo.join(", ");
  $("#tune-row").hidden = !S.models.some(x => x.tunes && P.models[x.key]);
  $("#config-note").textContent = P.exists ? "Exists, will be changed" : "New file";
  $("#config-text").textContent = P.config_text;
  if (!busy) $("#run").textContent = $("#download").checked && P.todo.length ? "Write the config and download" : P.exists ? "Change the config" : "Write the config";
  // what an automatic choice came out as
  for (const e of document.querySelectorAll("[data-auto]")) {
    const [who, name] = [e.dataset.auto.slice(0, e.dataset.auto.lastIndexOf(".")), e.dataset.auto.split(".").pop()];
    if (!who) continue;
    const v = (who === "shared" ? P.chosen.shared : P.chosen.models[who])?.[name];
    if (v === undefined || v === null) continue;
    if (e.tagName === "INPUT") e.placeholder = `Automatic (${v})`;
    else if (e.options[0].value === "null") {
      const same = [...e.options].find(o => o.value === JSON.stringify(v));
      e.options[0].textContent = `Automatic (${same ? same.textContent : v})`;
    }
  }
  for (const x of S.models) {
    const have = P.packs[x.key], note = document.querySelector(`[data-size="${x.key}"]`), pack = document.querySelector(`[data-pack="${x.key}"]`);
    note.textContent = have ? "Downloaded" : `${gib(x.download / 2 ** 30)} to download${x.builds ? ", then the pack is built" : ""}`;
    if (pack) pack.textContent = have ? "Downloaded" : "Not downloaded yet";
  }
}
let timer = 0, asked = 0;
function changed() { clearTimeout(timer); timer = setTimeout(replan, 150); }
async function replan() {
  const n = ++asked;
  let answer;
  try { answer = await call("plan", setup()); } catch (e) { answer = { errors: [e.message] }; }
  if (n !== asked) return;                       // a later change is on its way
  P = answer; draw();
}
async function openConfig() {
  try {
    S = await call("open", { config: $("#config").value, models_dir: $("#models_dir").value });
    build(); await replan();
  } catch (e) { P = { errors: [e.message] }; draw(); }
}
$("#config").onchange = openConfig;
$("#models_dir").onchange = () => { setup().models_dir = $("#models_dir").value; changed(); };

/* ---- the file dialog: the setup server lists the folders, since a browser does not tell a file's path ---- */
let picking = null;                             // the field it fills
const join = (folder, name) => folder.replace(/[\\/]$/, "") + (folder.includes("\\") ? "\\" : "/") + name;
function picked(path) {
  $("#files").close();
  picking.value = path; picking.dispatchEvent(new Event("change"));
}
async function browse(folder) {
  let d;
  try { d = await call("files", { folder }); } catch (e) { $("#files-error").hidden = false; $("#files-error").textContent = e.message; return; }
  $("#files-error").hidden = true;
  $("#files-folder").textContent = d.folder;
  const row = (name, kind, go) => { const b = el("button", { type: "button", data: { kind }, textContent: name }); b.onclick = go; return b; };
  const configs = picking.id === "config" ? d.configs.map(c => row(c, "file", () => picked(join(d.folder, c)))) : [];
  $("#files-list").replaceChildren(...(d.parent ? [row("Up one folder", "up", () => browse(d.parent))] : d.drives.map(x => row(x, "folder", () => browse(x)))),
    ...configs, ...d.folders.map(f => row(f, "folder", () => browse(join(d.folder, f)))));
  $("#files-list").scrollTop = 0;
}
async function pick(field, title) {
  picking = field;
  $("#files-title").textContent = title; $("#files-use").hidden = field.id === "config";
  await browse(field.id === "config" ? field.value.replace(/[^\\/]*$/, "") || "." : field.value || ".");
  $("#files").showModal();
}
$("#pick-config").onclick = () => pick($("#config"), "Choose a config file");
$("#pick-models").onclick = () => pick($("#models_dir"), "Choose the models folder");
$("#files-use").onclick = () => picked($("#files-folder").textContent);
$("#files-close").onclick = () => $("#files").close();
$("#files").addEventListener("click", e => { if (e.target === $("#files")) $("#files").close(); });    // beside the dialog
$("#form").onsubmit = e => e.preventDefault();
$("#download").onchange = () => draw();

/* ---- the run ---- */
$("#run").onclick = async () => {
  busy = true; $("#run").disabled = true;
  try {
    const r = await call("run", { setup: setup(), download: $("#download").checked, tune: $("#tune").checked && !$("#tune-row").hidden });
    $("#result").hidden = false;
    $("#command").textContent = r.command;
    $("#steps").replaceChildren(el("div", { data: { s: "done" } }, `Wrote ${r.config}${r.backup ? ` (the old one: ${r.backup.split(/[\\/]/).pop()})` : ""}`, el("b", { textContent: "Done" })));
    if (r.job) return follow();
  } catch (e) { P = { ...P, errors: [e.message] }; }
  busy = false; await (P.errors?.length ? draw() : replan());
};
async function follow() {
  let j;
  try { j = await call("job"); } catch (e) { j = null; }
  if (j) {
    const first = $("#steps").firstElementChild;
    $("#steps").replaceChildren(...(first ? [first] : []), ...j.steps.map(s => {
      const now = s.state === "running" && j.size ? `${(j.bytes / j.size * 100).toFixed(1)}% of ${gib(j.size / 2 ** 30)}` : { waiting: "Waiting", running: "Running", done: "Done", failed: "Failed", stopped: "Stopped" }[s.state];
      return el("div", { data: { s: s.state } }, s.title, el("b", { textContent: now }));
    }));
    const log = $("#log"), end = log.scrollHeight - log.scrollTop - log.clientHeight < 20;
    log.hidden = !j.log.length; log.textContent = j.log.join("\n");
    if (end) log.scrollTop = log.scrollHeight;
  }
  const running = !j || j.state === "running";
  $("#stop").hidden = !running; $("#serve").hidden = running;
  if (running) return setTimeout(follow, 1000);
  busy = false;
  await replan();
  if (j.error) { $("#error").hidden = false; $("#error").textContent = j.error; }
}
$("#stop").onclick = () => call("stop", {});
$("#copy").onclick = async () => { await navigator.clipboard.writeText($("#command").textContent); $("#copy").textContent = "Copied"; setTimeout(() => $("#copy").textContent = "Copy", 1500); };

(async () => {
  try { S = await call("start"); } catch (e) {
    document.querySelector("main").replaceChildren(el("p", { className: "su-err", textContent: "Open the address that the terminal shows." }));
    return;
  }
  if (!Object.keys(setup().models).length) setup().models[S.models[0].key] = { ...S.models[0].defaults };
  build(); await replan();
})();
