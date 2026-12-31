"use strict";
// The speed test under way: how far it is, the model's load, the warm-up, and what each slot reads or writes. Every number has its place.
function liveView(el, C, box) {
  const LOOK_MS = 1000;                                       // the page looks again after this time
  const SPAN = 60;                                            // seconds of speed that the curves show
  let shape = "", parts = {}, samples = [], last = {}, told = {};
  const set = (e, v) => { if (e.textContent !== v) e.textContent = v; };
  const whole = v => Math.round(v).toLocaleString("en");
  function bar(name) {
    const label = el("span", { textContent: name }), value = el("b"), fill = el("i"), track = el("div", { className: "lv-track", role: "progressbar", "aria-label": name, "aria-valuemin": 0, "aria-valuemax": 100 }, fill);
    return { box: el("div", { className: "lv-bar" }, el("p", {}, label, value), track), value,
      to(share, said) {                                       // `share`: 0 to 1, or null when it is not known
        track.classList.toggle("wait", share === null);
        fill.style.width = share === null ? "" : `${Math.max(0, Math.min(1, share)) * 100}%`;
        if (share === null) track.removeAttribute("aria-valuenow"); else track.setAttribute("aria-valuenow", Math.round(share * 100));
        set(value, said);
      } };
  }
  function speed(name, key, color) {
    const value = el("b"), when = el("small"), curve = el("div", { className: "lv-curve" });
    return { box: el("div", { className: "lv-speed" }, el("div", {}, el("p", {}, el("span", { textContent: name }), when), el("p", {}, value, el("small", { textContent: "tok/s" }))), curve),
      to(v, now) {                                            // `now`: it goes on at this moment, else `v` is the last one
        set(value, v ? whole(v) : "-"); set(when, v ? now ? "Now" : "Last" : "");
        curve.replaceChildren(C.spark(samples.map(s => s[key]), SPAN, color));
      } };
  }
  function slot(i) {
    const name = el("span", { textContent: `Slot ${i + 1}` }), doing = el("span"), amount = el("span"), rate = el("b"), fill = el("i"), track = el("div", { className: "lv-track" }, fill);
    let before = 0;
    return { at: undefined, ended: null, most: null, read: false, timers: [], box: el("div", { className: "lv-slot" }, name, track, el("p", {}, doing, amount), rate),
      to(share, said, tokS, state, tokens = "", ended = false) {
        track.classList.toggle("jump", ended || track.dataset.s !== state || share < before);      // it glides forward only, within one piece of work
        before = share;
        track.dataset.s = state; track.classList.toggle("wait", share === null);
        fill.style.width = share === null ? "" : `${Math.max(0, Math.min(1, share)) * 100}%`;
        set(doing, said); set(amount, tokens); set(rate, tokS ? `${whole(tokS)} tok/s` : "");
      } };
  }
  function build(wanted, n) {
    if (shape === wanted) return;
    shape = wanted; parts = { all: bar("Whole test") };
    if (n.step === "loading") parts.step = bar("Loading the model");
    if (n.step === "warming up") parts.step = bar("Warming up");
    const busy = n.step === "measuring";
    if (busy) { parts.read = speed("Reading, all slots", "read", "#338ced"); parts.write = speed("Writing, all slots", "write", "var(--accent)"); parts.slots = Array.from({ length: n.slots }, (_, i) => slot(i)); }
    parts.facts = ["GPU", "Power", "Temperature", "VRAM", "CPU", "RAM"].map(k => { const v = el("dd"); return { box: el("div", {}, el("dt", { textContent: k }), v), v }; });
    parts.gpu = el("dl", { className: "lv-gpu" }, ...parts.facts.map(f => f.box));
    box.replaceChildren(parts.all.box, ...(parts.step ? [parts.step.box] : []),
      ...(busy ? [el("div", { className: "lv-speeds" }, parts.read.box, parts.write.box), el("div", { className: "lv-slots" }, ...parts.slots.map(s => s.box))] : []), parts.gpu);
  }
  // What a slot did since the last look, then what it does now: a prompt or a reply that ended in between is shown whole for a moment.
  function drawSlots(now) {
    const reading = now.slots.filter(s => s.state === "prefill"), known = reading.some(s => s.prefill_done !== null);
    const read = (tokens, tokS) => ["Reads", tokens, tokens, tokS, "read"], of = (a, b) => `${whole(a)} of ${whole(b)} tokens`;
    parts.slots.forEach((row, i) => {
      const s = now.slots.find(x => x.id === i), steps = [];
      const show = (said, a, b, tokS, state) => () => row.to(1, said, tokS, state, a === b ? of(a, b) : `${whole(a)} tokens`, true);
      if (s) {
        const r = s.last_reply, first = row.at === undefined;
        if (!first && r && r.at !== row.at) {
          if (!row.read) steps.push(show(...read(r.prompt_tokens, 0)));
          steps.push(show("Done", r.generated, r.max_tokens, 0, "write"));
          row.ended = r; row.read = false;
        }
        row.at = r?.at ?? null;
        if (s.state === "decoding") { row.most = s.max_tokens; if (!row.read) steps.push(show(...read(s.prompt_tokens, s.prefill_tok_s))); row.read = true; }
      }
      steps.push(() => {
        if (!s || s.state === "idle") { const r = row.ended; return row.to(r ? 1 : 0, r ? "Done" : "", 0, "done", r ? r.generated === r.max_tokens ? of(r.generated, r.max_tokens) : `${whole(r.generated)} tokens` : ""); }
        if (s.state === "decoding") return row.to(s.max_tokens ? s.generated / s.max_tokens : null, "Writes", s.tok_s, "write", s.max_tokens ? of(s.generated, s.max_tokens) : `${whole(s.generated)} tokens`);
        if (s.prefill_done === null) return row.to(known ? 0 : null, known ? "Waits for its turn" : "Reads", 0, "read", known ? "" : `${whole(s.prompt_tokens)} tokens`);
        row.to(s.prefill_done / s.prompt_tokens, "Reads", now.read, "read", of(s.prefill_done, s.prompt_tokens));
      });
      row.timers.forEach(clearTimeout);
      row.timers = steps.slice(1).map((step, k) => setTimeout(step, (k + 1) * LOOK_MS / steps.length));
      steps[0]();
    });
  }
  // `n`: the test's step, null when nothing is measured; `done`: finished measurements; `now`: the engine's telemetry
  function draw(n, done, now) {
    box.hidden = !n || !n.alias;
    if (box.hidden) { shape = ""; return; }
    if (n.step === "unloading" && parts.slots) {               // the last replies are shown whole too, for one look
      parts.all.to(n.total ? done / n.total : 0, n.total ? `${done} of ${n.total} measurements` : "");
      const wrote = n.wrote?.every(x => x === n.wrote[0]) ? n.wrote[0] : 0;      // which slot wrote which reply is not known here
      parts.slots.forEach(row => { row.timers.forEach(clearTimeout); row.to(1, "Done", 0, "write", wrote ? `${whole(wrote)}${wrote === row.most ? ` of ${whole(wrote)}` : ""} tokens` : "", true); });
      parts.slots = null; shape = "";
      return;
    }
    build(`${n.step} ${n.slots} ${n.alias}`, n);
    parts.all.to(n.total ? done / n.total : 0, n.total ? `${done} of ${n.total} measurements` : "");
    if (n.step === "loading") { const at = now?.load?.percent; parts.step.to(at ? at / 100 : null, at ? `${at}%` : ""); }
    if (n.step === "warming up") {
      const left = n.for_s - (Date.now() / 1000 - n.since);
      parts.step.to(1 - left / n.for_s, left > 0 ? `${Math.ceil(left)} s left` : "Until the last replies end");
    }
    if (parts.slots) {
      const live = { read: now?.slots.some(s => s.state === "prefill") ? now.read : 0, write: now?.state === "generating" ? now.write : 0 };
      for (const k of ["read", "write"]) {                    // a short prompt is read between two looks: the test tells its speed afterwards
        if (n[k] && n[k] !== told[k]) last[k] = told[k] = n[k];
        if (live[k]) last[k] = live[k];
      }
      samples = [...samples, { read: last.read || 0, write: last.write || 0 }].slice(-SPAN);
      parts.read.to(last.read, live.read); parts.write.to(last.write, live.write);
      drawSlots(now || { slots: [] });
    } else { samples = []; last = {}; told = {}; }
    const g = now?.gpus[0], pad = (v, n) => String(v).padStart(n, "\u00a0"), whole3 = v => pad(Math.round(v), 3), gib = (b, all) => `${pad((b / 1073741824).toFixed(1), (all / 1073741824).toFixed(1).length)} of ${(all / 1073741824).toFixed(1)} GiB`;
    const facts = !g ? [] : [`${pad(g.util ?? "-", 3)}%`, g.power ? `${whole3(g.power)} W` : "-", g.temp ? `${whole3(g.temp)} °C` : "-", g.mem_used ? gib(g.mem_used, g.mem_total) : "-",
      now.cpu !== null ? `${whole3(now.cpu)}%` : "-", now.ram_used ? gib(now.ram_used, now.ram_total) : "-"];
    parts.gpu.hidden = !g;
    facts.forEach((v, k) => set(parts.facts[k].v, v));
  }
  return { draw };
}
