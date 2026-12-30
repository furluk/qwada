"use strict";
// The speed test under way: how far it is, the model's load, the warm-up, and what each slot reads or writes.
function liveView(el, C, box) {
  const SPAN = 60;                                            // seconds of speed that the curves show
  let shape = "", part = "", parts = {}, samples = [], worked = new Set();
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
    const value = el("b"), curve = el("div", { className: "lv-curve" });
    return { box: el("div", { className: "lv-speed" }, el("span", { textContent: name }), el("p", {}, value, el("small", { textContent: "tok/s" })), curve),
      to(now) {
        set(value, now ? whole(now) : "-"); value.classList.toggle("idle", !now);
        curve.replaceChildren(C.spark(samples.map(s => s[key]), SPAN, color));
      } };
  }
  function slot(i) {
    const name = el("span", { textContent: `Slot ${i + 1}` }), what = el("span"), rate = el("b"), fill = el("i"), track = el("div", { className: "lv-track" }, fill);
    let before = 0;
    return { box: el("div", { className: "lv-slot" }, name, track, what, rate),
      to(share, said, tokS, state) {
        track.classList.toggle("jump", track.dataset.s !== state || share < before);      // it glides forward only, within one piece of work
        before = share;
        track.dataset.s = state; track.classList.toggle("wait", share === null);
        fill.style.width = share === null ? "" : `${Math.max(0, Math.min(1, share)) * 100}%`;
        set(what, said); set(rate, tokS ? `${whole(tokS)} tok/s` : "");
      } };
  }
  function build(wanted, n) {
    if (shape === wanted) return;
    shape = wanted; parts = { all: bar("Whole test") };
    if (n.step === "loading") parts.step = bar("Loading the model");
    if (n.step === "warming up") parts.step = bar("Warming up");
    const busy = n.step === "warming up" || n.step === "measuring";
    if (busy) { parts.read = speed("Reading, all slots", "read", "#338ced"); parts.write = speed("Writing, all slots", "write", "var(--accent)"); parts.slots = Array.from({ length: n.slots }, (_, i) => slot(i)); }
    parts.gpu = el("p", { className: "lv-gpu" });
    box.replaceChildren(parts.all.box, ...(parts.step ? [parts.step.box] : []),
      ...(busy ? [el("div", { className: "lv-speeds" }, parts.read.box, parts.write.box), el("div", { className: "lv-slots" }, ...parts.slots.map(s => s.box))] : []), parts.gpu);
  }
  function drawSlots(n, now) {
    const reading = now.slots.filter(s => s.state === "prefill"), known = reading.some(s => s.prefill_done !== null);
    parts.slots.forEach((row, i) => {
      const s = now.slots.find(x => x.id === i);
      if (!s || s.state === "idle") return row.to(worked.has(i) ? 1 : 0, worked.has(i) ? "Done" : "", 0, "done");
      worked.add(i);
      if (s.state === "decoding") return row.to(s.max_tokens ? s.generated / s.max_tokens : null, `Writes, ${whole(s.generated)}${s.max_tokens ? ` of ${whole(s.max_tokens)}` : ""} tokens`, s.tok_s, "write");
      if (s.prefill_done === null) return row.to(known ? 0 : null, known ? "Waits for its turn" : `Reads ${whole(s.prompt_tokens)} tokens`, 0, "read");
      row.to(s.prefill_done / s.prompt_tokens, `Reads, ${whole(s.prefill_done)} of ${whole(s.prompt_tokens)} tokens`, now.read, "read");
    });
  }
  // `n`: the test's step, null when nothing is measured; `done`: finished measurements; `now`: the engine's telemetry
  function draw(n, done, now) {
    box.hidden = !n || !n.alias;
    if (box.hidden) { shape = ""; return; }
    build(`${n.step} ${n.slots} ${n.alias}`, n);
    parts.all.to(n.total ? done / n.total : 0, n.total ? `${done} of ${n.total} measurements` : "");
    if (n.step === "loading") { const at = now?.load?.percent; parts.step.to(at ? at / 100 : null, at ? `${at}%` : ""); }
    if (n.step === "warming up") {
      const left = n.for_s - (Date.now() / 1000 - n.since);
      parts.step.to(1 - left / n.for_s, left > 0 ? `${Math.ceil(left)} s left` : "Until the last replies end");
    }
    if (parts.slots) {
      const key = `${n.step} ${n.part} ${n.n} ${n.text} ${n.rep} ${n.slots} ${n.alias}`;
      if (key !== part) { part = key; worked = new Set(); }
      const read = now?.slots.some(s => s.state === "prefill") ? now.read || 0 : 0, write = now?.state === "generating" ? now.write || 0 : 0;
      samples = [...samples, { read, write }].slice(-SPAN);
      parts.read.to(read); parts.write.to(write);
      drawSlots(n, now || { slots: [] });
    } else samples = [];
    const g = now?.gpus[0], gib = b => (b / 1073741824).toFixed(1);
    set(parts.gpu, g ? [`GPU ${g.util ?? "-"}%`, g.power && `${Math.round(g.power)} W`, g.temp && `${Math.round(g.temp)} °C`, g.mem_used && `VRAM ${gib(g.mem_used)} of ${gib(g.mem_total)} GiB`,
      now.cpu !== null && `CPU ${Math.round(now.cpu)}%`, now.ram_used && `RAM ${gib(now.ram_used)} of ${gib(now.ram_total)} GiB`].filter(Boolean).join(" · ") : "");
  }
  return { draw };
}
