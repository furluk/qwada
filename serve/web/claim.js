"use strict";
// The GPU's reservation in the sidebar: exclusive CUDA, who sees the card.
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
