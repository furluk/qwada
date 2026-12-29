"use strict";
// Stopping and restarting the server: the question before it, what it waits for, and what the page does afterwards.
const stopDlg = $("#stop");
let stopping = null, stopError = "", asked = 0;    // the stop under way, as the server last told it, and when this page asked for it
let sent = false, again = false, back = "";                      // a request is on its way; the question is about a restart; the address of the restarted server, if it is another

function drawStop() {
  const before = stopping;
  if (M && Date.now() - asked > 2000) stopping = M.stopping;    // none: another server runs now
  else stopping = M?.stopping || stopping;
  if (before?.restart && !stopping && M && !back) return location.reload();
  const gone = stopping && !M, running = (stopping || M || {}).running || 0, st = M?.settings;
  const restart = stopping ? !!stopping.restart : again, verb = restart ? "restart" : "stop";
  const s = running === 1 ? "1 request is running." : `${running} requests are running.`;
  $("#open-stop").hidden = $("#open-restart").hidden = !M || !!stopping;
  text($("#stop-title"), gone ? restart ? "The server starts again" : "Server stopped" : stopping ? restart ? "Restarting the server" : "Stopping the server" : `${restart ? "Restart" : "Stop"} the server?`);
  text($("#stop-text"), stopError || (sent && restart ? "Checking the settings." : gone ? restart ? "This page comes back with it. If it does not, the terminal says why." : "Start it again from the terminal."
    : !stopping ? [running ? s : "", restart ? `${st?.file ? `It starts with ${st.file} as saved. ` : ""}Until it is back, new requests are told to try again.` : "New requests are refused from then on.",
      "Conversations are saved if the disk cache is on.",
      st?.saved === false ? restart ? "The running settings are not saved in a file and are lost with a restart: Settings can save them first." : "The running settings are not saved in a file: Settings can do that." : ""].filter(Boolean).join(" ")
    : stopping.now || !running ? "The engine is shutting down and gives its memory back."
    : `${s} The server ${verb}s when ${running === 1 ? "it ends" : "they end"}.`));
  $("#stop-wait").hidden = !!stopping || !running;
  text($("#stop-wait"), `${restart ? "Restart" : "Stop"} when ${running === 1 ? "it ends" : "they end"}`);
  $("#stop-now").hidden = !!stopping && (gone || stopping.now || !running);
  text($("#stop-now"), `${restart ? "Restart" : "Stop"}${running ? " now" : ""}`);
  $("#stop-wait").disabled = $("#stop-now").disabled = sent;
  text($("#stop-close"), stopping ? "Close" : "Cancel");
  if (stopping) setState(gone && !restart ? "offline" : "loading", restart ? "Restarting" : gone ? "Stopped" : "Stopping");
}
async function stopServer(now) {
  const restart = stopping ? !!stopping.restart : again;
  sent = true; stopError = ""; drawStop();
  try {
    const r = await ask(restart ? "v1/restart" : "v1/stop", { now });
    stopping = { now: r.now, running: r.running, restart: r.restart }; asked = Date.now();
    if (r.port && location.port && r.port !== Number(location.port) && !back) moveTo(r.port);
  } catch (e) { stopError = e.message; }
  sent = false; drawStop();
}
// the restarted server has another port: go there once it answers
async function moveTo(port) {
  const url = new URL(location.href);
  url.port = port; back = url.href;
  for (;;) {
    await new Promise(r => setTimeout(r, 1000));
    if (M) continue;
    try { await fetch(back, { mode: "no-cors", cache: "no-store" }); location.replace(back); return; } catch (e) { /* not yet */ }
  }
}
function askStop(restart) { again = restart; stopError = ""; drawStop(); if (!stopDlg.open) stopDlg.showModal(); }
$("#open-stop").onclick = () => askStop(false);
$("#open-restart").onclick = () => askStop(true);
$("#stop-wait").onclick = () => stopServer(false);
$("#stop-now").onclick = () => stopServer(true);
$("#stop-close").onclick = () => stopDlg.close();
