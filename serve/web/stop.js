"use strict";
// Stopping the server: the question before it, what it waits for, and what the page says afterwards.
const stopDlg = $("#stop");
let stopping = null, stopError = "", asked = 0;    // the stop under way, as the server last told it, and when this page asked for it

function drawStop() {
  if (M && Date.now() - asked > 2000) stopping = M.stopping;    // none: another server runs now
  else stopping = M?.stopping || stopping;
  const gone = stopping && !M, running = (stopping || M || {}).running || 0;
  const s = running === 1 ? "1 request is running." : `${running} requests are running.`;
  $("#open-stop").hidden = !M || !!stopping;
  text($("#stop-title"), gone ? "Server stopped" : stopping ? "Stopping the server" : "Stop the server?");
  text($("#stop-text"), stopError || (gone ? "Start it again from the terminal."
    : !stopping ? `${running ? `${s} ` : ""}New requests are refused from then on. Conversations are saved if the disk cache is on.${M?.settings?.saved === false ? " The running settings are not saved in a file: Settings can do that." : ""}`
    : stopping.now || !running ? "The engine is shutting down and gives its memory back."
    : `${s} The server stops when ${running === 1 ? "it ends" : "they end"}.`));
  $("#stop-wait").hidden = !!stopping || !running;
  $("#stop-now").hidden = !!stopping && (gone || stopping.now || !running);
  text($("#stop-now"), running ? "Stop now" : "Stop");
  text($("#stop-close"), stopping ? "Close" : "Cancel");
  if (stopping) setState(gone ? "offline" : "loading", gone ? "Stopped" : "Stopping");
}
async function stopServer(now) {
  try { const r = await ask("v1/stop", { now }); stopping = { now: r.now, running: r.running }; asked = Date.now(); stopError = ""; } catch (e) { stopError = e.message; }
  drawStop();
}
$("#open-stop").onclick = () => { stopError = ""; drawStop(); stopDlg.showModal(); };
$("#stop-wait").onclick = () => stopServer(false);
$("#stop-now").onclick = () => stopServer(true);
$("#stop-close").onclick = () => stopDlg.close();
