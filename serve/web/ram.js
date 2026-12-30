"use strict";
// Freeing RAM on Windows with RAMMap: the sidebar's panel, its explanation and the question before it.
const ramDlg = $("#ram-ask");
let R = null, ramBusy = "", ramSaid = "", ramAsked = false;  // the server's answer, what is being done, how it ended

function ramHelp() {
  const p = (...x) => F.el("p", {}, ...x), pages = R.page_file, half = Math.round(R.total / 2 / 8) * 8 || 8, enough = pages >= half;
  return F.el("div", {},
    p("Moves the memory of the other open programs to Windows' page file, so that a large model finds room. It uses RAMMap, a tool from Microsoft. Use it before you load a model."),
    p("Programs answer slowly at first when you go back to them, and so does a model that is already loaded. Model files that Windows still remembered are read from the SSD again."),
    p(F.el("b", { textContent: "The page file" }), F.el("br"), pages ? `Now ${F.gib(pages)}, of which ${F.gib(R.page_file_used)} are in use.` : "Windows has none now, so nothing can be moved.",
      enough ? " That is enough for this PC. To change it:" : ` ${half} GiB, half of this PC's RAM, is a good size on a fast SSD with that much space to spare:`),
    F.el("ol", {}, ...["Press Win+R, enter SystemPropertiesPerformance and press Enter.", "Advanced, then Change under Virtual memory.", "Clear “Automatically manage paging file size for all drives”.",
      "Pick your fastest SSD, then Custom size.", `Enter ${half * 1024} MB as the initial and as the maximum size, so that the file never has to grow while a model loads.`, "Set, OK, then restart Windows."].map(t => F.el("li", { textContent: t }))));
}
function drawRam() {
  $("#ram").hidden = !R?.offered;
  if (!R?.offered) return;
  text($("#ram-note"), `${F.gib(R.free)} free`);
  text($("#ram-text"), ramBusy || ramSaid || (R.here ? "" : "Only from the PC that the server runs on: Windows asks for permission there."));
  $("#ram-open").disabled = !R.here || !!ramBusy;
  text($("#ram-title"), R.tool ? "Free up RAM?" : "Download RAMMap?");
  text($("#ram-what"), ramBusy || ramSaid || (R.tool ? "The memory of all open programs moves to the page file. They, and a loaded model, answer slowly at first. Windows asks for permission for “Windows Command Processor”, which runs Microsoft's RAMMap."
    : "This needs RAMMap, a free tool from Microsoft that is not on this PC. The server downloads it from Microsoft and checks its signature."));
  $("#ram-terms").hidden = !!ramBusy || !!ramSaid;
  text($("#ram-go"), R.tool ? "Free up" : "Download");
  $("#ram-go").hidden = !!ramBusy || !!ramSaid;
  text($("#ram-close"), ramBusy || ramSaid ? "Close" : "Cancel");
}
async function readRam() {
  try { R = await ask("v1/ram"); } catch (e) { return; }
  if (!R.offered) return;
  if (!$("#ram-info").firstChild) $("#ram-info").replaceChildren(...F.info("freeing RAM", ""));
  $("#ram-info .tip-box").replaceChildren(ramHelp());
  drawRam();
}
async function doRam() {
  const tool = R.tool;
  ramBusy = tool ? "Waiting for Windows' permission, then for RAMMap. This can take a minute." : "Downloading RAMMap."; drawRam();
  try {
    R = await ask(tool ? "v1/ram/free" : "v1/ram/download", {});
    if (tool) ramSaid = `${F.gib(Math.max(R.freed, 0))} more free: ${F.gib(R.free)} of ${F.gib(R.total)}.`;
  } catch (e) { ramSaid = `${e.message[0].toUpperCase()}${e.message.slice(1)}.`; }
  ramBusy = ""; drawRam();
  if (tool) document.dispatchEvent(new Event("ram-freed"));
}
function openRam() { ramSaid = ""; drawRam(); if (!ramDlg.open) ramDlg.showModal(); }
$("#ram-open").onclick = openRam;
$("#ram-go").onclick = doRam;
$("#ram-close").onclick = () => ramDlg.close();
setInterval(() => { if (M && !ramBusy && (!ramAsked || R?.offered && !document.hidden)) { ramAsked = true; readRam(); } }, 5000);
