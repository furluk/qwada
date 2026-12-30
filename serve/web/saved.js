"use strict";
// The conversations saved on disk: how much they take, and deleting them.
const savedDlg = $("#saved-ask");
let savedGib = 0, savedSaid = "", savedAsked = false;

function savedHelp() {
  const p = t => F.el("p", { textContent: t });
  return F.el("div", {},
    p("The server saves long chats on the SSD, so that they continue without being read again, also after a restart. This is the disk cache in the settings."),
    p("Each model keeps to the limit set there: the longest unused chats go first, and 4 GiB of the drive always stay free. The size here covers all models, also those you no longer use."));
}
function drawSaved() {
  $("#saved").hidden = !(savedGib >= .05 || savedSaid);
  text($("#saved-note"), F.gib(savedGib));
  text($("#saved-text"), savedSaid);
  $("#saved-open").disabled = savedGib < .05;
  text($("#saved-what"), `This frees ${F.gib(savedGib)}. Chats in your programs are not affected: the server reads them again when you continue them, which takes longer once.`);
}
async function readSaved() {
  try { savedGib = (await ask("v1/saved-chats")).gib; } catch (e) { return; }
  if (!$("#saved-info").firstChild) $("#saved-info").replaceChildren(...F.info("saved chats", ""));
  $("#saved-info .tip-box").replaceChildren(savedHelp());
  drawSaved();
}
$("#saved-open").onclick = () => { savedSaid = ""; drawSaved(); savedDlg.showModal(); };
$("#saved-close").onclick = () => savedDlg.close();
$("#saved-go").onclick = async () => {
  savedDlg.close();
  try {
    const r = await ask("v1/saved-chats/clear", {});
    savedGib = r.gib; savedSaid = `${F.gib(r.freed)} deleted.`;
  } catch (e) { savedSaid = `${e.message[0].toUpperCase()}${e.message.slice(1)}.`; }
  drawSaved();
};
setInterval(() => { if (M && !savedDlg.open && !document.hidden && (!savedAsked || Date.now() % 60000 < 5000)) { savedAsked = true; readSaved(); } }, 5000);
