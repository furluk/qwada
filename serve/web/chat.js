"use strict";
// A plain text chat to try the running model. Nothing is kept: closing the dialog discards it.
const chatDlg = $("#chat"), chatLog = $("#chat-log"), chatText = $("#chat-text");
let chatTurns = [], chatRun = null;                          // the messages so far, and what aborts the answer being written

function chatBubble(role) {
  const box = F.el("div", { className: "ch-m", data: { role } });
  chatLog.append(box);
  return box;
}
function chatButtons() {
  $("#chat-send").hidden = !!chatRun; $("#chat-stop").hidden = !chatRun;
  $("#chat-clear").disabled = !chatTurns.length && !chatRun;
}
async function chatAnswer(box, signal) {                     // the answer's text, written into `box` as it arrives
  const wait = F.el("p", { className: "ch-w", textContent: "Waiting for the model." }), think = F.el("div"), out = F.el("div", { className: "ch-t" });
  const more = F.el("details", {}, F.el("summary", { textContent: "Thinking" }), think);
  let answer = "", thought = "", rest = "", why = "";
  box.append(wait);
  const draw = () => {
    const low = chatLog.scrollHeight - chatLog.scrollTop - chatLog.clientHeight < 40;
    if (thought && !more.isConnected) box.append(more);
    if (answer && !out.isConnected) box.append(out);
    text(think, thought); text(out, answer);
    if (thought || answer) wait.remove();
    if (low) chatLog.scrollTop = chatLog.scrollHeight;
  };
  try {
    const r = await fetch("v1/chat/completions", { method: "POST", signal, body: JSON.stringify({ messages: chatTurns, stream: true }),
      headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) } });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let part; !(part = await reader.read()).done;) {
      const lines = (rest + part.value).split("\n");
      rest = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ") || line.startsWith("data: [DONE]")) continue;
        const data = JSON.parse(line.slice(6)), choice = data.choices?.[0];
        if (data.error) throw new Error(data.error.message);
        thought += choice?.delta?.reasoning_content || ""; answer += choice?.delta?.content || "";
        if (choice?.finish_reason === "length") why = "Cut off at the token limit.";
      }
      draw();
    }
    if (!answer && !why) why = "The model gave no answer.";
  } catch (e) { why = signal.aborted ? "Stopped." : e.message; }
  wait.remove();
  if (why) box.append(F.el("p", { className: "ch-w", textContent: why }));
  return answer;
}
async function chatSend() {
  const said = chatText.value.trim();
  if (!said || chatRun) return;
  const run = chatRun = new AbortController(), turns = chatTurns;
  turns.push({ role: "user", content: said });
  chatBubble("user").textContent = said;
  chatText.value = ""; chatButtons();
  const box = chatBubble("assistant");
  chatLog.scrollTop = chatLog.scrollHeight;
  const answer = await chatAnswer(box, run.signal);
  if (chatRun !== run) return;                               // cleared meanwhile
  if (answer) turns.push({ role: "assistant", content: answer }); else turns.pop();
  chatRun = null; chatButtons(); chatText.focus();
}
function chatClear() {
  const run = chatRun;
  chatRun = null; chatTurns = [];
  run?.abort(); chatLog.replaceChildren(); chatButtons();
}
$("#chat-form").onsubmit = e => { e.preventDefault(); chatSend(); };
chatText.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); chatSend(); } };
$("#chat-stop").onclick = () => chatRun?.abort();
$("#chat-clear").onclick = () => { chatClear(); chatText.focus(); };
$("#open-chat").onclick = () => { chatButtons(); chatDlg.showModal(); chatText.focus(); };
$("#chat-close").onclick = () => chatDlg.close();
chatDlg.onclose = chatClear;
