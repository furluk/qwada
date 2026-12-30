"use strict";
// What the Speed test and the Settings page share: the elements by name and the requests to the server.
const $ = s => document.querySelector(s);
const text = (e, v) => { if (e.textContent !== v) e.textContent = v; };
const num = v => typeof v === "number" && Number.isFinite(v);
let apiKey = sessionStorage.getItem("qwada.key") || "";
function keep(key) { apiKey = key; sessionStorage.setItem("qwada.key", key); }

async function ask(path, body) {
  const headers = { ...(body ? { "Content-Type": "application/json" } : {}), ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) };
  const r = await fetch(path, { cache: "no-store", headers, ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) });
  const data = await r.json().catch(() => ({}));
  if (r.status === 401) $("#auth").hidden = false;
  if (!r.ok) throw new Error(data.error?.message || `HTTP ${r.status}`);
  return data;
}
