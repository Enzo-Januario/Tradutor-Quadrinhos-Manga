const DEFAULTS = { server: "http://localhost:8000", autoSites: [] };
const $ = (id) => document.getElementById(id);
const status = (text, cls = "") => Object.assign($("status"), { textContent: text, className: cls });

async function checkServer(server) {
  try {
    const r = await fetch(`${server.replace(/\/$/, "")}/health`);
    const j = await r.json();
    status(`Servidor online · tradutor: ${j.translator}`, "ok");
  } catch {
    status("Servidor offline: rode o backend (uvicorn main:app)", "bad");
  }
}

async function sendToTab(msg) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  try {
    return await chrome.tabs.sendMessage(tab.id, msg);
  } catch {
    // aba aberta antes de instalar a extensão: injeta o script agora
    await chrome.scripting.executeScript({ target: { tabId: tab.id, allFrames: true }, files: ["content.js"] });
    await chrome.scripting.insertCSS({ target: { tabId: tab.id, allFrames: true }, files: ["content.css"] });
    return chrome.tabs.sendMessage(tab.id, msg);
  }
}

(async () => {
  const s = await chrome.storage.sync.get(DEFAULTS);
  $("server").value = s.server;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  let host = "";
  try {
    const u = new URL(tab.url);
    if (u.protocol.startsWith("http")) host = u.hostname;
  } catch {}
  $("site").textContent = host ? `só em ${host}` : "não disponível nesta aba";
  $("auto").disabled = !host;
  $("auto").checked = !!host && s.autoSites.includes(host);
  checkServer(s.server);

  $("server").addEventListener("change", (e) => {
    chrome.storage.sync.set({ server: e.target.value.trim() });
    checkServer(e.target.value.trim());
  });
  $("auto").addEventListener("change", async (e) => {
    const { autoSites } = await chrome.storage.sync.get({ autoSites: [] });
    const set = new Set(autoSites);
    e.target.checked ? set.add(host) : set.delete(host);
    chrome.storage.sync.set({ autoSites: [...set] });
  });

  $("go").addEventListener("click", async () => {
    try {
      const r = await sendToTab({ type: "translatePage" });
      status(r?.count ? `Traduzindo ${r.count} página(s)…` : "Nenhuma página de mangá carregada aqui.");
    } catch (e) {
      status(`Não dá pra traduzir nesta aba (${e.message})`, "bad");
    }
  });
  $("toggle").addEventListener("click", () => sendToTab({ type: "toggleAll" }).catch(() => {}));
})();
