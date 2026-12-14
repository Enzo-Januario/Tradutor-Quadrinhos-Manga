// Service worker: baixa a imagem (sem CORS, graças ao host_permissions),
// manda pro backend local e devolve a página traduzida como data URL.

const DEFAULTS = { server: "http://localhost:8000", auto: false };

function bufToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

async function translateImage(msg) {
  // O Chrome desliga o service worker depois de ~30 s sem "atividade", e uma página no
  // Ollama/CPU pode levar mais que isso. Chamar uma API da extensão de tempos em tempos
  // mantém ele vivo até a resposta chegar.
  const keepAlive = setInterval(() => chrome.runtime.getPlatformInfo(), 20000);
  try {
    return await doTranslate(msg);
  } finally {
    clearInterval(keepAlive);
  }
}

async function doTranslate({ src, dataUrl, page, title }) {
  const { server } = await chrome.storage.sync.get(DEFAULTS);

  const imgResp = await fetch(dataUrl || src, { credentials: "include" });
  if (!imgResp.ok) throw new Error(`não consegui baixar a imagem (${imgResp.status})`);
  const blob = await imgResp.blob();

  const form = new FormData();
  form.append("file", blob, "pagina");
  form.append("page", page || ""); // URL do capítulo: o servidor usa pra lembrar o contexto
  form.append("title", title || ""); // título da aba: ajuda a achar a seção certa do glossário
  let resp;
  try {
    resp = await fetch(`${server.replace(/\/$/, "")}/translate`, { method: "POST", body: form });
  } catch {
    throw new Error(`backend fora do ar em ${server}`);
  }
  if (!resp.ok) throw new Error(`backend: ${resp.status} ${await resp.text()}`);
  return `data:image/png;base64,${bufToBase64(await resp.arrayBuffer())}`;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type !== "translate") return;
  translateImage(msg)
    .then((dataUrl) => sendResponse({ ok: true, dataUrl }))
    .catch((e) => sendResponse({ ok: false, error: String(e.message || e) }));
  return true; // resposta assíncrona
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "mt-translate",
    title: "Traduzir esta imagem para PT-BR",
    contexts: ["image"],
  });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId !== "mt-translate" || !tab?.id) return;
  chrome.tabs
    .sendMessage(tab.id, { type: "translateImage", srcUrl: info.srcUrl }, { frameId: info.frameId })
    .catch(() => {});
});
