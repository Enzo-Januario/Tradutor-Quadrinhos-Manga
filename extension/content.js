// Roda dentro da página do mangá: encontra as imagens das páginas,
// pede a tradução e troca a imagem. Alt+clique alterna original/traduzido.
(() => {
  if (window.__mangaTradutor) return;
  window.__mangaTradutor = true;

  const MIN_W = 300;
  const MIN_H = 300;
  const MAX_PARALLEL = 1; // o servidor faz uma página por vez; mais que 1 só gera espera

  const store = new WeakMap(); // img -> { original, translated, srcset, sources, showing }
  const near = new Set(); // imagens perto da área visível (modo automático)
  const queue = [];
  let running = 0;
  let auto = false;

  const setState = (img, state) => {
    img.classList.remove("mt-queued", "mt-working", "mt-error");
    if (state && state !== "done") img.classList.add(`mt-${state}`);
    if (state) img.dataset.mtState = state;
    else delete img.dataset.mtState;
  };

  const isPage = (img) =>
    img.complete && img.naturalWidth >= MIN_W && img.naturalHeight >= MIN_H;

  function tryEnqueue(img) {
    if (img.dataset.mtState) return;
    if (!img.complete || img.naturalWidth === 0) {
      img.addEventListener("load", () => tryEnqueue(img), { once: true });
      return;
    }
    if (!isPage(img)) return;
    setState(img, "queued");
    queue.push(img);
    pump();
  }

  function pump() {
    while (running < MAX_PARALLEL && queue.length) {
      const img = queue.shift();
      running++;
      translate(img).finally(() => {
        running--;
        pump();
      });
    }
  }

  // Quando a extensão é recarregada, o script antigo continua vivo nas abas abertas mas perde
  // a conexão ("Extension context invalidated"). Nesse caso ele se desliga em silêncio.
  let dead = false;
  function shutdown() {
    dead = true;
    auto = false;
    queue.length = 0;
    try { io.disconnect(); } catch {}
    try { mo.disconnect(); } catch {}
  }
  const send = async (msg) => {
    if (dead) return { ok: false, error: "extensão recarregada: aperte F5 nesta página" };
    try {
      return await chrome.runtime.sendMessage(msg);
    } catch (e) {
      if (/context invalidated/i.test(String(e))) shutdown();
      return { ok: false, error: String(e) };
    }
  };

  async function toDataUrl(src) {
    const blob = await (await fetch(src)).blob();
    return new Promise((res) => {
      const r = new FileReader();
      r.onload = () => res(r.result);
      r.readAsDataURL(blob);
    });
  }

  function canvasDataUrl(img) {
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    c.getContext("2d").drawImage(img, 0, 0);
    return c.toDataURL("image/png"); // falha se a imagem for cross-origin sem CORS
  }

  async function translate(img) {
    const src = img.currentSrc || img.src;
    if (!src) return setState(img, null);
    setState(img, "working");

    let res;
    if (src.startsWith("blob:") || src.startsWith("data:")) {
      res = await send({ type: "translate", page: location.href, title: document.title, dataUrl: await toDataUrl(src) });
    } else {
      res = await send({ type: "translate", page: location.href, title: document.title, src });
      if (!res?.ok && !/backend/.test(res?.error || "")) {
        // site bloqueou o download direto (ex.: exige Referer) -> tenta pelo canvas
        try {
          res = await send({ type: "translate", page: location.href, title: document.title, dataUrl: canvasDataUrl(img) });
        } catch {}
      }
    }

    if (!res?.ok) {
      setState(img, "error");
      img.title = `Manga Tradutor: ${res?.error || "erro desconhecido"}`;
      return;
    }

    // se o site trocou a imagem enquanto traduzíamos, descarta
    if ((img.currentSrc || img.src) !== src) return setState(img, null);

    const blob = await (await fetch(res.dataUrl)).blob();
    const translated = URL.createObjectURL(blob);
    const picture = img.parentElement?.tagName === "PICTURE" ? img.parentElement : null;
    const sources = picture
      ? [...picture.querySelectorAll("source")].map((s) => [s, s.srcset])
      : [];
    store.set(img, { original: src, translated, srcset: img.srcset, sources, showing: "pt" });
    show(img, "pt");
    setState(img, "done");
  }

  function show(img, which) {
    const s = store.get(img);
    if (!s) return;
    s.showing = which;
    if (which === "pt") {
      s.sources.forEach(([el]) => el.removeAttribute("srcset"));
      img.removeAttribute("srcset");
      img.src = s.translated;
    } else {
      s.sources.forEach(([el, v]) => v && (el.srcset = v));
      if (s.srcset) img.srcset = s.srcset;
      img.src = s.original;
    }
  }

  function toggle(img) {
    const s = store.get(img);
    if (s) show(img, s.showing === "pt" ? "en" : "pt");
  }

  // Alt+clique numa página traduzida alterna original/traduzido
  document.addEventListener(
    "click",
    (e) => {
      if (!e.altKey || e.target.tagName !== "IMG" || !store.has(e.target)) return;
      e.preventDefault();
      e.stopPropagation();
      toggle(e.target);
    },
    true
  );

  // Se o site trocar o src (lazy loading, próxima página), reseta o estado
  const mo = new MutationObserver((muts) => {
    for (const m of muts) {
      if (m.type === "attributes" && m.target.tagName === "IMG") {
        const img = m.target;
        const s = store.get(img);
        if (s && (img.src === s.translated || img.src === s.original)) continue;
        if (!img.dataset.mtState || img.dataset.mtState === "queued") continue;
        if (s) URL.revokeObjectURL(s.translated);
        store.delete(img);
        setState(img, null);
        if (auto && near.has(img)) tryEnqueue(img);
      } else if (m.type === "childList" && auto) {
        m.addedNodes.forEach((n) => {
          if (n.nodeType !== 1) return;
          (n.tagName === "IMG" ? [n] : n.querySelectorAll?.("img") || []).forEach((i) =>
            io.observe(i)
          );
        });
      }
    }
  });
  mo.observe(document.documentElement, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["src", "srcset"],
  });

  // Modo automático: traduz só o que está perto da tela, em vez do capítulo inteiro de uma vez
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          near.add(e.target);
          if (auto) tryEnqueue(e.target);
        } else near.delete(e.target);
      }
    },
    { rootMargin: "1500px 0px" }
  );

  function setAuto(on) {
    auto = on;
    if (on) document.querySelectorAll("img").forEach((i) => io.observe(i));
    else io.disconnect(), near.clear();
  }

  // Modo automático só nos sites escolhidos no popup (lista "autoSites")
  const host = location.hostname;
  chrome.storage.sync
    .get({ autoSites: [] })
    .then((s) => setAuto(s.autoSites.includes(host)))
    .catch(() => {});
  chrome.storage.onChanged.addListener((ch) => {
    if (dead) return;
    if (ch.autoSites) setAuto((ch.autoSites.newValue || []).includes(host));
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg.type === "translatePage") {
      const imgs = [...document.querySelectorAll("img")].filter(isPage);
      imgs.forEach(tryEnqueue);
      sendResponse({ count: imgs.length });
    } else if (msg.type === "translateImage") {
      const img = [...document.querySelectorAll("img")].find(
        (i) => i.currentSrc === msg.srcUrl || i.src === msg.srcUrl
      );
      if (img) {
        if (img.dataset.mtState === "error") setState(img, null);
        tryEnqueue(img);
      }
    } else if (msg.type === "toggleAll") {
      document.querySelectorAll("img").forEach(toggle);
    }
  });
})();
