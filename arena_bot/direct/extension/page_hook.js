// Arena Bot direct read: page-world hook (read-only).
// Copies the text frames of the Arena game socket (wss://prod-iqos-club-arena.gft-dev.ro) to the relay script.
// It adds a passive "message" listener and observes outgoing frames on their way out; every frame reaches the
// game's own code and the server unchanged. Nothing is ever sent on the game socket by this script.
// 1.1.0: runs in every frame of iqos.ro / gft-dev.ro pages; matches any arena socket host on the game's domains;
// logs "[arena-direct] ..." to this page's console (DevTools) so it can be checked by eye.
// 1.2.0: the status message also says where the result card's button is (read from the DOM; see below).
(() => {
  "use strict";
  const HOST = "prod-iqos-club-arena.gft-dev.ro";
  // Any arena socket host on the game's domains (a renamed or staging arena host), never the activity feed.
  const ARENA = /^wss?:\/\/[a-z0-9.-]*arena[a-z0-9.-]*\.(?:gft-dev\.ro|iqos\.ro|iqos-club\.gd\.ro)(?::\d+)?(?:\/|$)/i;
  const isGame = (u) => u.indexOf(HOST) !== -1 || ARENA.test(u);
  const Native = window.WebSocket;
  if (!Native || Native.__arenaDirect) return;
  const log = (...a) => { try { console.info("[arena-direct]", ...a); } catch (e) { /* ignore */ } };
  // "*": the message goes to this same window only (the relay checks ev.source === window); a frame whose origin is
  // opaque ("null", sandboxed / about:blank) would make location.origin throw.
  const post = (k, u, d) => {
    try { window.postMessage({ __arenaDirect: 1, k, u, t: Date.now(), d }, "*"); } catch (e) { /* ignore */ }
  };
  let hooked = 0;
  function Hooked(url, protocols) {
    const ws = protocols === undefined ? new Native(url) : new Native(url, protocols);
    try {
      const u = String(url);
      if (isGame(u)) {
        hooked += 1;
        log("hooked " + u);
        let first = true;
        ws.addEventListener("message", (ev) => {
          if (typeof ev.data !== "string") return;
          if (first) { first = false; log("first game frame received on " + u); }
          post("in", u, ev.data);
        });
        const send = ws.send;
        ws.send = function (data) {
          if (typeof data === "string") post("out", u, data);
          return send.apply(this, arguments);
        };
        post("meta", u, JSON.stringify({ opened: Date.now() }));
      }
    } catch (e) { /* never break the page */ }
    return ws;
  }
  Hooked.prototype = Native.prototype;
  Object.setPrototypeOf(Hooked, Native);
  for (const k of ["CONNECTING", "OPEN", "CLOSING", "CLOSED"]) {
    Object.defineProperty(Hooked, k, { value: Native[k] });
  }
  Object.defineProperty(Hooked, "__arenaDirect", { value: true });
  window.WebSocket = Hooked;
  log("hook installed in " + location.href + (window.top === window ? "" : " (frame)"));

  // Health: page visibility and animation-frame rate. The game reads keys once per animation frame, so a hidden or
  // occluded window (frames throttled) would drop keys; the bot shows this instead of guessing. Sent from the top
  // IQOS CLUB page, or from any frame once it opened a game socket (other iqos.ro tabs stay quiet).
  let frames = 0;
  const count = () => { frames++; requestAnimationFrame(count); };
  requestAnimationFrame(count);
  const club = window.top === window && /\/club(\/|$)/.test(location.pathname);

  // 1.2.0: where the result card's button is, so the bot can click it with the Mac's own click instead of reading
  // the screen. Read-only: the DOM is only read (text, rectangle, visibility); nothing is clicked or sent here.
  // btn: {t, x, y, w, h (CSS px in the viewport), iw, ih (viewport), dpr, at} or 0 (none shown); card: "noattempts"
  // when the no-attempts-left text is on the page, else 0. Top IQOS CLUB page only (the game runs there).
  const LABELS = ["\u00CEncepe din nou", "\u00CEncepe acum"];
  const NOATT = "Ai r\u0103mas f\u0103r\u0103 \u00EEncerc\u0103ri";
  const findBtn = () => {
    try {
      const els = document.querySelectorAll("button, a, [role=button]");
      for (const el of els) {
        const t = (el.textContent || "").replace(/\s+/g, " ").trim();
        if (LABELS.indexOf(t) === -1) continue;
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4) continue;
        if (r.bottom <= 0 || r.right <= 0 || r.top >= window.innerHeight || r.left >= window.innerWidth) continue;
        const st = window.getComputedStyle(el);
        if (st.visibility === "hidden" || st.display === "none" || Number(st.opacity) === 0) continue;
        const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
        const hit = document.elementFromPoint(cx, cy);
        if (hit && hit !== el && !el.contains(hit)) continue;           // covered (a modal on top)
        return { t, x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height),
                 iw: window.innerWidth, ih: window.innerHeight, dpr: window.devicePixelRatio, at: Date.now() };
      }
    } catch (e) { /* never break the page */ }
    return 0;
  };
  const noAttempts = () => {
    try { return document.body && (document.body.textContent || "").indexOf(NOATT) !== -1 ? "noattempts" : 0; }
    catch (e) { return 0; }
  };
  let lastBtn = "";
  const pageMeta = () => {
    const m = { __arenaDirect: 1, k: "meta", t: Date.now(), vis: document.visibilityState,
                focus: document.hasFocus(), fps: frames, url: location.href, hooked };
    if (club) {
      m.btn = findBtn();
      m.card = noAttempts();
      lastBtn = JSON.stringify([m.btn && [m.btn.x, m.btn.y, m.btn.w, m.btn.h], m.card]);
    }
    return m;
  };
  setInterval(() => {
    if (club || hooked) {
      try { window.postMessage(pageMeta(), "*"); } catch (e) { /* ignore */ }
    }
    frames = 0;
  }, 1000);
  // a card that appears or goes away is reported at once (not up to 1 s later)
  if (club && typeof MutationObserver === "function") {
    let due = false;
    const check = () => {
      due = false;
      try {
        const b = findBtn(), c = noAttempts();
        if (JSON.stringify([b && [b.x, b.y, b.w, b.h], c]) === lastBtn) return;
        window.postMessage(pageMeta(), "*");
      } catch (e) { /* ignore */ }
    };
    const start = () => {
      try {
        new MutationObserver(() => { if (!due) { due = true; setTimeout(check, 150); } })
          .observe(document.documentElement, { childList: true, subtree: true });
      } catch (e) { /* ignore */ }
    };
    if (document.documentElement) start(); else document.addEventListener("DOMContentLoaded", start);
  }
})();
