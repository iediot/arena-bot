// Arena Bot direct read: page-world hook (read-only).
// Copies the text frames of the Arena game socket (wss://prod-iqos-club-arena.gft-dev.ro) to the relay script.
// It adds a passive "message" listener and observes outgoing frames on their way out; every frame reaches the
// game's own code and the server unchanged. Nothing is ever sent on the game socket by this script.
// 1.1.0: runs in every frame of iqos.ro / gft-dev.ro pages; matches any arena socket host on the game's domains;
// logs "[arena-direct] ..." to this page's console (DevTools) so it can be checked by eye.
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
  setInterval(() => {
    if (club || hooked) {
      try {
        window.postMessage({ __arenaDirect: 1, k: "meta", t: Date.now(), vis: document.visibilityState,
                             focus: document.hasFocus(), fps: frames, url: location.href, hooked }, "*");
      } catch (e) { /* ignore */ }
    }
    frames = 0;
  }, 1000);
})();
