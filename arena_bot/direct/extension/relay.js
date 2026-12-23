// Arena Bot direct read: isolated-world relay. Page hook -> extension service worker. One-way.
// 1.1.0: if the extension was reloaded while this page stayed open, this old copy can no longer reach it: it says
// so once in the page's console ("[arena-direct] ... reload this page") instead of retrying silently.
// 1.2.0: passes the page's button report (btn, card) through.
(() => {
  "use strict";
  let port = null;
  let dead = false;
  let told = false;
  const warn = (m) => { try { console.warn("[arena-direct] " + m); } catch (e) { /* ignore */ } };
  const alive = () => { try { return !!(chrome.runtime && chrome.runtime.id); } catch (e) { return false; } };
  const connect = () => {
    if (!alive()) {
      dead = true;
      warn("the extension was reloaded or removed: reload this page to reconnect it to Arena Bot");
      return;
    }
    try {
      port = chrome.runtime.connect({ name: "arena-direct" });
      port.onDisconnect.addListener(() => { port = null; setTimeout(connect, 1000); });
    } catch (e) { port = null; setTimeout(connect, 2000); }
  };
  connect();
  window.addEventListener("message", (ev) => {
    if (dead || ev.source !== window || !ev.data || ev.data.__arenaDirect !== 1) return;
    const { k, u, t, d, vis, focus, fps, url, hooked, btn, card } = ev.data;
    if (!port) return;
    try {
      port.postMessage({ k, u, t, d, vis, focus, fps, url, hooked, btn, card });
      if (!told && (k === "in" || k === "out")) {
        told = true;
        console.info("[arena-direct] forwarding game frames to the extension (Arena Bot)");
      }
    } catch (e) { /* reconnects */ }
  });
})();
