// Arena Bot direct read: service worker. Forwards the relay's frames to Arena Bot on ws://127.0.0.1:47811.
// One-way: anything Arena Bot might send back is ignored.
// 1.1.0: keep-alive. Chrome stops an idle MV3 worker after ~30 s and its socket to Arena Bot with it; nothing
// reopened it until a game page connected. Now an alarm (every 30 s) wakes the worker and reopens the socket, and a
// small "hello" every 20 s on the open socket keeps the worker running (Chrome 116+ counts WebSocket traffic).
const BRIDGE = "ws://127.0.0.1:47811/arena-direct";
const VERSION = chrome.runtime.getManifest().version;
let ws = null;
let pages = 0;
// The current level's non-tick messages (levelPrepared first) and its last tick: replayed to a bot that connects
// mid-level, so it knows the bars, food and powerup without waiting for the next level.
let level = [];
let lastTick = null;

function remember(msg) {
  if (msg.k !== "in" || typeof msg.d !== "string") return;
  let ev = null;
  try { ev = JSON.parse(msg.d).event; } catch (e) { return; }
  if (ev === "gameTick" || ev === "maze:tick") { lastTick = msg; return; }
  if (ev === "pong") return;
  if (ev === "levelPrepared" || ev === "maze:levelPrepared") { level = []; lastTick = null; }
  level.push(msg);
  if (level.length > 200) level = level.slice(-200);
}

function hello() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    try { ws.send(JSON.stringify({ k: "hello", v: VERSION, pages, t: Date.now() })); } catch (e) { /* reopens */ }
  }
}

function open() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  try {
    ws = new WebSocket(BRIDGE);
  } catch (e) { ws = null; return; }
  ws.onopen = () => {
    hello();
    for (const m of level) ws.send(JSON.stringify(Object.assign({}, m, { replay: 1 })));
    if (lastTick) ws.send(JSON.stringify(Object.assign({}, lastTick, { replay: 1 })));
  };
  ws.onmessage = () => {};
  ws.onclose = () => { ws = null; };
  ws.onerror = () => {};
}

function forward(msg) {
  remember(msg);
  const text = JSON.stringify(msg);
  if (ws && ws.readyState === WebSocket.OPEN) { ws.send(text); return; }
  open();
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "arena-direct") return;
  pages += 1;
  open();
  port.onMessage.addListener(forward);
  port.onDisconnect.addListener(() => { pages = Math.max(0, pages - 1); });
});
chrome.alarms.create("arena-direct-keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener((a) => { if (a.name === "arena-direct-keepalive") open(); });
chrome.runtime.onStartup.addListener(open);
chrome.runtime.onInstalled.addListener(open);
setInterval(open, 2000);
setInterval(hello, 20000);
open();
