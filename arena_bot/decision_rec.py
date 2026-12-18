"""Decision recorder: per-tick movement/decision telemetry for offline review (Maze and Snake/Flow).

Snake (Flow) ticks are handled by ``arena_bot/flow_rec.py`` (format ``flow-rec-1``); everything below the
"Output" heading describes the Maze format, the directory layout and runtime events are shared.

Hooked into ``arena_bot/controller.py`` by two lines at the very end of that module::

    from . import decision_rec as _decision_rec
    _decision_rec.install(Controller)

``install`` wraps ``Controller._process_observation`` (every decision tick, active and recovery probe
controllers alike), ``Controller.command_sent`` (the key that really went out, and when) and
``Controller.command_deferred`` (a decided key withheld by the cadence gate). Nothing else in the bot changes;
every recorder error is swallowed and counted (logging can never break the controller).

Enabled when ``ARENA_REC_DIR`` is set (instrumented runners/tests point it anywhere), or when the process main
module is the product UI (``arena_bot.simple_ui`` / ``arena_bot.app``); ``ARENA_REC=0`` disables it. Under
tests/offline harnesses without the env var nothing is installed (the class stays byte-for-byte unwrapped).

Output, one directory per game (a game = one maze-planner instance: the app Start or every restart click builds
a fresh controller + planner), ``<root>/<UTC yyyymmddThhmmssZ>/``:
  frames.jsonl  one compact line per decision tick that had a recognised board (format: FRAME_KEYS below)
  events.jsonl  game/level start, level clear, death?, pickup, effect start/end, edible start/end, eat?,
                reversal, key deferred, pause/resume (no recognised board), planner errors, recorder stats
  snaps/<event>_<t>/NNN.png  low-res board snapshots (ring buffer of the last RING_S s at SNAP_HZ, kept in
                memory; written only around events, plus AFTER_S s of aftermath), index.json = [[i, t], ...]
Root: ``$ARENA_REC_DIR`` or ``<log dir>/rec`` (macOS ``~/Library/Logs/ArenaBot/rec``, see ``platform.paths``). Old games are pruned per game type (MAX_MB_BY_GAME; MAX_ROOT_MB when PER_GAME_PRUNE is off).

Hot path cost: dict building from frozensets only (no numpy except one strided copy per snapshot interval);
JSON encoding, file IO and PNG encoding run on one background daemon thread.
"""
from __future__ import annotations

import atexit
import datetime
import json
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque

__all__ = ["install", "recorder", "Recorder", "FRAME_KEYS"]

FORMAT = "maze-rec-2"
RING_S = 3.0          # snapshot ring length (s)
SNAP_HZ = 4.0         # rec2: continuous screenshot stream rate (also feeds the event ring)
SNAP_DS = 4           # rec2: spatial downscale (every 4th native pixel ~ 1/4 resolution)
SHOT_Q = 70           # JPEG quality of the stream
SNAP_FLUSH = False    # rec2: event PNG flushes off (the continuous stream covers every moment)
KEYFRAME_S = 1.0      # rec2: full dot/orb keyframe at least every this many seconds
WAIT_ROW_S = 0.25     # rec2: at most one "wait" row per this interval while the runtime waits (no tick)
LOOP_GAP_S = 0.8          # runtime: a runtime process() gap above this logs a loop_gap event
SLOW_CALL_S = 0.3         # external calls slower than this are named in the next loop_gap
AFTER_S = 1.0         # aftermath kept after an event before the ring is flushed
SNAP_MIN_GAP_S = 1.0  # at most one flush per this interval (events inside it share the flush)
MAX_FLUSHES = 250     # per game
CLIP_PNG = True       # v19.5m2: one full-resolution PNG of the capture region on a "board is clipped" rejection
                      # (at most one per level and game; Maze only), written as clip_L<level>_<t>.png in the game dir
FULL_DOTS_EVERY = 100 # full dot list at least every N ticks (diffs in between)
MAX_GAME_MB = 800     # frames/events stop beyond this
MAX_SHOTS_MB = 500    # screenshot stream stops beyond this
MAX_ROOT_MB = 3000
# v9: separate budgets per game type, so a night of Snake never deletes Maze recordings (and the reverse).
# Games whose meta.json is missing or names another game share OTHER_MB. Off = the single MAX_ROOT_MB cap.
PER_GAME_PRUNE = True
MAX_MB_BY_GAME = {"flow": 1500, "maze": 1500}
OTHER_MB = 300
PRUNE_EVERY_GAMES = 20    # the writer thread prunes again after this many new games (and once at start-up)
STATS_S = 30.0

# Compact frame keys (frames.jsonl):
FRAME_KEYS = {
    "t": "recorder time, s since game start (monotonic)",
    "ts": "state timestamp (capture time), same clock",
    "lv": "level index in this game (1 = first board seen)",
    "wh": "[cols, rows]",
    "p": "player cell [x, y]",
    "hd": "player heading u/d/l/r",
    "f": "flames [[x, y, cls, fid, heading, exp]] cls L=lethal E=edible Z=frozen H=static hazard; fid = belief "
         "track id (0 = untracked); heading u/d/l/r/''; exp 1 = edible flicker (about to expire)",
    "cv": "edible cells the belief treats as lethal this tick (cannot reach inside the edible window)",
    "nd": "dots left", "dh": "dot-set hash (32 bit)",
    "dots": "full dot list (on level start, every FULL_DOTS_EVERY ticks, and when a diff would be large)",
    "de": "dots eaten since the previous tick", "da": "dots added since the previous tick",
    "bo": "blue orbs / bonus cells", "pu": "power-up icons [[x, y, kind]]",
    "fx": "active effects [[kind, age_s, est_remaining_s or null, source]]",
    "pc": "1 when the planner ran this tick (mode/why/pd/proute are fresh), else absent",
    "pd": "planner's chosen direction (may differ from d: controller holds/vetoes/overrides)",
    "proute": "planner's route (first 14 cells) when it ran",
    "m": "planner mode", "why": "planner reason", "route": "planned path (first 14 cells)",
    "cand": "planner top-k candidates if the planner exposes last_candidates",
    "pms": "planner CPU ms this tick", "cms": "whole controller decision wall ms (excl. vision)",
    "d": "decided direction (None = no key this tick)", "dr": "controller decision reason",
    "k": "key really sent after this tick's decision", "kt": "send time (s, recorder clock)",
    "kd": "decided key withheld by the cadence gate", "lag": "control lag ticks", "dly": "input delay ms",
    "per": "tick period ms", "tk": "MazeInputTiming.tick_ms (cell time used by the forecast/planner)",
    "sf": "player speed factor while a speed power-up runs (absent = 1.0)", "c": "controller instance number (changes on recovery probe adoption)",
}

_HD = {"up": "u", "down": "d", "left": "l", "right": "r"}
_OPP = {"up": "down", "down": "up", "left": "right", "right": "left"}


def _enabled_dir():
    if os.environ.get("ARENA_REC", "1") == "0":
        return None
    d = os.environ.get("ARENA_REC_DIR")
    if d:
        return d
    main = sys.modules.get("__main__")
    name = getattr(getattr(main, "__spec__", None), "name", "") or ""
    # On by default for the app itself: ``python -m arena_bot.simple_ui`` / ``arena_bot.app``, and the
    # packaged entry point (the macOS bundle and the PyInstaller builds), which sets ARENA_BOT_APP.
    if name in ("arena_bot.simple_ui", "arena_bot.app") or getattr(main, "ARENA_BOT_APP", False) is True:
        from .platform.paths import log_dir
        return os.path.join(str(log_dir()), "rec")
    return None


def _cells(s):
    return sorted([c[0], c[1]] for c in s) if s else []


def _wd(state, a, b):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if getattr(state, "wrap", False):
        dx, dy = min(dx, state.width - dx), min(dy, state.height - dy)
    return dx + dy


def _dv(d):
    return getattr(d, "value", d) if d is not None else None


class _Writer(threading.Thread):
    """Background JSON/PNG writer. Items: (kind, payload)."""

    def __init__(self, rec):
        super().__init__(name="decision-rec-writer", daemon=True)
        self.rec = rec
        self.q = queue.SimpleQueue()
        self.files = {}
        self.dir = None
        self.bytes = 0
        self.shot_bytes = 0
        self.dead = False

    def run(self):
        last_flush = time.monotonic()
        while True:
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                item = None
            try:
                if item is not None:
                    if item[0] == "stop":
                        self._close_files()
                        return
                    self._handle_item(item)
                    # drain what is queued right now without blocking
                    while True:
                        try:
                            item = self.q.get_nowait()
                        except queue.Empty:
                            break
                        if item[0] == "stop":
                            self._close_files()
                            return
                        self._handle_item(item)
                if time.monotonic() - last_flush >= 1.0:
                    self._flush()
                    last_flush = time.monotonic()
            except Exception as e:      # never die silently: count and continue
                self.rec.errors += 1
                self.rec.last_error = repr(e)[:200]

    def _close_files(self):
        """Flush and close every open file (on stop; Windows cannot delete or move files still open)."""
        for f in self.files.values():
            try:
                f.close()
            except Exception:
                pass
        self.files = {}

    def _flush(self):
        for f in self.files.values():
            try:
                f.flush()
            except Exception:
                pass

    def _handle_item(self, item):
        kind = item[0]
        if kind == "dir":
            for f in self.files.values():
                try:
                    f.close()
                except Exception:
                    pass
            self.files = {}
            self.dir = item[1]
            self.bytes = 0
            self.shot_bytes = 0
            os.makedirs(self.dir, exist_ok=True)
            self.games = getattr(self, "games", 0) + 1
            if PER_GAME_PRUNE and PRUNE_EVERY_GAMES and self.games % PRUNE_EVERY_GAMES == 0:
                prune_root(os.path.dirname(self.dir), current=self.dir)     # in this background thread
            return
        if self.dir is None:
            return
        if kind in ("frames", "events"):
            if self.bytes > MAX_GAME_MB * 1024 * 1024 and kind == "frames":
                return
            f = self.files.get(kind)
            if f is None:
                f = self.files[kind] = open(os.path.join(self.dir, kind + ".jsonl"), "a", buffering=1 << 16)
            line = json.dumps(item[1], separators=(",", ":"), default=str)
            self.bytes += len(line) + 1
            f.write(line + "\n")
        elif kind == "snaps":
            label, frames = item[1], item[2]
            d = os.path.join(self.dir, "snaps", label)
            os.makedirs(d, exist_ok=True)
            from PIL import Image
            idx = []
            for i, (t, img) in enumerate(frames):
                Image.fromarray(img).save(os.path.join(d, f"{i:03d}.png"), compress_level=1)
                idx.append([i, t])
            with open(os.path.join(d, "index.json"), "w") as fh:
                json.dump(idx, fh)
        elif kind == "shot":
            t, n, img = item[1], item[2], item[3]
            d = os.path.join(self.dir, "shots")
            if n == 1 or not os.path.isdir(d):
                os.makedirs(d, exist_ok=True)
            if self.shot_bytes > MAX_SHOTS_MB * 1024 * 1024:
                return
            from PIL import Image
            name = f"{n:06d}.jpg"
            path = os.path.join(d, name)
            Image.fromarray(img).save(path, quality=SHOT_Q)
            try:
                self.shot_bytes += os.path.getsize(path)
            except OSError:
                pass
            f = self.files.get("shots")
            if f is None:
                f = self.files["shots"] = open(os.path.join(self.dir, "shots.jsonl"), "a", buffering=1 << 14)
            f.write(json.dumps({"t": t, "f": name, "hw": [int(img.shape[0]), int(img.shape[1])]}) + "\n")
        elif kind == "json":
            # v19.5m2: encode first, then write (same bytes as json.dump): an unencodable value can no longer leave
            # a truncated file behind
            text = json.dumps(item[2], indent=1, default=str)
            with open(os.path.join(self.dir, item[1]), "w") as fh:
                fh.write(text)
        elif kind == "png":
            from PIL import Image
            Image.fromarray(item[2]).save(os.path.join(self.dir, item[1]), compress_level=1)


class Recorder:
    def __init__(self, root):
        self.root = root
        self.errors = 0
        self.last_error = ""
        self.writer = _Writer(self)
        self.writer.start()
        self.game = None            # the planner object of the current game (strong ref: no id reuse)
        self.flow = None            # FlowRecorder, created on the first Snake tick
        self.t0 = None
        self.now = time.monotonic()     # clock of the last tick (the controller's ``now``: monotonic live)
        self._reset_game()
        self.cost_n = 0
        self.cost_s = 0.0
        self.cost_max = 0.0
        self.cost_hist = [0, 0, 0, 0]   # <0.25, <0.5, <1, >=1 ms
        self.ctl_ids = {}
        self.slow = []
        self.last_slow_tag = ""
        self.loop_last = None       # runtime (rec2 port): (start, end) of the last runtime process() call
        self.slow_calls = []        # [label, seconds, t] of external calls > SLOW_CALL_S since the last loop_gap
        self.front_lost = None      # (monotonic, last_front) while io.frontmost() says False
        self.last_wait = -1e9
        self.last_rt = None
        self.last_rt_t = -1e9
        self.status_head = None
        self.status_since = None
        self.win_state = None
        atexit.register(self.close)
        try:
            self._prune()
        except Exception:
            pass

    # ------------------------------------------------------------------ game state
    def _reset_game(self):
        self.pending = None
        self.level = 0
        self.geo = None             # (w, h, wrap, walls)
        self.dots = None
        self.dh = None
        self.full_n = 0
        self.key_t = -1e9
        self.shot_n = 0
        self.prev_p = None
        self.prev_ts = None
        self.prev_hd = None
        self.prev_flames = []
        self.cur_state = None
        self.last_tick_t = None
        self.edible_any = False
        self.edible_near = frozenset()
        self.effects_seen = {}      # id(effect) -> ended flag
        self.pu_prev = {}
        self.ring = deque()
        self.last_snap = -1e9
        self.flush_due = None       # (due_time, label)
        self.last_flush = -1e9
        self.flushes = 0
        self.paused = False
        self.no_state_since = None
        self.planner_calls = None
        self.planner_s = None
        self.planner_err = 0
        self.stats_t = None
        self.ticks = 0
        self.keys = 0
        self.last_key = None        # (t, dir)
        self.clip_png_levels = set()    # v19.5m2: levels that already have their clip_L*.png

    def rel(self, t=None):
        return round((self.now if t is None else t) - (self.t0 or 0.0), 3)

    # ------------------------------------------------------------------ rec2: runtime/app wrappers
    def wait_row(self, reason, recovering):
        if self.t0 is None:
            return
        now = time.monotonic()
        if now - self.last_wait < WAIT_ROW_S:
            return
        self.last_wait = now
        self.now = now
        self.writer.q.put(("frames", {"t": self.rel(now), "wait": (reason or "")[:140], "rv": 1 if recovering else 0}))

    def rt_event(self, ev, reason=""):
        if self.t0 is None:
            return
        key = (ev, reason)
        now = time.monotonic()
        if key == self.last_rt and now - self.last_rt_t < 1.0:
            return
        self.last_rt, self.last_rt_t = key, now
        self.now = max(self.now, now)
        self.event(ev, reason=(reason or "")[:160])

    def status(self, text):
        if self.t0 is None or text is None:
            return
        paused = text.startswith(("Paused", "Stopped"))
        if paused:
            head = text.split(" · ")[0:2]
            head = " · ".join(head)[:120]
            if head != self.status_head:
                self.status_head = head
                if self.status_since is None:
                    self.status_since = time.monotonic()
                self.now = max(self.now, time.monotonic())
                self.event("status_paused", text=head)
        elif self.status_head is not None:
            dur = time.monotonic() - (self.status_since or time.monotonic())
            self.now = max(self.now, time.monotonic())
            self.event("status_resumed", after=self.status_head, dur_s=round(dur, 2))
            self.status_head = None
            self.status_since = None

    def patch_runtime_app(self):
        pkg = __package__ or "arena_bot"
        rec = self
        rt = sys.modules.get(pkg + ".runtime")
        if rt is not None and not getattr(rt.ContinuousController, "_rec_patched", False):
            CC = rt.ContinuousController
            o_proc, o_susp, o_inv, o_new = CC.process, CC.suspend, CC.invalidate_view, CC.new_round

            def process(self_, frame, now=None):
                n0 = rec.cost_n
                c0 = time.monotonic()
                le = rec.loop_last
                if le is not None and c0 - le[1] > LOOP_GAP_S and rec.t0 is not None:
                    try:      # loop freeze diagnosis: time spent OUTSIDE process (capture/restart OCR/focus/sleep)
                        rec.now = max(rec.now, c0)
                        rec.event("loop_gap", outside_s=round(c0 - le[1], 3), prev_process_s=round(le[1] - le[0], 3),
                                  slow_calls=rec.slow_calls[-8:])
                        rec.slow_calls = []
                    except Exception:
                        rec.errors += 1
                r = o_proc(self_, frame, now)
                rec.loop_last = (c0, time.monotonic())
                if rec.cost_n == n0:
                    try:
                        rec.wait_row(getattr(r, "reason", ""), self_.recovering)
                    except Exception:
                        rec.errors += 1
                return r

            def suspend(self_, reason, now=None, *a, **k):
                try:
                    rec.rt_event("suspend", reason)
                except Exception:
                    rec.errors += 1
                return o_susp(self_, reason, now, *a, **k)

            def invalidate_view(self_, reason, now=None, *a, **k):
                try:
                    rec.rt_event("invalidate", reason)
                except Exception:
                    rec.errors += 1
                return o_inv(self_, reason, now, *a, **k)

            def new_round(self_, now=None, *a, **k):
                try:
                    rec.rt_event("new_round", "")
                except Exception:
                    rec.errors += 1
                return o_new(self_, now, *a, **k)
            CC.process, CC.suspend, CC.invalidate_view, CC.new_round = process, suspend, invalidate_view, new_round
            CC._rec_patched = True
        app = sys.modules.get(pkg + ".app")
        if app is not None and not getattr(app, "_rec_patched", False):
            app._rec_patched = True
            DW = getattr(app, "DesktopWorker", None)
            if DW is not None:
                o_pub = DW.publish

                def publish(self_, frame, plan, text, *a, **k):
                    try:
                        rec.status(text)
                    except Exception:
                        rec.errors += 1
                    return o_pub(self_, frame, plan, text, *a, **k)
                DW.publish = publish
            self._patch_slow_calls(app, DW, pkg)
            WT = getattr(app, "WindowTracker", None)
            if WT is not None:
                o_poll, o_unch = WT.poll, WT.unchanged

                def poll(self_):
                    r = o_poll(self_)
                    try:
                        if r != rec.win_state:
                            rec.win_state = r
                            if rec.t0 is not None:
                                rec.event("win_poll", state=r, anchor=self_.anchor, pending=self_.pending)
                    except Exception:
                        rec.errors += 1
                    return r

                def unchanged(self_, *a, **k):
                    r = o_unch(self_, *a, **k)
                    if not r:
                        try:
                            if rec.t0 is not None:
                                rec.event("win_unchanged_false", anchor=self_.anchor, pending=self_.pending,
                                          read=self_.read())
                        except Exception:
                            rec.errors += 1
                    return r
                WT.poll, WT.unchanged = poll, unchanged

    def slow_call(self, label, dt, c0):
        if dt > SLOW_CALL_S:
            self.slow_calls.append([label, round(dt, 3), round(self.rel(c0), 2)])
            del self.slow_calls[:-20]

    def front_result(self, io, ok):
        """io.frontmost() outcome: one event when Chrome stops being frontmost and one when it is back,
        with every source's answer (NSWorkspace / direct LaunchServices / top window)."""
        if self.t0 is None:
            return
        now = time.monotonic()
        diag = dict(getattr(io, "last_front", None) or {})
        if not ok and self.front_lost is None:
            self.front_lost = (now, diag)
            self.now = max(self.now, now)
            self.event("front_lost", **{k: diag.get(k) for k in ("ns", "direct", "pid", "top_window")})
        elif ok and self.front_lost is not None:
            t_lost, d0 = self.front_lost
            self.front_lost = None
            self.now = max(self.now, now)
            self.event("front_back", after_s=round(now - t_lost, 3), lost=d0,
                       **{k: diag.get(k) for k in ("ns", "direct", "pid")})

    def _patch_slow_calls(self, app, DW, pkg):
        """rec2 port + runtime: time every external/blocking call of the worker loop; calls slower than
        SLOW_CALL_S are listed in the next ``loop_gap`` event (and io.frontmost transitions are logged)."""
        rec = self

        def timed(owner, name, label, front=False):
            orig = getattr(owner, name, None)
            if orig is None or getattr(orig, "_rec_timed", False):
                return
            def w(*a, **k):
                c0 = time.monotonic()
                r = None
                try:
                    r = orig(*a, **k)
                    return r
                finally:
                    try:
                        rec.slow_call(label, time.monotonic() - c0, c0)
                        if front and a:
                            rec.front_result(a[0], bool(r))
                    except Exception:
                        rec.errors += 1
            w._rec_timed = True
            w.__wrapped__ = orig
            setattr(owner, name, w)
        IO = getattr(app, "DesktopIO", None)
        if isinstance(IO, type):
            for nm in ("capture", "emergency_pressed", "tap", "focus_target", "click", "release_all", "displays"):
                timed(IO, nm, "io." + nm)
            timed(IO, "frontmost", "io.frontmost", front=True)
        if DW is not None:
            for nm in ("locate_board",):
                timed(DW, nm, "worker." + nm)
        for nm in ("target_window", "front_target_window"):
            timed(app, nm, "app." + nm)
        WT = getattr(app, "WindowTracker", None)
        if WT is not None:
            timed(WT, "hold", "win.hold")
        rs = sys.modules.get(pkg + ".restart")
        if rs is not None and hasattr(rs, "RestartAutomation"):
            timed(rs.RestartAutomation, "tick", "restart.tick")
            timed(rs.RestartAutomation, "_find", "restart.find(ocr)")
        hud = sys.modules.get(pkg + ".hud")
        if hud is not None and hasattr(hud, "HudReader"):
            timed(hud.HudReader, "offer", "hud.offer")

    def _snapshot(self, frame, mono):
        """Screenshot stream + event ring (one strided copy per 1/SNAP_HZ s)."""
        if frame is not None and mono - self.last_snap >= 1.0 / SNAP_HZ:
            try:
                small = frame[::SNAP_DS, ::SNAP_DS, :3].copy()
                self.last_snap = mono
                self.ring.append((self.rel(mono), small))
                self.shot_n += 1
                self.writer.q.put(("shot", self.rel(mono), self.shot_n, small))
                while self.ring and self.ring[-1][0] - self.ring[0][0] > RING_S + AFTER_S:
                    self.ring.popleft()
            except Exception:
                pass
        self._maybe_flush(mono)
        if self.stats_t is None:
            self.stats_t = mono
        elif mono - self.stats_t >= STATS_S:
            self.stats_t = mono
            self._stats_event("periodic")

    def _new_game(self, planner, ctl, game="maze"):
        if self.pending is not None:
            self._emit_frame(self.pending)
        if self.t0 is not None:
            self._stats_event("game_end")
            self.event("game_end")
        self._reset_game()
        try:
            self.patch_runtime_app()
        except Exception as e:
            self.errors += 1
            self.last_error = repr(e)[:200]
        self.game = planner
        self.t0 = self.now
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")[:-4] + "Z"
        self.dir = os.path.join(self.root, stamp.replace(".", ""))
        self.writer.q.put(("dir", self.dir))
        fmt = FORMAT
        keys = FRAME_KEYS
        if game == "flow":
            from . import flow_rec
            fmt, keys = flow_rec.FORMAT, flow_rec.FRAME_KEYS
        meta = dict(format=fmt, game=game, utc0=stamp, mono0=self.t0, pid=os.getpid(), keys=keys,
                    build=_build_info(), ring_s=RING_S, snap_hz=SNAP_HZ, snap_ds=SNAP_DS)
        try:
            v14 = getattr(planner, "v14", None)
            if v14 is not None:
                meta["planner_cfg"] = {k: getattr(v14, k) for k in dir(v14) if not k.startswith("_")
                                       and not callable(getattr(v14, k))}
                meta["planner_cfg"]["speed_table"] = {f"{a}x{b}": v for (a, b), v in
                                                      dict(v14.speed_table).items()}
                for k, v in list(meta["planner_cfg"].items()):
                    # v19.5m2: json refuses tuple keys (level_index {(21, 15): 1.5, ...} cut meta.json off at
                    # "level_index": {, so prune_root read Maze games as "other"): (a, b) -> "axb", like speed_table
                    if isinstance(v, dict) and any(not isinstance(kk, str) for kk in v):
                        meta["planner_cfg"][k] = {_json_key(kk): vv for kk, vv in v.items()}
            meta["planner"] = type(planner).__name__
            meta["controller_planner"] = getattr(type(ctl), "MAZE_PLANNER", None)
        except Exception:
            pass
        self.writer.q.put(("json", "meta.json", meta))
        self.event("game_start", planner=meta.get("planner"))

    def event(self, ev, **kw):
        kw["t"] = self.rel()
        kw["ev"] = ev
        if len(self.last_slow_tag) < 60:
            self.last_slow_tag += ev + ","
        self.writer.q.put(("events", kw))

    def _clip_png(self, observation, decision, frame):
        """v19.5m2: on a "Maze board is clipped" rejection, one full-resolution PNG of the capture region per level
        (the 4x-downsampled shot stream cannot show which squares made the lattice too wide)."""
        reason = next((r for r in (getattr(observation, "reason", None), getattr(decision, "reason", None))
                       if isinstance(r, str) and "board is clipped" in r), None)
        if reason is None or self.level in self.clip_png_levels:
            return
        self.clip_png_levels.add(self.level)
        img = frame[:, :, :3].copy()
        name = f"clip_L{self.level}_{self.rel():08.2f}.png"
        self.writer.q.put(("png", name, img))
        self.event("clip_png", file=name, level=self.level, hw=[int(img.shape[0]), int(img.shape[1])],
                   reason=reason[:160])

    def _emit_frame(self, rec):
        self.writer.q.put(("frames", rec))

    def _schedule_flush(self, label, now):
        if not SNAP_FLUSH:
            self.event("mark", label=label)
            return
        if self.flushes >= MAX_FLUSHES:
            return
        if self.flush_due is not None:
            return                  # a flush is already armed: this event's frames are inside it
        if now - self.last_flush < SNAP_MIN_GAP_S:
            return
        self.flush_due = (now + AFTER_S, f"{label}_{self.rel(now):08.2f}")

    def _maybe_flush(self, now):
        if self.flush_due is not None and now >= self.flush_due[0]:
            label = self.flush_due[1]
            self.flush_due = None
            self.last_flush = now
            self.flushes += 1
            frames = list(self.ring)
            if frames:
                self.writer.q.put(("snaps", label, frames))
                self.event("snaps", label=label, n=len(frames))

    def _stats_event(self, why):
        n = max(1, self.cost_n)
        self.event("rec_stats", why=why, ticks=self.cost_n, mean_ms=round(self.cost_s * 1000 / n, 4),
                   max_ms=round(self.cost_max * 1000, 3), hist_ms=dict(zip(("<.25", "<.5", "<1", ">=1"),
                                                                         self.cost_hist)),
                   errors=self.errors, last_error=self.last_error, flushes=self.flushes, slow=self.slow[-10:],
                   ctl=self._ctl_counts(), **self._maze_vis())

    def _maze_vis(self):
        """v19.5m3 fix C: Maze tracker counters for rec_stats ({} for every other game, so Snake's event is unchanged):
        L5 known-grid snaps (iqos_maze._snap_known_grid) and the last one, "clipped" rejections, and fix A's icon-blink
        wall holds."""
        c = getattr(self, "_last_ctl", None)
        c = getattr(c, "active", c)
        if c is None or getattr(c, "kind", None) != "maze":
            return {}
        tr = getattr(c, "tracker", None)
        if tr is None:
            return {}
        try:
            return {"vis": dict(grid_snaps=int(getattr(tr, "grid_snaps", 0) or 0),
                                last_grid_snap=getattr(tr, "last_grid_snap", None),
                                clip_rejects=int(getattr(tr, "clip_rejects", 0) or 0),
                                icon_wall_holds=int(getattr(tr, "icon_wall_holds", 0) or 0))}
        except Exception:
            return {}

    def _ctl_counts(self):
        """Turn-key diagnostics of the last controller seen (pre-send rejections, misses, repeats)."""
        c = getattr(self, "_last_ctl", None)
        c = getattr(c, "active", c)
        if c is None:
            return None
        return dict(presend_reject=dict(getattr(c, "presend_reject", None) or {}),
                    presend_acks=getattr(c, "presend_acks", 0), presend_missed=getattr(c, "presend_missed", 0),
                    missed_turns=getattr(c, "missed_turns", 0), bend_repeats=getattr(c, "bend_repeats", 0))

    # ------------------------------------------------------------------ hooks
    def tick(self, ctl, observation, now, frame, decision, cms):
        self._last_ctl = ctl
        c0 = time.perf_counter()
        try:
            self._tick(ctl, observation, now, frame, decision, cms)
        except Exception as e:
            self.errors += 1
            self.last_error = repr(e)[:200]
            if self.errors <= 5:
                try:
                    self.event("rec_error", err=self.last_error)
                except Exception:
                    pass
        dt = time.perf_counter() - c0
        self.cost_n += 1
        self.cost_s += dt
        if dt > self.cost_max:
            self.cost_max = dt
        ms = dt * 1000
        if ms >= 1.0 and len(self.slow) < 50:
            self.slow.append((round(ms, 2), self.rel(), self.last_slow_tag))
        self.last_slow_tag = ""
        self.cost_hist[0 if ms < .25 else 1 if ms < .5 else 2 if ms < 1 else 3] += 1

    def _tick(self, ctl, observation, now, frame, decision, cms):
        kind = getattr(ctl, "kind", None)
        if kind == "flow":
            self.now = time.monotonic() if now is None else float(now)
            if self.flow is None:
                from .flow_rec import FlowRecorder
                self.flow = FlowRecorder(self)
            self.flow.tick(ctl, observation, now, frame, decision, cms)
            return
        if kind != "maze":
            return
        state = getattr(observation, "state", None)
        self.now = time.monotonic() if now is None else float(now)
        planner = getattr(ctl, "maze_planner", None)
        if planner is not None and planner is not self.game:
            self._new_game(planner, ctl)
        if self.t0 is None:
            return                  # nothing recognised yet in this process
        mono = self.now
        # snapshot ring (one strided copy per 1/SNAP_HZ s)
        if frame is not None and mono - self.last_snap >= 1.0 / SNAP_HZ:
            try:
                small = frame[::SNAP_DS, ::SNAP_DS, :3].copy()
                self.last_snap = mono
                self.ring.append((self.rel(mono), small))
                self.shot_n += 1
                self.writer.q.put(("shot", self.rel(mono), self.shot_n, small))
                while self.ring and self.ring[-1][0] - self.ring[0][0] > RING_S + AFTER_S:
                    self.ring.popleft()
            except Exception:
                pass
        self._maybe_flush(mono)
        if self.stats_t is None:
            self.stats_t = mono
        elif mono - self.stats_t >= STATS_S:
            self.stats_t = mono
            self._stats_event("periodic")
        lt = self.last_tick_t
        self.last_tick_t = mono
        if lt is not None and mono - lt > 0.5:
            self.event("tick_gap", gap_s=round(mono - lt, 2))
        if state is None:
            if not self.paused:
                self.paused = True
                self.no_state_since = mono
                self.event("pause", reason=(getattr(decision, "reason", "") or "")[:160])
            if CLIP_PNG and frame is not None:
                self._clip_png(observation, decision, frame)
            return
        if self.paused:
            self.paused = False
            self.event("resume", gap_s=round(mono - (self.no_state_since or mono), 2),
                       reason=(getattr(decision, "reason", "") or "")[:120])
        if self.pending is not None:
            self._emit_frame(self.pending)
            self.pending = None
        self.ticks += 1
        ts = float(getattr(state, "timestamp", 0.0) or 0.0)
        p = state.player
        rec = {"t": self.rel(mono), "ts": self.rel(ts) if ts else None}
        cid = self.ctl_ids.get(id(ctl))
        if cid is None:
            cid = self.ctl_ids[id(ctl)] = len(self.ctl_ids) + 1
            if len(self.ctl_ids) > 64:
                self.ctl_ids = {id(ctl): cid}
        rec["c"] = cid
        # ---- level / geometry
        dims = (state.width, state.height)
        walls = state.walls
        pellets = state.pellets
        new_level = False
        if self.geo is None:
            new_level = True
        else:
            gw, gh, gwrap, gwalls = self.geo
            refill = self.dots is not None and len(pellets) > len(self.dots) + 20
            if (gw, gh) != dims or (gwalls is not walls and len(walls ^ gwalls) > 5) or refill:
                new_level = True
                self.event("level_clear?", level=self.level, dots_left=len(self.dots or ()),
                           how="refill" if refill else "layout")
        if new_level:
            self.level += 1
            self.geo = (state.width, state.height, bool(state.wrap), walls)
            self.event("level_start", level=self.level, wh=list(dims), wrap=bool(state.wrap),
                       walls=_cells(walls), dots=_cells(pellets), orbs=_cells(state.bonuses),
                       powerups=_cells(state.powerups), player=list(p))
            self.dots = None
            self.prev_p = None
        elif self.geo[3] is not walls:
            if walls != self.geo[3]:
                self.event("walls_change", added=_cells(walls - self.geo[3]), removed=_cells(self.geo[3] - walls))
            self.geo = (self.geo[0], self.geo[1], self.geo[2], walls)
        rec["lv"] = self.level
        rec["wh"] = [state.width, state.height]
        rec["p"] = [p[0], p[1]]
        hd = _dv(getattr(state, "direction", None))
        rec["hd"] = _HD.get(hd, "")
        # ---- flames
        belief = getattr(planner, "belief", None) if planner is not None else None
        fires = getattr(belief, "fires", None) or ()
        edible = frozenset(getattr(state, "edible_enemies", None) or ())
        frozen = frozenset(getattr(state, "frozen_enemies", None) or ())
        hazards = frozenset(getattr(state, "hazards", None) or ())
        fl = []
        for cls, cells in (("E", edible - state.enemies), ("L", state.enemies - frozen - hazards),
                           ("Z", frozen), ("H", hazards)):
            for c in cells:
                fid, fh, ex = 0, "", 0
                for f in fires:
                    if c in f.cells:
                        fid = f.fid
                        fh = _HD.get(_dv(f.heading), "")
                        ex = 1 if f.expiring else 0
                        break
                fl.append([c[0], c[1], cls, fid, fh, ex])
        rec["f"] = fl
        conv = getattr(belief, "converted", None)
        if conv:
            rec["cv"] = _cells(conv)
        # ---- dots (diffs)
        nd = len(pellets)
        rec["nd"] = nd
        dh = hash(pellets) & 0xFFFFFFFF
        rec["dh"] = dh
        if self.dots is None or mono - self.key_t >= KEYFRAME_S:
            rec["dots"] = _cells(pellets)
            rec["kf"] = 1
            self.key_t = mono
            self.full_n = 0
        elif dh != self.dh:
            eaten = self.dots - pellets
            added = pellets - self.dots
            if len(eaten) + len(added) > 12:
                rec["dots"] = _cells(pellets)
                self.full_n = 0
            else:
                if eaten:
                    rec["de"] = _cells(eaten)
                if added:
                    rec["da"] = _cells(added)
        self.full_n += 1
        self.dots = pellets
        self.dh = dh
        if state.bonuses:
            rec["bo"] = _cells(state.bonuses)
        kinds = dict(getattr(state, "powerup_kinds", None) or ())
        pu = {c: kinds.get(c, "?") for c in state.powerups}
        if pu:
            rec["pu"] = [[c[0], c[1], k] for c, k in sorted(pu.items())]
        # ---- effects
        if belief is not None:
            totals = {}
            try:
                totals = dict(getattr(getattr(planner, "v14", None), "edible_total", None) or {})
            except Exception:
                pass
            fx = []
            for e in getattr(belief, "effects", ()) or ():
                key = id(e)
                seen = self.effects_seen.get(key)
                if seen is None:
                    self.effects_seen[key] = e.ended is not None
                    self.event("effect_start", kind=e.kind, source=e.source, cell=e.cell,
                               onset=self.rel(e.onset) if e.onset else None, player=list(p))
                    if e.source == "pickup":
                        self.event("powerup_picked", kind=e.kind, cell=e.cell, player=list(p))
                        self._schedule_flush("pickup_" + str(e.kind), mono)
                elif not seen and e.ended is not None:
                    self.effects_seen[key] = True
                    self.event("effect_end", kind=e.kind, dur_s=round(e.ended - e.onset, 2), note=e.note)
                if e.ended is None:
                    age = ts - e.onset if ts else 0.0
                    tot = totals.get(e.kind)
                    if tot is None and e.kind == "speed":      # speed hunt: measured duration
                        try:
                            from .maze_belief import SPEED_EFFECT_S
                            tot = SPEED_EFFECT_S
                        except Exception:
                            tot = None
                    fx.append([e.kind, round(age, 2), round(tot - age, 2) if tot else None, e.source])
            if len(self.effects_seen) > 64:
                live = {id(e) for e in getattr(belief, "effects", ())}
                self.effects_seen = {k: v for k, v in self.effects_seen.items() if k in live}
            if fx:
                rec["fx"] = fx
        # ---- edible / eat / death events
        ed_now = edible - state.enemies
        if bool(ed_now) != self.edible_any:
            self.edible_any = bool(ed_now)
            self.event("edible_start" if ed_now else "edible_end", n=len(ed_now), player=list(p))
            self._schedule_flush("edible_" + ("on" if ed_now else "off"), mono)
        if self.prev_p is not None:
            gone = self.edible_near - ed_now
            if gone and not (gone & state.enemies):
                self.event("eat?", cells=_cells(gone), player=list(p))
                self._schedule_flush("eat", mono)
            if _wd(state, p, self.prev_p) >= 3 and (self.prev_ts is None or not ts or ts - self.prev_ts <= 30):
                near = sorted(((_wd(state, self.prev_p, (x, y)), x, y, cls, fid) for x, y, cls, fid, _h, _e in
                               self.prev_flames), key=lambda r: r[0])[:4] if self.prev_flames else []
                self.event("death?", at=list(self.prev_p), respawn=list(p), prev_heading=self.prev_hd,
                           nearest_flames=[list(n) for n in near], dots_left=nd)
                self._schedule_flush("death", mono - AFTER_S)   # flush now: the 3 s BEFORE the jump
        self.edible_near = frozenset(c for c in ed_now if _wd(state, c, p) <= 1)
        self.prev_p, self.prev_ts, self.prev_hd = p, ts, rec["hd"]
        self.prev_flames = fl
        # ---- planner
        if planner is not None:
            st = getattr(planner, "stats", None) or {}
            calls = st.get("calls")
            tot = st.get("total_s")
            if calls is not None and calls != self.planner_calls:
                if self.planner_calls is not None:
                    rec["pc"] = 1
                    if tot is not None and self.planner_s is not None:
                        rec["pms"] = round((tot - self.planner_s) * 1000, 2)
                    rec["m"] = getattr(planner, "last_mode", None)
                    rec["why"] = (getattr(planner, "last_detail", "") or "")[:140]
                    try:
                        dl = planner.decision_log
                        if dl:
                            rec["pd"] = _HD.get(dl[-1][3], dl[-1][3])
                        tour = planner.tour
                        if tour:
                            rec["proute"] = [[c[0], c[1]] for c in tuple(tour)[:14]]
                    except Exception:
                        pass
                    cand = getattr(planner, "last_candidates", None)
                    if cand:
                        rec["cand"] = cand
                self.planner_calls = calls
            self.planner_s = tot
            err = st.get("errors", 0) or 0
            if err != self.planner_err:
                self.event("planner_error", n=err - self.planner_err, detail=(getattr(planner, "last_detail", "")
                                                                              or "")[:160])
                self.planner_err = err
        plan = getattr(decision, "plan", None)
        if plan is not None:
            rec["d"] = _HD.get(_dv(plan.direction), "")
            if rec.get("pc") or plan.path:
                rec["route"] = [[c[0], c[1]] for c in (plan.path or ())[:14]]
        rec["dr"] = (getattr(decision, "reason", "") or "")[:100]
        rec["cms"] = round(cms * 1000, 2)
        rec["lag"] = getattr(state, "control_lag_ticks", None)
        tm = getattr(ctl, "timing", None)
        if tm is not None:
            try:
                rec["dly"] = round(tm.delay_ms, 1)
            except Exception:
                pass
        if getattr(ctl, "period", None):
            rec["per"] = round(ctl.period * 1000, 1)
        if tm is not None:                                     # speed hunt
            try:
                tk = tm.tick_ms
                if tk:
                    rec["tk"] = round(tk, 1)
                sf = getattr(tm, "speed_factor", 1.0)
                if sf != 1.0:
                    rec["sf"] = sf
            except Exception:
                pass
        self.pending = rec
        self.cur_state = state

    def sent(self, ctl, direction, now):
        if getattr(ctl, "kind", None) == "flow":
            try:
                if self.flow is not None:
                    self.flow.sent(ctl, direction, now)
            except Exception as e:
                self.errors += 1
                self.last_error = repr(e)[:200]
            return
        try:
            if getattr(ctl, "kind", None) != "maze" or self.t0 is None:
                return
            t = self.rel(now if now is not None else time.monotonic())
            d = _dv(direction)
            if self.pending is not None:
                self.pending["k"] = _HD.get(d, d)
                self.pending["kt"] = t
            self.keys += 1
            st = getattr(ctl, "state", None)
            hd = _dv(getattr(st, "direction", None)) if st is not None else None
            if hd is not None and _OPP.get(hd) == d:
                self.event("reversal", frm=_HD.get(hd), to=_HD.get(d), player=list(st.player),
                           since_last_key=round(t - self.last_key[0], 3) if self.last_key else None)
            self.last_key = (t, d)
        except Exception as e:
            self.errors += 1
            self.last_error = repr(e)[:200]

    def deferred(self, ctl, direction, now):
        try:
            if getattr(ctl, "kind", None) != "maze" or self.t0 is None:
                return
            if self.pending is not None:
                self.pending["kd"] = _HD.get(_dv(direction), "")
        except Exception:
            self.errors += 1

    # ------------------------------------------------------------------ lifecycle
    def close(self):
        try:
            if self.pending is not None:
                self._emit_frame(self.pending)
                self.pending = None
            if self.t0 is not None:
                if self.flush_due is not None:
                    self.flush_due = (-1e18, self.flush_due[1])
                    self._maybe_flush(self.now)
                self._stats_event("exit")
            self.writer.q.put(("stop",))
            self.writer.join(timeout=5.0)
        except Exception:
            pass

    def _prune(self):
        if PER_GAME_PRUNE:
            prune_root(self.root)
            return
        if not os.path.isdir(self.root):
            return
        games = sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))
        sizes = []
        for g in games:
            tot = 0
            for dp, _dn, fn in os.walk(os.path.join(self.root, g)):
                for f in fn:
                    try:
                        tot += os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            sizes.append((g, tot))
        total = sum(s for _g, s in sizes)
        while sizes and total > MAX_ROOT_MB * 1024 * 1024:
            g, s = sizes.pop(0)
            shutil.rmtree(os.path.join(self.root, g), ignore_errors=True)
            total -= s


def _json_key(k):
    """A JSON object key for a planner_cfg dict key: (a, b) -> "axb" (the speed_table form), else str(k)."""
    if isinstance(k, tuple) and len(k) == 2:
        return f"{k[0]}x{k[1]}"
    return k if isinstance(k, str) else str(k)


def _game_size(path):
    tot = 0
    for dp, _dn, fn in os.walk(path):
        for f in fn:
            try:
                tot += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return tot


def _game_kind(path):
    try:
        with open(os.path.join(path, "meta.json")) as fh:
            g = json.load(fh).get("game")
    except Exception:
        return "other"
    return g if g in MAX_MB_BY_GAME else "other"


def prune_root(root, current=None):
    """Delete the oldest games of each game type beyond its budget. ``current`` (the game being written) is
    never deleted. Returns the deleted directory names. Never raises."""
    deleted = []
    try:
        if not os.path.isdir(root):
            return deleted
        groups = {}
        for g in sorted(os.listdir(root)):
            path = os.path.join(root, g)
            if not os.path.isdir(path) or (current and os.path.abspath(path) == os.path.abspath(current)):
                continue
            groups.setdefault(_game_kind(path), []).append((g, _game_size(path)))
        for kind, games in groups.items():
            budget = MAX_MB_BY_GAME.get(kind, OTHER_MB) * 1024 * 1024
            total = sum(s for _g, s in games)
            while games and total > budget:
                g, s = games.pop(0)          # names are UTC stamps: oldest first
                shutil.rmtree(os.path.join(root, g), ignore_errors=True)
                deleted.append(g)
                total -= s
    except Exception:
        pass
    return deleted


def _build_info():
    try:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        info = {"root": here}
        man = os.path.join(here, "MANIFEST.json")
        if os.path.exists(man):
            with open(man) as fh:
                m = json.load(fh)
            info["status"] = str(m.get("status", ""))[:120]
        ui = sys.modules.get(__package__ + ".simple_ui") if __package__ else None   # never import Qt here
        if ui is not None:
            info["tag"] = getattr(getattr(ui, "SimpleWindow", None), "BUILD_TAG", None) or getattr(ui, "BUILD_TAG", None)
        return info
    except Exception:
        return {}


_REC = []


def recorder():
    return _REC[0] if _REC else None


def install(cls, root=None):
    """Wrap Controller methods with the recorder. No-op (class untouched) when disabled."""
    try:
        if getattr(cls, "_decision_rec_installed", False):
            return recorder()
        root = root or _enabled_dir()
        if not root:
            return None
        rec = Recorder(root)
        _REC[:] = [rec]
        orig_po = cls._process_observation
        orig_sent = cls.command_sent
        orig_def = cls.command_deferred
        perf = time.perf_counter

        def _process_observation(self, observation, now, frame=None):
            c0 = perf()
            d = orig_po(self, observation, now, frame=frame)
            rec.tick(self, observation, now, frame, d, perf() - c0)
            return d

        def command_sent(self, direction, now=None):
            r = orig_sent(self, direction, now)
            rec.sent(self, direction, now)
            return r

        def command_deferred(self, direction, now=None):
            r = orig_def(self, direction, now)
            rec.deferred(self, direction, now)
            return r

        cls._process_observation = _process_observation
        cls.command_sent = command_sent
        cls.command_deferred = command_deferred
        cls._decision_rec_installed = True
        return rec
    except Exception:
        return None
