"""A small model of the IQOS Flow client/server loop, for tests and the offline simulator.

Follows the game client's behaviour (read from its JavaScript):
* the server moves the snake every ``tick_ms`` and applies the direction it
  last received (reversals ignored); its snapshot reaches the client
  ``down_ms`` later;
* the client reads arrow keys once per animation frame (``isDown``), keeps one
  turn in flight and queues at most two; a queued turn is sent when the
  server confirms the previous one; a sent turn reaches the server ``up_ms``
  later;
* the head is drawn gliding over 1.25 ticks, so the drawn head crosses into a
  cell 0.75 tick after its snapshot arrived (``progress`` = drawn offset from
  the cell centre, -0.5..0.5);
* an instant tap (``hold`` 0) is seen by the frame loop only with probability
  ``instant_seen`` (live: 10 of 64 keys).
Walls are deadly; one food; +1 segment per food.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from arena_bot.model import Direction, GameState

DELTA = {Direction.UP: (0, -1), Direction.RIGHT: (1, 0), Direction.DOWN: (0, 1), Direction.LEFT: (-1, 0)}


@dataclass
class FlowGameModel:
    w: int = 21
    h: int = 14
    tick_ms: float = 190.0
    up_ms: float = 40.0
    down_ms: float = 40.0
    jitter_ms: float = 15.0
    frame_ms: float = 1000.0 / 60.0
    display_ms: float = 20.0
    instant_seen: float = 0.16
    seed: int = 0
    start: tuple = (5, 6)
    item_rate: float = 0.0          # chance that eating food spawns a bonus item (live: ~0.45)
    speed_factor: float = 1.5       # the lightning's speed-up (live v12-v14: x1.43)
    item_kinds: tuple = ("extra10", "extra50", "triple", "shield", "shrink", "speed", "freeze")
    item_life_s: float = 5.5
    tail_solid: bool = False        # the cell the tail occupies is fatal to enter (IQOS Flow, live v5)
    effect_s: float = 5.0
    barriers: tuple = ()            # level 2+: static barrier cells (fatal, drawn as walls)
    rng: random.Random = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.body = [self.start]
        self.dir = Direction.RIGHT
        self.server_next = Direction.RIGHT
        self.grow = 0
        self.dead = None
        self.eaten = 0
        self.t_next_tick = self.tick_ms / 1000.0
        self.snapshots = [(0.0, tuple(self.body), self.dir)]   # (arrival, body, direction)
        self.inbox = []        # (arrive_server, direction)
        self.keys = []         # (down_t, up_t, direction, seen_override)
        self.pending = []      # client queue
        self.in_flight = None
        self.last_conf_dir = self.dir
        self.t_frame = 0.0
        self.food = None
        self.item = None            # (cell, kind, t_spawn)
        self.effects = {}           # kind -> until
        self.score = 0
        self.items_taken = []
        self.now = 0.0
        self.spawn()

    # ------------------------------------------------------------------ world
    def spawn(self):
        occ = set(self.body) | set(self.barriers)
        free = [(x, y) for y in range(self.h) for x in range(self.w) if (x, y) not in occ]
        self.food = self.rng.choice(free) if free else None

    def press(self, t, direction, hold=0.0):
        seen = None if hold > 0 else (self.rng.random() < self.instant_seen)
        self.keys.append((t + 0.002, t + 0.002 + max(hold, 0.0003), direction, seen))

    def _client_frame(self, t):
        # keys held at this frame (the first in the client's check order wins: left, right, up, down)
        order = (Direction.LEFT, Direction.RIGHT, Direction.UP, Direction.DOWN)
        down = []
        for k in list(self.keys):
            d0, d1, d, seen = k
            if seen is not None:
                if d0 <= t:
                    self.keys.remove(k)
                    if seen:
                        down.append(d)
            elif d0 <= t <= d1:
                down.append(d)
            elif t > d1:
                self.keys.remove(k)
        if down:
            d = min(down, key=order.index)
            self._face(d)
        # confirmations
        while self.pending:
            e = self.pending[0]
            if self.in_flight is not None:
                break
            eff = self.last_conf_dir
            if e in (eff, eff.opposite):
                self.pending.pop(0)
                continue
            self.pending.pop(0)
            self.in_flight = e
            self.inbox.append((t + (self.up_ms + self.rng.uniform(0, self.jitter_ms)) / 1000.0, e))
            break

    def _face(self, d):
        if len(self.pending) >= 2:
            return
        last = self.pending[-1] if self.pending else (self.in_flight or self.last_conf_dir)
        if d in (last, last.opposite):
            return
        self.pending.append(d)

    def _active(self, kind, t):
        return self.effects.get(kind, -1.0) > t

    def _tick_s(self, t):
        return self.tick_ms / 1000.0 / (self.speed_factor if self._active("speed", t) else 1.0)

    def _server_tick(self, t):
        self.now = t
        if self.item is not None and t - self.item[2] > self.item_life_s:
            self.item = None
        if self._active("freeze", t):
            return
        for item in list(self.inbox):
            if item[0] <= t:
                self.inbox.remove(item)
                if item[1] != self.dir.opposite:
                    self.server_next = item[1]
        self.dir = self.server_next
        dx, dy = DELTA[self.dir]
        hx, hy = self.body[0][0] + dx, self.body[0][1] + dy
        if not (0 <= hx < self.w and 0 <= hy < self.h):
            if not self._active("shield", t):
                self.dead = "wall"
                return
            hx, hy = hx % self.w, hy % self.h
        head = (hx, hy)
        if head in self.barriers:
            self.dead = "barrier"
            return
        if self.item is not None and head == self.item[0] and self.item[1] == "barrier":
            self.dead = "barrier"
            return
        ate = head == self.food
        if ate:
            self.grow += 1
            self.score += 3 if self._active("triple", t) else 1
        got = None
        if self.item is not None and head == self.item[0]:
            got = self.item[1]
            self.items_taken.append(got)
            self.item = None
            if got == "extra10":
                self.score += 10
            elif got == "extra50":
                self.score += 50
            if got in ("triple", "shield", "speed", "freeze"):
                self.effects[got] = t + self.effect_s
            if got != "shrink":
                self.grow += 1
        if self.grow > 0:
            keep, self.grow = self.body, self.grow - 1
        else:
            keep = self.body[:-1]
        if head in keep or (self.tail_solid and head == self.body[-1]):
            self.dead = "self"
            return
        self.body = [head] + list(keep)
        if got == "shrink":
            self.body = self.body[:max(1, len(self.body) // 2)]
        if ate:
            self.eaten += 1
            self.spawn()
            if self.item is None and self.rng.random() < self.item_rate:
                occ = set(self.body) | {self.food} | set(self.barriers)
                free = [(x, y) for y in range(self.h) for x in range(self.w) if (x, y) not in occ]
                if free:
                    self.item = (self.rng.choice(free), self.rng.choice(self.item_kinds), t)
        arr = t + (self.down_ms + self.rng.uniform(0, self.jitter_ms)) / 1000.0
        self.snapshots.append((arr, tuple(self.body), self.dir))

    def advance(self, t_end):
        """Run server ticks and client frames up to ``t_end``."""
        while not self.dead:
            nxt = min(self.t_next_tick, self.t_frame)
            if nxt > t_end:
                break
            if self.t_next_tick <= self.t_frame:
                self._server_tick(self.t_next_tick)
                self.t_next_tick += self._tick_s(self.t_next_tick)
            else:
                # client: apply arrived snapshots' direction confirmations first
                for arr, body, d in self.snapshots[-3:]:
                    if arr <= self.t_frame and self.in_flight is not None and d == self.in_flight:
                        self.in_flight = None
                        self.last_conf_dir = d
                    elif arr <= self.t_frame and self.in_flight is None:
                        self.last_conf_dir = d
                self._client_frame(self.t_frame)
                self.t_frame += self.frame_ms / 1000.0

    # ------------------------------------------------------------------ view
    def view(self, t):
        """What a capture at ``t`` shows: (state, progress) or None before the first snapshot."""
        tv = t - self.display_ms / 1000.0
        snaps = [s for s in self.snapshots if s[0] <= tv]
        if not snaps:
            return None
        k = len(snaps) - 1
        arr, body, d = snaps[k]
        u = (tv - arr) / self._tick_s(tv)
        pos = -1.25 + min(u, 1.25)
        if pos >= -0.5 or k == 0:
            vis_body, pg = body, max(-0.5, min(0.5, pos if k else 0.0))
        else:
            vis_body, pg = snaps[k - 1][1], pos + 1.0
        items = ()
        if self.item is not None and self.item[2] <= tv:
            items = ((self.item[0], self.item[1]),)
        obst = frozenset(c for c, _ in items if c not in vis_body) | frozenset(self.barriers)
        st = GameState(self.w, self.h, tuple(vis_body), frozenset([self.food]) if self.food else frozenset(),
                       obst, d, False, timestamp=t)
        return st, pg, items


class ModelTracker:
    """Stands in for the vision tracker: ``observe`` returns the model's view at ``timestamp``."""

    def __init__(self, game: FlowGameModel):
        self.game = game
        self.last_detection = None
        self.adaptations = 0

    def observe(self, frame, timestamp=None):
        v = self.game.view(timestamp)
        if v is None:
            self.last_detection = None
            return SimpleNamespace(state=None, reason="no board")
        st, pg, items = v
        tv = getattr(self.game, "true_view", None)
        true = tv[0] if tv is not None else st
        self.last_detection = SimpleNamespace(progress=pg, items=items,
                                              rings=[SimpleNamespace(u=float(c[0]), v=float(c[1]))
                                                     for c in true.snake[1:]])
        return SimpleNamespace(state=st, reason="ok")

    def reset(self):
        pass


def run_round(make_controller, game: FlowGameModel, *, seconds=60.0, capture_ms=60.0, hold=0.07, capture_jitter_ms=8.0):
    """Drive a real ``Controller`` against the model. Returns a result dict."""
    from arena_bot.dispatch import should_send
    ctrl = make_controller(ModelTracker(game))
    rng = random.Random(game.seed + 7)
    t, keys, stops = 0.05, 0, 0
    while t < seconds and not game.dead:
        game.advance(t)
        if game.dead:
            break
        dec = ctrl.process(None, now=t)
        if dec.stop:
            stops += 1
        elif should_send(ctrl, dec):
            ts = t + 0.003
            game.press(ts, dec.plan.direction, hold)
            ctrl.command_sent(dec.plan.direction, now=ts)
            keys += 1
        t += (capture_ms + rng.uniform(-capture_jitter_ms, capture_jitter_ms)) / 1000.0
    tm = ctrl.timing
    out = {"eaten": game.eaten, "dead": game.dead, "t": round(t, 2), "keys": keys, "stops": stops,
           "score": game.score, "items_taken": list(game.items_taken)}
    if tm is not None and hasattr(tm, "snapshot"):
        out.update(tm.snapshot())
    return out


# --------------------------------------------------------------------------- live-calibrated model (v4)

LIVE_ITEM_WEIGHTS = {"extra10": 81, "shrink": 67, "shield": 62, "extra50": 55, "triple": 50, "speed": 47,
                     "freeze": 46}      # unique sightings in 80 live v3 rounds


@dataclass
class LiveFlowModel(FlowGameModel):
    """The model above with the effects measured on the live v3 rounds.

    * uplink latency: ``up_ms`` + uniform jitter, plus with probability ``tail_p`` an exponential extra delay
      of mean ``tail_ms`` (the live key-to-tick latency is spread over ~230 ms and skewed late);
    * the triple multiplies the score by 3 at once; every pickup gives +1; the helmet lasts 3.3-8.4 s;
    * item kinds drawn with the live frequencies;
    * recognition gaps: after a meal the board is not recognised for a while with probability
      ``blind_eat_p`` (log-normal duration, median ``blind_eat_med_s``), single-frame ``length_drop`` losses
      with probability ``drop_p`` per capture, and truncated bodies (the rest of the body seen as obstacles)
      with probability ``trunc_p`` per capture.
    """
    tail_p: float = 0.0
    tail_ms: float = 0.0
    blind_eat_p: float = 0.0
    blind_eat_med_s: float = 0.35
    drop_p: float = 0.0
    trunc_p: float = 0.0
    live_items: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.blind_until = -1.0
        self.vrng = random.Random(self.seed + 101)
        self.items_spawned, self.items_expired = [], []
        self.shield_border = None
        self.true_view = None
        self.truncated = False
        if self.live_items:
            self.item_kinds = tuple(k for k, n in LIVE_ITEM_WEIGHTS.items() for _ in range(n))

    def _client_frame(self, t):
        n0 = len(self.inbox)
        super()._client_frame(t)
        if len(self.inbox) > n0 and self.tail_p > 0 and self.rng.random() < self.tail_p:
            arr, d = self.inbox[-1]
            self.inbox[-1] = (arr + self.rng.expovariate(1.0 / self.tail_ms) / 1000.0, d)

    def _server_tick(self, t):
        before_eaten, before_items = self.eaten, len(self.items_taken)
        prev_item = self.item
        super()._server_tick(t)
        if prev_item is not None and self.item is not prev_item and len(self.items_taken) == before_items:
            self.items_expired.append(prev_item[1])
        if self.item is not None and self.item is not prev_item:
            self.items_spawned.append(self.item[1])
        if len(self.items_taken) > before_items:
            got = self.items_taken[-1]
            if got == "triple":
                self.effects.pop("triple", None)      # no lasting effect: x3 at once
                self.score *= 3
            self.score += 1
            if got == "shield":
                self.effects["shield"] = t + self.rng.uniform(3.3, 8.4)
                # border: grey/dark while on, an ending phase >= 1 s before the end (live: 2.4-4.4 s after
                # the start)
                end = self.effects["shield"]
                self.shield_border = (t, min(end - 1.0, t + self.vrng.uniform(2.4, 4.4)), end)
        if self.eaten > before_eaten and self.blind_eat_p > 0 and self.vrng.random() < self.blind_eat_p:
            dur = self.blind_eat_med_s * math.exp(self.vrng.gauss(0.0, 0.8))
            self.blind_until = max(self.blind_until, t + self.down_ms / 1000.0 + min(dur, 2.0))

    def border_frame(self, t):
        """A small captured-board stand-in whose border shows the helmet phases like the live board."""
        rgb = (121, 149, 134)
        sb = self.shield_border
        if sb is not None and sb[0] <= t < sb[2]:
            rgb = (72, 89, 98) if t >= sb[1] else (100, 103, 104)
        a = np.full((48, 48, 3), 110, np.uint8)
        a[:8], a[-8:], a[:, :8], a[:, -8:] = rgb, rgb, rgb, rgb
        return a

    def view(self, t):
        v = super().view(t)
        self.true_view, self.truncated = v, False
        if v is None:
            return None
        if t < self.blind_until:
            return "unexplained_sprite"
        if self.drop_p > 0 and self.vrng.random() < self.drop_p:
            return "length_drop"
        st, pg, items = v
        if self.trunc_p > 0 and len(st.snake) > 4 and self.vrng.random() < self.trunc_p:
            k = self.vrng.randint(2, len(st.snake) - 2)
            st = GameState(st.width, st.height, st.snake[:k], st.food, st.obstacles | frozenset(st.snake[k:]),
                           st.direction, False, timestamp=st.timestamp)
            self.truncated = True
        return st, pg, items


class LiveModelTracker(ModelTracker):
    """Recogniser stand-in. ``continuity`` emulates the body-continuity rebuild: a gap or truncated frame with
    a previous good frame is recognised in full with probability ``continuity_p`` (live shots: ~0.9)."""

    continuity = False
    continuity_p = 0.9

    def observe(self, frame, timestamp=None):
        v = self.game.view(timestamp)
        if self.continuity and self.game.true_view is not None and (
                isinstance(v, str) or self.game.truncated):
            rng = self.__dict__.setdefault("_crng", random.Random(self.game.seed + 202))
            if getattr(self, "_had_good", False) and rng.random() < self.continuity_p:
                v = self.game.true_view
        if not isinstance(v, str):
            self._had_good = v is not None
        if isinstance(v, str):
            self.last_detection = None
            return SimpleNamespace(state=None, reason=v)
        if v is None:
            self.last_detection = None
            return SimpleNamespace(state=None, reason="no board")
        st, pg, items = v
        tv = getattr(self.game, "true_view", None)
        true = tv[0] if tv is not None else st
        self.last_detection = SimpleNamespace(progress=pg, items=items,
                                              rings=[SimpleNamespace(u=float(c[0]), v=float(c[1]))
                                                     for c in true.snake[1:]])
        return SimpleNamespace(state=st, reason="ok")


def run_round_live(make_controller, game: LiveFlowModel, *, seconds=60.0, capture_ms=68.0, hold=0.07,
                   capture_jitter_ms=8.0, recover_s=0.35, hud_delay_s=0.5, border_frames=True, level=1):
    """``run_round`` with the runtime's reaction to a stop (suspend, then a fresh controller whose timing keeps
    tick/latency but loses the tick phase) and a HUD score reading for the controller."""
    from copy import deepcopy
    from arena_bot.dispatch import should_send
    tracker = LiveModelTracker(game)
    ctrl = make_controller(tracker)
    rng = random.Random(game.seed + 7)
    t, keys, stops, blind_keys = 0.05, 0, 0, 0
    resume = -1.0
    scores = []
    while t < seconds and not game.dead:
        game.advance(t)
        if game.dead:
            break
        scores.append((t, game.score))
        hud = [s for ts, s in scores if ts <= t - hud_delay_s]
        ctrl.flow_hud_hint = {"score": hud[-1] if hud else 0, "level": level}
        if t < resume:
            tracker.observe(None, timestamp=t)
        else:
            dec = ctrl.process(game.border_frame(t) if border_frames else None, now=t)
            if dec.stop:
                stops += 1
                resume = t + recover_s
                fresh = make_controller(tracker)
                fresh.flow_planner = ctrl.flow_planner
                fresh.timing = deepcopy(ctrl.timing)
                fresh.timing.reset_tracking()
                for name in ("flow_item_tracker", "flow_score_est"):
                    if hasattr(ctrl, name):
                        setattr(fresh, name, getattr(ctrl, name))
                ctrl = fresh
            elif should_send(ctrl, dec):
                ts = t + 0.003
                game.press(ts, dec.plan.direction, hold)
                ctrl.command_sent(dec.plan.direction, now=ts)
                keys += 1
                if (dec.reason or "").startswith("Blind"):
                    blind_keys += 1
        t += (capture_ms + rng.uniform(-capture_jitter_ms, capture_jitter_ms)) / 1000.0
    tm = ctrl.timing
    out = {"eaten": game.eaten, "dead": game.dead, "t": round(t, 2), "keys": keys, "stops": stops,
           "blind_keys": blind_keys, "score": game.score, "items_taken": list(game.items_taken),
           "items_spawned": list(game.items_spawned), "items_expired": list(game.items_expired)}
    if tm is not None and hasattr(tm, "snapshot"):
        out.update(tm.snapshot())
    return out
