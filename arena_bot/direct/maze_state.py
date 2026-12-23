"""IQOS Maze: the game state from the game's own WebSocket messages, as the planner's ``maze.MazeState``.

The fields below are the ones the page itself reads; value semantics marked "assumed" were not confirmed on a live
game when this was written. Server -> client:

* ``maze:levelPrepared`` {level, totalLevels, levelDuration (ms), lives, maxLives, totalScore, totalPellets,
  levelConfig:{cols, rows, tick_ms}, tunnelRows:[row], walls:["0101..." one string per row, "1" = wall],
  pellets:[{x, y, t:"normal"|"power"|"mystery", p?:power}], player:{x, y, dir}, ghosts:[{id, x, y, released}]}
* ``maze:levelStarted`` {startTime}
* ``maze:tick`` {player:{x, y, dir}, ghosts:[{id, x, y, released, frightened, eaten}], effects:{name: ms left},
  paused, score, totalScore, lives, pelletsEaten, timeRemaining (ms), powerItem?:{power, x, y, expiresIn}|null,
  bonus?:{x, y}}
* ``maze:pelletEaten`` {x, y, type, value}; ``maze:powerSpawned`` {power, x, y, expiresIn}; ``maze:powerExpired``;
  ``maze:powerActivated`` {power, duration, value, effects}; ``maze:bonusSpawned`` {x, y}; ``maze:bonusExpired``;
  ``maze:bonusTaken`` {value}; ``maze:ghostEaten`` {value}; ``maze:shieldConsumed``; ``maze:playerCaught`` {lives};
  ``maze:levelEnded`` {nextLevel?, winner?, gameFinished?, reason?, totalScore?, level?, prizeRedemption?};
  ``levelBlocked`` {message}; ``sessionReplaced`` {message}.

Client -> server (observed only, never sent by the bot): ``changeDirection`` {gameType:"MAZE_GAME", direction,
clientTsMs, ...}; the client drops a key < 70 ms after its last sent key, or the same direction < 100 ms after it.

The view (``maze_state``) is the SAME object the vision recogniser gives the controller (``maze.MazeState``, wrapped
by ``maze_motion.MotionTracker`` in the controller), in the vision vocabulary:

* ``bonuses`` = blue orbs (t "mystery") and the tick's ``bonus`` diamond; ``pellets`` = white dots (t "normal")
  PLUS the bonuses, exactly as vision reports them (iqos_maze.py: ``pellets = white | bonuses``); a power-up cell
  is never in either set (a diamond is never also a dot);
* ``powerups`` = the spawned power item and any static "power" pellet, ``powerup_kinds`` in vision's names
  (shield -> "utility", frenzy -> "flameHunter", triple -> "goldRush"; ``KIND_TO_VISION``);
* ``enemies`` = released, not eaten, not edible flames; ``edible_enemies`` = frightened flames, and every live flame
  while ``freeze`` runs (vision reads every turquoise flame as edible; ``FREEZE_EDIBLE``);
  ``frozen_enemies`` and ``hazards`` stay empty, as in vision;
* ``direction`` = the player's last observed MOVE (vision's heading), the server's ``dir`` only before the first move.

What vision cannot give and the socket does is kept beside the state in ``extras(now)``: exact flame ids, cells,
headings and edible flags, effect timers in ms, the exact power-up kind and its expiry, lives, level clock, score,
the server's dot counter and dots since the last power-up spawn.

Confirmed by the first live capture (2026-12-21, levels 1-3, 1488 ticks; tests/maze_script_live_capture.jsonl.gz):
the parser's dots + orbs equal the tick's ``pelletsLeft`` on every tick, player and visible flames match every tick,
the power item is always at its icon cell and never on a dot. Also learnt: flame x/y are whole cells (the client
tweens between ticks); ``player.dir`` is the actual move; one cell per tick at ``tick_ms`` (170/160/150 ms on
L1/L2/L3), TWO cells per tick while ``speed`` runs; ``pelletEaten`` of a step usually arrives ~10 ms BEFORE its tick
(8 of 448 just after); eaten flames (``eaten`` true, hidden by the client) stay put until they respawn; ``shield`` is
-1 while held; the tick also carries ``tickIndex`` and ``pelletsLeft``; ``maze:ghostEaten`` {ghostId, x, y, value,
ghosts}; ``maze:levelEnded`` {level, score, totalScore, pelletsEaten, totalPellets, lives, reason ("cleared"),
winner, gameFinished, nextLevel, timeSpent}; power names seen: freeze, shield, flameHunter, speed, magnet, triple.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from ..maze import MazeObservation, MazeState
from ..model import Direction

Cell = Tuple[int, int]
DIRECTION = {"up": Direction.UP, "down": Direction.DOWN, "left": Direction.LEFT, "right": Direction.RIGHT}
# server power name -> the vision recogniser's kind (iqos_maze.IQOSMazeTracker._PICKUPS); the client's own aliases:
# frenzy draws as flameHunter, triple as the gold-rush diamond.
KIND_TO_VISION = {"freeze": "freeze", "flameHunter": "flameHunter", "frenzy": "flameHunter", "speed": "speed",
                  "magnet": "magnet", "shield": "utility", "goldRush": "goldRush", "triple": "goldRush"}
UNKNOWN_KIND = "utility"            # a power the client does not know: lowest-value, never chased as a diamond
EDIBLE_EFFECTS = ("flameHunter", "frenzy")


def vision_kind(power) -> str:
    return KIND_TO_VISION.get(str(power or ""), UNKNOWN_KIND)


def _num(v) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _cell(d) -> Optional[Cell]:
    """A whole cell from an {x, y} dict (rounded), or None."""
    if not isinstance(d, dict):
        return None
    x, y = _num(d.get("x")), _num(d.get("y"))
    if x is None or y is None:
        return None
    return int(round(x)), int(round(y))


class GhostTrack:
    """One flame as the server reports it, plus the heading of its last whole-cell move."""
    __slots__ = ("id", "x", "y", "released", "frightened", "eaten", "heading", "moved_at", "steps", "seen_at")

    def __init__(self, gid, x: float, y: float, released: bool, at: float):
        self.id, self.x, self.y = gid, x, y
        self.released, self.frightened, self.eaten = bool(released), False, False
        self.heading: Optional[Direction] = None
        self.moved_at: Optional[float] = None
        self.steps = 0
        self.seen_at = at

    @property
    def live(self) -> bool:
        return self.released and not self.eaten


class MazeDirectState:
    """Socket messages in (``feed``), the planner's MazeState out (``maze_state``)."""

    FREEZE_EDIBLE = True            # vision parity: every live flame is edible while ``freeze`` runs
    CONSUME_AT_PLAYER = True        # a pellet / orb / icon on the player's cell is taken (its event may come late)
    SYNC_TOLERANCE = 1              # pelletsEaten may lead or trail our event count by one message
    SYNC_BAD_TICKS = 2              # ... for at most this many ticks in a row

    def __init__(self, wrap: bool = True):
        self.wrap_default = bool(wrap)
        self.reset()

    def reset(self):
        self.level = 1
        self.total_levels = None
        self.phase = "idle"                 # idle | prepared | running | ended (next level due) | over
        self.cols = self.rows = 0
        self.tick_ms = 160.0                # the client's default before levelPrepared
        self.walls = frozenset()
        self.tunnel_rows: Tuple[int, ...] = ()
        self.pellets: Dict[Cell, Tuple[str, Optional[str]]] = {}
        self.total_pellets = None
        self.player: Optional[Cell] = None
        self.server_dir: Optional[str] = None
        self.heading: Optional[Direction] = None
        self.player_moved_at: Optional[float] = None
        self.ghosts: Dict[object, GhostTrack] = {}
        self.effects: Dict[str, Tuple[float, float]] = {}     # name -> (ms left, at)
        self.power_item: Optional[dict] = None
        self.bonus: Optional[Cell] = None
        self.score = self.total_score = None
        self.lives = self.max_lives = None
        self.time_remaining_ms: Optional[float] = None
        self.time_at: Optional[float] = None
        self.paused = 0
        self.pellets_eaten = None           # the server's counter (tick ``pelletsEaten``)
        self.pellets_left = None            # tick ``pelletsLeft``: dots + orbs still on the board (live capture)
        self.eaten_events = {"normal": 0, "mystery": 0, "power": 0}
        self.dots_since_spawn = 0           # dots (white + blue) eaten since the last power-up spawned
        self.spawns: List[dict] = []        # this level's power-up spawns (kind, cell, at, dots before it)
        self.tick_seq = 0                   # ticks this level
        self.tick_at: Optional[float] = None
        self.tick_gaps: List[float] = []
        self.started_at = None
        self.prepared_at = None
        self.level_duration_s = None
        self.end_msg = None
        self.caught_at: Optional[float] = None
        self.synced = False                 # True from a levelPrepared on; False on a counter mismatch
        self.sync_reason = "no level yet"
        self._sync_off = None               # pelletsEaten - our count, learned at the level's first tick
        self._sync_bad = 0
        self.last_msg_at: Optional[float] = None
        self.messages = 0
        self.unknown_events: Dict[str, int] = {}
        self.game_no = 0                    # levelPrepared with level 1 (or after a game over) starts a game

    # -- input -------------------------------------------------------------------------------------------------
    def feed(self, m: dict, at: float) -> Optional[str]:
        """One server -> client message received at monotonic ``at``. Returns its event name (None if not one)."""
        if not isinstance(m, dict):
            return None
        ev = m.get("event")
        if not isinstance(ev, str):
            return None
        self.messages += 1
        self.last_msg_at = at
        fn = getattr(self, "_on_" + ev.replace("maze:", "m_"), None)
        if fn is not None:
            try:
                fn(m, at)
            except (KeyError, TypeError, ValueError) as exc:       # a malformed message must not stop the bot
                self.synced = False
                self.sync_reason = f"bad {ev}: {type(exc).__name__}"
        elif ev.startswith("maze:"):
            self.unknown_events[ev] = self.unknown_events.get(ev, 0) + 1
        return ev

    def _on_m_levelPrepared(self, m, at):
        lvl = _num(m.get("level"))
        if self.phase in ("over", "idle") or (lvl is not None and int(lvl) == 1):
            keep_wrap = self.wrap_default
            self.reset()
            self.wrap_default = keep_wrap
            self.game_no += 1
        cfg = m.get("levelConfig") or {}
        self.level = int(lvl) if lvl is not None else self.level
        self.total_levels = m.get("totalLevels")
        walls_rows = [str(r) for r in (m.get("walls") or ())]
        self.cols = int(_num(cfg.get("cols")) or (len(walls_rows[0]) if walls_rows else 0))
        self.rows = int(_num(cfg.get("rows")) or len(walls_rows))
        tick = _num(cfg.get("tick_ms"))
        if tick and tick > 0:
            self.tick_ms = tick
        self.walls = frozenset((x, y) for y, row in enumerate(walls_rows) for x, ch in enumerate(row) if ch == "1")
        self.tunnel_rows = tuple(int(r) for r in (m.get("tunnelRows") or ()) if _num(r) is not None)
        self.pellets = {}
        for p in m.get("pellets") or ():
            c = _cell(p)
            if c is not None:
                self.pellets[c] = (str(p.get("t") or "normal"), p.get("p"))
        self.total_pellets = m.get("totalPellets")
        pl = m.get("player") or {}
        self.player = _cell(pl)
        self.server_dir = pl.get("dir")
        self.heading = None
        self.player_moved_at = None
        self.ghosts = {}
        for g in m.get("ghosts") or ():
            x, y = _num(g.get("x")), _num(g.get("y"))
            if x is not None and y is not None:
                self.ghosts[g.get("id")] = GhostTrack(g.get("id"), x, y, bool(g.get("released")), at)
        self.effects, self.power_item, self.bonus = {}, None, None
        self.lives = m.get("lives")
        self.max_lives = m.get("maxLives")
        self.total_score = m.get("totalScore")
        self.score = 0
        dur = _num(m.get("levelDuration"))
        self.level_duration_s = dur / 1000.0 if dur is not None else None
        self.time_remaining_ms, self.time_at = dur, at
        self.pellets_eaten = None
        self.pellets_left = None
        self.eaten_events = {"normal": 0, "mystery": 0, "power": 0}
        self.dots_since_spawn = 0
        self.spawns = []
        self.tick_seq = 0
        self.tick_at = None
        self.tick_gaps = []
        self.started_at = None
        self.prepared_at = at
        self.caught_at = None
        self.end_msg = None
        self.paused = 0
        self._sync_off, self._sync_bad = None, 0
        ok = self.cols > 0 and self.rows > 0 and self.player is not None and len(walls_rows) == self.rows \
            and all(len(r) == self.cols for r in walls_rows) and self.player not in self.walls
        self.synced = ok
        self.sync_reason = "level prepared" if ok else "levelPrepared does not describe a board"
        self.phase = "prepared"

    def _on_m_levelStarted(self, m, at):
        self.started_at = at
        if self.phase == "prepared":
            self.phase = "running"

    def _on_m_tick(self, m, at):
        if self.tick_at is not None:
            gap = at - self.tick_at
            if 0 < gap < 2.0:
                self.tick_gaps = (self.tick_gaps + [gap])[-32:]
        self.tick_seq += 1
        pl = m.get("player") or {}
        c = _cell(pl)
        if c is not None:
            if self.player is not None and c != self.player:
                d = self._step_dir(self.player, c)
                if d is not None:
                    self.heading = d
                self.player_moved_at = at
            self.player = c
            self.server_dir = pl.get("dir", self.server_dir)
        for g in m.get("ghosts") or ():
            self._ghost(g, at)
        eff = m.get("effects")
        if isinstance(eff, dict):
            self.effects = {str(k): (float(v), at) for k, v in eff.items() if _num(v) is not None}
        self.paused = m.get("paused") or 0
        for k, attr in (("score", "score"), ("totalScore", "total_score"), ("lives", "lives")):
            if k in m:
                setattr(self, attr, m[k])
        tr = _num(m.get("timeRemaining"))
        if tr is not None:
            self.time_remaining_ms, self.time_at = tr, at
        if "bonus" in m:
            self.bonus = _cell(m.get("bonus"))
        if "powerItem" in m:
            self._power(m.get("powerItem"), at, spawned=False)
        if "pelletsLeft" in m:
            self.pellets_left = m.get("pelletsLeft")
        if "pelletsEaten" in m or "pelletsLeft" in m:
            self.pellets_eaten = m.get("pelletsEaten", self.pellets_eaten)
            self._check_sync()
        self.tick_at = at
        if self.phase == "prepared":
            self.phase = "running"
        if self.CONSUME_AT_PLAYER:
            self._consume(self.player)

    def _ghost(self, g, at):
        x, y = _num(g.get("x")), _num(g.get("y"))
        if x is None or y is None:
            return
        gid = g.get("id")
        t = self.ghosts.get(gid)
        if t is None:
            t = self.ghosts[gid] = GhostTrack(gid, x, y, bool(g.get("released", True)), at)
        else:
            d = self._step_dir((t.x, t.y), (x, y))
            jump = self._dist((t.x, t.y), (x, y)) > 1.5
            if jump:
                t.heading, t.steps, t.moved_at = None, 0, None         # respawn / eaten -> home
            elif d is not None:
                t.steps = t.steps + 1 if d is t.heading else 1
                t.heading, t.moved_at = d, at
            t.x, t.y = x, y
        t.released = bool(g.get("released", t.released))
        t.frightened = bool(g.get("frightened"))
        t.eaten = bool(g.get("eaten"))
        t.seen_at = at

    def _dist(self, a, b) -> float:
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if self.cols:
            dx = min(dx, abs(self.cols - dx))
        if self.rows:
            dy = min(dy, abs(self.rows - dy))
        return dx + dy

    def _step_dir(self, a, b) -> Optional[Direction]:
        """Direction of a move a -> b (wrap-aware: a tunnel pass is one small step the other way round)."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        if self.cols and abs(dx) > self.cols / 2:
            dx -= math.copysign(self.cols, dx)
        if self.rows and abs(dy) > self.rows / 2:
            dy -= math.copysign(self.rows, dy)
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return None
        if abs(dx) >= abs(dy):
            return Direction.RIGHT if dx > 0 else Direction.LEFT
        return Direction.DOWN if dy > 0 else Direction.UP

    def _power(self, pi, at, spawned):
        if not pi:
            self.power_item = None
            return
        c = _cell(pi)
        if c is None:
            return
        exp = _num(pi.get("expiresIn"))
        old = self.power_item
        same = old is not None and old["cell"] == c and old["power"] == pi.get("power")
        self.power_item = {"power": pi.get("power"), "cell": c,
                           "expires_at": at + exp / 1000.0 if exp is not None else (old or {}).get("expires_at"),
                           "since": old["since"] if same else at}
        if spawned or not same:
            if not same:
                self.spawns.append({"power": pi.get("power"), "cell": c, "at": round(at, 3),
                                    "dots_before": self.dots_since_spawn, "seq": self.tick_seq})
                self.spawns = self.spawns[-64:]
                self.dots_since_spawn = 0

    def _consume(self, c):
        if c is None:
            return
        if c in self.pellets:
            t, _p = self.pellets.pop(c)
            self._count_eat(t)
        if self.bonus == c:
            self.bonus = None
        if self.power_item is not None and self.power_item["cell"] == c:
            self.power_item = None

    def _count_eat(self, t):
        k = t if t in self.eaten_events else "normal"
        self.eaten_events[k] += 1
        if k in ("normal", "mystery"):
            self.dots_since_spawn += 1

    def _check_sync(self):
        """The server's dot counter against ours: a missed pelletEaten (feed gap, mid-level join) means our dot
        set is wrong for the rest of the level. Which pellet types the server counts is assumed unknown: either
        dots + orbs (+ power pellets) or white dots only must keep a constant offset."""
        if not self.synced:
            return
        left = _num(self.pellets_left)
        if left is not None:
            # live capture 2026-12-21 (3 levels, 1488 ticks): pelletsLeft == our white dots + orbs on every tick.
            # The pelletEaten of a step usually comes ~10 ms BEFORE its tick, rarely just after: +-1 for 2 ticks.
            diff = sum(1 for t, _p in self.pellets.values() if t in ("normal", "mystery")) - left
            if diff == 0:
                self._sync_bad = 0
                return
            self._sync_bad += 1
            if abs(diff) > self.SYNC_TOLERANCE or self._sync_bad > self.SYNC_BAD_TICKS:
                self.synced = False
                self.sync_reason = f"dot count mismatch (server {int(left)} left, ours {int(left + diff)})"
            return
        pe = _num(self.pellets_eaten)
        if pe is None:
            return
        ev = self.eaten_events
        ours = (ev["normal"] + ev["mystery"] + ev["power"], ev["normal"] + ev["mystery"], ev["normal"])
        if self._sync_off is None:
            self._sync_off = tuple(pe - o for o in ours)
            return
        ok = any(abs(pe - o - off) <= self.SYNC_TOLERANCE for o, off in zip(ours, self._sync_off))
        exact = any(abs(pe - o - off) < 1e-9 for o, off in zip(ours, self._sync_off))
        if exact or (ok and self._sync_bad < self.SYNC_BAD_TICKS):
            self._sync_bad = 0 if exact else self._sync_bad + 1
            return
        self._sync_bad += 1
        if self._sync_bad > self.SYNC_BAD_TICKS or not ok:
            self.synced = False
            self.sync_reason = f"dot counter mismatch (server {int(pe)}, ours {ours[0]})"

    def _on_m_pelletEaten(self, m, at):
        c = _cell(m)
        if c is None:
            return
        if c in self.pellets:
            t, _p = self.pellets.pop(c)
            self._count_eat(str(m.get("type") or t))

    def _on_m_powerSpawned(self, m, at):
        self._power(m, at, spawned=True)

    def _on_m_powerExpired(self, m, at):
        self.power_item = None

    def _on_m_powerActivated(self, m, at):
        self.power_item = None
        if isinstance(m.get("effects"), dict):
            self.effects = {str(k): (float(v), at) for k, v in m["effects"].items() if _num(v) is not None}

    def _on_m_bonusSpawned(self, m, at):
        self.bonus = _cell(m)

    def _on_m_bonusExpired(self, m, at):
        self.bonus = None

    def _on_m_bonusTaken(self, m, at):
        self.bonus = None

    def _on_m_ghostEaten(self, m, at):
        # live capture: {ghostId, x, y, value, ghosts: [the eaten flame, eaten=true]}; hidden until it respawns
        for g in m.get("ghosts") or ():
            self._ghost(g, at)
        gid = m.get("ghostId")
        if gid in self.ghosts:
            self.ghosts[gid].eaten = True

    def _on_m_playerCaught(self, m, at):
        self.lives = m.get("lives", self.lives)
        self.caught_at = at
        self.heading = None

    def _on_m_levelEnded(self, m, at):
        self.end_msg = dict(m)
        nxt = _num(m.get("nextLevel"))
        if nxt:
            self.level = int(nxt)
            self.phase = "ended"
        else:
            self.phase = "over"
        if "totalScore" in m:
            self.total_score = m["totalScore"]

    def _on_levelBlocked(self, m, at):
        self.phase, self.end_msg = "over", dict(m)

    def _on_sessionReplaced(self, m, at):
        self.phase, self.end_msg = "over", dict(m)

    # -- derived -----------------------------------------------------------------------------------------------
    @property
    def measured_tick_ms(self) -> Optional[float]:
        """Median gap between tick arrivals (this level), or None before 4 gaps."""
        g = sorted(self.tick_gaps)
        return 1000.0 * g[len(g) // 2] if len(g) >= 4 else None

    def time_left_s(self, now: float) -> Optional[float]:
        if self.time_remaining_ms is None or self.time_at is None:
            return None
        run = self.phase == "running" and self.started_at is not None
        return max(0.0, self.time_remaining_ms / 1000.0 - (max(0.0, now - self.time_at) if run else 0.0))

    def effect_left_s(self, name: str, now: float) -> Optional[float]:
        e = self.effects.get(name)
        if e is None:
            return None
        return max(0.0, e[0] / 1000.0 - max(0.0, now - e[1]))

    def ghost_cells(self, t: GhostTrack) -> frozenset:
        """The cells a flame covers: one, or the two it is between when the server sends a fractional position
Walls are never covered."""
        def axis(v, n):
            lo, hi = math.floor(v + 1e-9), math.ceil(v - 1e-9)
            vals = {lo, hi} if hi != lo else {lo}
            return {(int(a) % n) if (n and self.wrap) else int(a) for a in vals}
        cells = {(x, y) for x in axis(t.x, self.cols) for y in axis(t.y, self.rows)}
        cells = {c for c in cells if 0 <= c[0] < self.cols and 0 <= c[1] < self.rows and c not in self.walls}
        if not cells:
            r = (int(round(t.x)), int(round(t.y)))
            cells = {r}
        return frozenset(cells)

    @property
    def wrap(self) -> bool:
        return self.wrap_default or bool(self.tunnel_rows)

    # -- view --------------------------------------------------------------------------------------------------
    def maze_state(self, now: Optional[float] = None) -> Optional[MazeState]:
        """The planner's MazeState (vision vocabulary, see the module docstring); None when there is no board."""
        if self.player is None or not self.cols or not self.rows:
            return None
        now = self.tick_at if now is None else now
        now = time.monotonic() if now is None else now
        live = [g for g in self.ghosts.values() if g.live]
        freeze = "freeze" in self.effects and self.FREEZE_EDIBLE
        edible, lethal = set(), set()
        for g in live:
            (edible if (g.frightened or freeze) else lethal).update(self.ghost_cells(g))
        edible -= lethal                    # a lethal flame overlapping an edible one wins (danger first)
        normal = frozenset(c for c, (t, _p) in self.pellets.items() if t == "normal")
        mystery = frozenset(c for c, (t, _p) in self.pellets.items() if t == "mystery")
        kinds = {}
        for c, (t, p) in self.pellets.items():
            if t == "power":
                kinds[c] = vision_kind(p) if p else "freeze"      # an unlabelled power pellet: vision's default
        if self.power_item:
            kinds[self.power_item["cell"]] = vision_kind(self.power_item["power"])
        bonuses = set(mystery)
        if self.bonus is not None:
            bonuses.add(self.bonus)
        # Dots, orbs and power-up kinds (diamonds included) come only from the server's messages here. A power-up
        # cell is never also reported as a dot or an orb (maze-diamond-miss: vision read a diamond's white facets
        # as a dot on its cell); the player takes everything on that cell anyway.
        icon_cells = frozenset(kinds)
        normal = normal - icon_cells
        bonuses -= icon_cells
        pl = self.player
        if self.CONSUME_AT_PLAYER:
            normal = normal - {pl}
            bonuses.discard(pl)
            kinds.pop(pl, None)
        heading = self.heading or DIRECTION.get(self.server_dir or "", Direction.RIGHT)
        # vision parity (iqos_maze.py ~1781: ``pellets = white dots | bonuses``): the orbs are in BOTH sets
        pellets = frozenset(normal) | frozenset(bonuses)
        return MazeState(width=self.cols, height=self.rows, player=pl, pellets=pellets, walls=self.walls,
                         enemies=frozenset(lethal), direction=heading, wrap=self.wrap, timestamp=now,
                         bonuses=frozenset(bonuses), powerups=frozenset(kinds),
                         frozen_enemies=frozenset(), hazards=frozenset(), edible_enemies=frozenset(edible),
                         powerup_kinds=frozenset(kinds.items()), control_lag_ticks=1)

    def extras(self, now: float) -> dict:
        """What the socket knows beyond the vision state (for logs, the status line and future planner hooks)."""
        flames = []
        for g in self.ghosts.values():
            flames.append({"id": g.id, "x": g.x, "y": g.y, "cells": sorted(self.ghost_cells(g)),
                           "heading": g.heading.value if g.heading else None, "released": g.released,
                           "frightened": g.frightened, "eaten": g.eaten})
        pi = self.power_item
        return {
            "level": self.level, "total_levels": self.total_levels, "phase": self.phase,
            "lives": self.lives, "max_lives": self.max_lives, "score": self.score, "total_score": self.total_score,
            "time_left_s": self.time_left_s(now), "tick_ms": self.tick_ms, "measured_tick_ms": self.measured_tick_ms,
            "effects": {k: self.effect_left_s(k, now) for k in self.effects},
            "power": None if pi is None else {
                "kind": pi["power"], "vision_kind": vision_kind(pi["power"]), "cell": pi["cell"],
                "left_s": None if pi.get("expires_at") is None else max(0.0, pi["expires_at"] - now)},
            "flames": flames, "pellets_eaten": self.pellets_eaten, "dots_since_spawn": self.dots_since_spawn,
            "dots_left": sum(1 for t, _p in self.pellets.values() if t in ("normal", "mystery")),
            "synced": self.synced, "sync_reason": self.sync_reason, "paused": self.paused,
            "server_dir": self.server_dir,
        }


class ScriptMazeTracker:
    """The recogniser slot of ``controller.Controller`` fed from the socket instead of a frame.

    ``observe(frame, timestamp)`` ignores ``frame`` (the script loop passes a token) and returns the socket state
    as ``MazeObservation``; the controller wraps this object in ``maze_motion.MotionTracker`` exactly as it wraps
    the vision recogniser (``motion_tracking=True``), so the planner receives the same state class. ``reset()``
    (the controller calls it on a new layout) never clears the socket state."""

    last_geometry = None                # no pixels: hud.board_geometry() -> None

    def __init__(self, state: MazeDirectState):
        self.state = state
        self.resets = 0
        self.observed = 0

    def reset(self):
        self.resets += 1

    @property
    def player_position(self):
        p = self.state.player
        return (float(p[0]), float(p[1])) if p is not None else None

    def observe(self, frame=None, timestamp=None) -> MazeObservation:
        st = self.state
        if not st.synced:
            return MazeObservation(None, "Script feed not in sync: " + st.sync_reason)
        if st.phase not in ("prepared", "running"):
            return MazeObservation(None, f"Script: no level running ({st.phase})")
        s = st.maze_state(timestamp)
        if s is None:
            return MazeObservation(None, "Script: no board yet")
        self.observed += 1
        return MazeObservation(s, "script")
