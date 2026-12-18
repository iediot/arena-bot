"""IQOS Maze: the game state from the game's own WebSocket messages, as the planner's ``maze.MazeState``.

Schema source: (pretty-printed line numbers
 section 3). Server -> client:

* ``maze:levelPrepared`` {level, totalLevels, levelDuration, lives, maxLives, totalScore, totalPellets,
  levelConfig:{cols, rows, tick_ms}, tunnelRows:[row], walls:["0101..." per row], pellets:[{x,y,t:"normal|power|
  mystery",p?:power}], player:{x,y,dir}, ghosts:[{id,x,y,released}]}
* ``maze:levelStarted`` {startTime}
* ``maze:tick`` {player:{x,y,dir}, ghosts:[{id,x,y,released,frightened,eaten}], effects:{name: remaining ms},
  paused, score, totalScore, lives, pelletsEaten, timeRemaining, powerItem?:{power,x,y,expiresIn}|null, bonus?:{x,y}}
* ``maze:pelletEaten`` {x,y,type,value}; ``maze:powerSpawned`` {power,x,y,expiresIn}; ``maze:powerExpired``;
  ``maze:powerActivated`` {power,duration,value,effects}; ``maze:bonusSpawned`` {x,y}; ``maze:bonusExpired``;
  ``maze:bonusTaken`` {value}; ``maze:ghostEaten`` {value}; ``maze:shieldConsumed``; ``maze:playerCaught`` {lives};
  ``maze:levelEnded`` {nextLevel?, ...}; ``levelBlocked`` {message}; ``sessionReplaced``.

Client -> server (observed only): ``changeDirection`` {gameType:"MAZE_GAME", direction, clientTsMs, pointerType,
eventType}; the client drops a key < 70 ms after its last sent one, or the same direction < 100 ms after it.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from ..maze import MazeState
from ..model import Direction

Cell = Tuple[int, int]
DIRECTION = {"up": Direction.UP, "down": Direction.DOWN, "left": Direction.LEFT, "right": Direction.RIGHT}
FREEZE_POWERS = frozenset({"freeze"})


class MazeDirectState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.level = 1
        self.total_levels = None
        self.phase = "idle"
        self.cols = self.rows = 0
        self.tick_ms = 160                  # client default before levelPrepared
        self.walls = frozenset()
        self.tunnel_rows: Tuple[int, ...] = ()
        self.pellets: Dict[Cell, Tuple[str, Optional[str]]] = {}
        self.player: Optional[Cell] = None
        self.direction: Optional[str] = None
        self.ghosts: Dict[object, dict] = {}
        self.effects: Dict[str, float] = {}
        self.power_item: Optional[dict] = None
        self.bonus: Optional[Cell] = None
        self.score = self.total_score = None
        self.lives = None
        self.time_remaining = None
        self.paused = 0
        self.tick_at = None
        self.started_at = None
        self.level_duration_s = None
        self.end_msg = None

    def feed(self, m: dict, at: float) -> Optional[str]:
        if not isinstance(m, dict):
            return None
        ev = m.get("event")
        if not isinstance(ev, str):
            return None
        fn = getattr(self, "_on_" + ev.replace("maze:", "m_"), None)
        if fn is not None:
            fn(m, at)
        return ev

    def _on_m_levelPrepared(self, m, at):
        if self.phase == "over":
            self.reset()
        cfg = m.get("levelConfig") or {}
        self.level = int(m.get("level") or self.level)
        self.total_levels = m.get("totalLevels")
        self.cols, self.rows = int(cfg.get("cols") or 0), int(cfg.get("rows") or 0)
        if cfg.get("tick_ms"):
            self.tick_ms = int(cfg["tick_ms"])
        self.walls = frozenset((x, y) for y, row in enumerate(m.get("walls") or ())
                               for x, ch in enumerate(str(row)) if ch == "1")
        self.tunnel_rows = tuple(m.get("tunnelRows") or ())
        self.pellets = {(int(p["x"]), int(p["y"])): (p.get("t", "normal"), p.get("p"))
                        for p in m.get("pellets") or () if "x" in p and "y" in p}
        pl = m.get("player") or {}
        self.player = (int(pl["x"]), int(pl["y"])) if "x" in pl else None
        self.direction = pl.get("dir")
        self.ghosts = {g.get("id"): dict(g, frightened=False, eaten=False) for g in m.get("ghosts") or ()}
        self.effects, self.power_item, self.bonus = {}, None, None
        self.lives = m.get("lives")
        self.total_score = m.get("totalScore")
        self.level_duration_s = (m["levelDuration"] / 1000.0) if isinstance(m.get("levelDuration"), (int, float)) \
            else None
        self.started_at = None
        self.phase = "prepared"

    def _on_m_levelStarted(self, m, at):
        self.started_at = at
        self.phase = "running"

    def _on_m_tick(self, m, at):
        pl = m.get("player") or {}
        if "x" in pl:
            self.player = (int(pl["x"]), int(pl["y"]))
            self.direction = pl.get("dir", self.direction)
        for g in m.get("ghosts") or ():
            self.ghosts[g.get("id")] = dict(g)
        self.effects = {k: float(v) for k, v in (m.get("effects") or {}).items() if isinstance(v, (int, float))}
        self.paused = m.get("paused") or 0
        for k in ("score", "totalScore", "lives", "timeRemaining"):
            if k in m:
                setattr(self, {"totalScore": "total_score", "timeRemaining": "time_remaining"}.get(k, k), m[k])
        b = m.get("bonus")
        self.bonus = (int(b["x"]), int(b["y"])) if isinstance(b, dict) and "x" in b else None
        if "powerItem" in m:
            self._power(m.get("powerItem"), at)
        self.tick_at = at
        if self.phase == "prepared":
            self.phase = "running"

    def _power(self, pi, at):
        if not pi:
            self.power_item = None
            return
        exp = pi.get("expiresIn")
        self.power_item = {"power": pi.get("power"), "cell": (int(pi["x"]), int(pi["y"])),
                           "expires_at": at + exp / 1000.0 if isinstance(exp, (int, float)) else None}

    def _on_m_pelletEaten(self, m, at):
        self.pellets.pop((int(m["x"]), int(m["y"])), None) if "x" in m else None

    def _on_m_powerSpawned(self, m, at):
        self._power(m, at)

    def _on_m_powerExpired(self, m, at):
        self.power_item = None

    def _on_m_powerActivated(self, m, at):
        self.power_item = None
        if isinstance(m.get("effects"), dict):
            self.effects = {k: float(v) for k, v in m["effects"].items() if isinstance(v, (int, float))}

    def _on_m_bonusSpawned(self, m, at):
        self.bonus = (int(m["x"]), int(m["y"]))

    def _on_m_bonusExpired(self, m, at):
        self.bonus = None

    def _on_m_bonusTaken(self, m, at):
        self.bonus = None

    def _on_m_playerCaught(self, m, at):
        self.lives = m.get("lives", self.lives)

    def _on_m_levelEnded(self, m, at):
        self.end_msg = dict(m)
        if m.get("nextLevel"):
            self.level = int(m["nextLevel"])
            self.phase = "ended"
        else:
            self.phase = "over"

    def _on_levelBlocked(self, m, at):
        self.phase, self.end_msg = "over", dict(m)

    def _on_sessionReplaced(self, m, at):
        self.phase, self.end_msg = "over", dict(m)

    # -- view --------------------------------------------------------------------------------------------------
    def maze_state(self, now: float) -> Optional[MazeState]:
        """The planner's MazeState, exact. Fires: released and not eaten. Frightened ones are edible; during the
        freeze effect every fire is drawn turquoise but edibility is server-side, so they are ``frozen_enemies``
        (contact blocked), as the vision path treats them."""
        if self.player is None or not self.cols:
            return None
        live = [g for g in self.ghosts.values() if g.get("released") and not g.get("eaten") and "x" in g]
        cells = lambda gs: frozenset((int(g["x"]), int(g["y"])) for g in gs)
        freeze = "freeze" in self.effects
        edible = cells(g for g in live if g.get("frightened") and not freeze)
        frozen = cells(live) if freeze else frozenset()
        enemies = frozenset() if freeze else cells(g for g in live if not g.get("frightened"))
        normal = frozenset(c for c, (t, _) in self.pellets.items() if t == "normal")
        power_cells = {c for c, (t, _) in self.pellets.items() if t == "power"}
        mystery = frozenset(c for c, (t, _) in self.pellets.items() if t == "mystery")
        kinds = set()
        for c, (t, p) in self.pellets.items():
            if t == "power":
                kinds.add((c, "freeze" if p in FREEZE_POWERS else "utility"))
        if self.power_item:
            c = self.power_item["cell"]
            power_cells.add(c)
            kinds.add((c, "freeze" if self.power_item["power"] in FREEZE_POWERS else "utility"))
        bonuses = mystery | ({self.bonus} if self.bonus else frozenset())
        return MazeState(width=self.cols, height=self.rows, player=self.player, pellets=normal, walls=self.walls,
                         enemies=enemies, direction=DIRECTION.get(self.direction or "", Direction.RIGHT),
                         wrap=bool(self.tunnel_rows), timestamp=now, bonuses=frozenset(bonuses),
                         powerups=frozenset(power_cells), frozen_enemies=frozen, edible_enemies=edible,
                         powerup_kinds=frozenset(kinds), control_lag_ticks=1)
