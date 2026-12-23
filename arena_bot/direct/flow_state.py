"""IQOS Flow (snake): the game state rebuilt from the game's own WebSocket messages (script mode).

Schema source: the public client chunk (
module 70159; pretty-printed line numbers refer to, section 2). Every message is JSON with an ``event`` field. Server -> client:

* ``levelPrepared`` {food:{x,y}, snake:[{x,y},...] head first, obstacles:[{x,y}], levelDuration (ms)}
* ``levelStarted`` {}                     the client starts its 1 s HUD countdown from levelDuration here
* ``gameTick`` {snake, direction:"up|down|left|right", activeEffects:{name: remaining ms}, serverTs (ms), tickMs}
  fix1 (live 2026-12-17): the server sends {snake, direction, food, activeEffects, score, totalScore,
  timeRemaining (ms of level clock), session}; no tickMs / serverTs: the tick period is the timeRemaining step
* ``foodEaten`` {snake (grown), food:{x,y} (new), totalScore, superFood?:{x,y,type}}  one powerup at a time,
  spawned only together with a food respawn (and repeated on every later foodEaten while it is up).
  fix1: superFood also carries weight, category, maxPerGame, description and ``duration``: the *effect* length
  (5000 ms shield / speedBoost / slowDown, 0.5 = the 50 % cut for shrink, null for points), not its board life
  (8.0 s for every kind, live: 4 of 4 untaken items, the vision tracker's ITEM_LIFETIME_V14_S)
* ``superFoodEaten`` {superFood:{type, duration}, snake, totalScore, comboSlots:[t|null, t|null, t|null]}
* ``superFoodExpired`` {snake}
* ``levelEnded`` {totalScore, direction, nextLevel?, winner (1 = all levels cleared), prizeRedemption?}
  nextLevel present: the level was survived; absent: the round is over (a death unless winner === 1)
* ``pong`` {clientTs}, ``sessionReplaced`` {message}

Client -> server (observed only, never sent by the bot): ``prepareLevel``, ``startLevel``, ``changeDirection``
{direction}, ``ping``.

Pure: ``FlowDirectState.feed(msg, at)`` with ``at`` = the local monotonic receive time in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..model import Direction, GameState

Cell = Tuple[int, int]

COLS, ROWS = 21, 14                  # client: canvas 21 * x by 14 * x; wallWarning and playout bounds 21 x 14
ITEM_LIFE_S = 8.0                    # fix1: measured live (spawn -> superFoodExpired 8.0 s, 4 of 4), = vision's
                                     # flow_items.ITEM_LIFETIME_V14_S (the tutorial's "10 secunde" is not the server's)
DEFAULT_TICK_MS = 150                # client fallback (playout: ``this.lastTickMs || 150``)
# server superFood.type -> the planner's kind names (flow_simple.POWERUP_KINDS / OBSTACLE_KINDS)
KIND = {"speedBoost": "speed", "triplePoints": "triple", "extra50Points": "extra50", "extra10Points": "extra10",
        "shield": "shield", "slowDown": "freeze", "shrink": "shrink"}
DIR_LETTER = {"up": "u", "down": "d", "left": "l", "right": "r"}
LETTER_DIR = {v: k for k, v in DIR_LETTER.items()}
DIRECTION = {"up": Direction.UP, "down": Direction.DOWN, "left": Direction.LEFT, "right": Direction.RIGHT}
# The client ignores any lifetime on a spawn; if the server sends one, the first of these wins (ms if > 100).
# fix1: not "duration": the server's superFood.duration is the effect length (shrink 0.5 read as a 0.5 s life hid
# the scissors from the planner 0.5 s after each spawn; shield / speed 5000 cut their life to 5 s)
EXPIRY_FIELDS = ("expiresIn", "expiresInMs", "ttl", "ttlMs", "lifetime")
TICK_MS_RANGE = (40, 400)            # a timeRemaining step outside this is a gap (lag, pause), not the tick period


def _cell(o) -> Optional[Cell]:
    if isinstance(o, dict) and "x" in o and "y" in o:
        try:
            return int(o["x"]), int(o["y"])
        except (TypeError, ValueError):
            return None
    if isinstance(o, (list, tuple)) and len(o) == 2:
        return int(o[0]), int(o[1])
    return None


def _int(v) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _cells(seq) -> Tuple[Cell, ...]:
    out = []
    for o in seq or ():
        c = _cell(o)
        if c is not None:
            out.append(c)
    return tuple(out)


def moved_direction(head: Cell, neck: Cell) -> Optional[str]:
    """The client's Zt(): the step from neck to head; a jump of more than one cell (wrap) counts the other way."""
    dx, dy = head[0] - neck[0], head[1] - neck[1]

    def sgn(v):
        s = (v > 0) - (v < 0)
        return -s if abs(v) > 1 else s
    sx, sy = sgn(dx), sgn(dy)
    return "right" if sx == 1 else "left" if sx == -1 else "down" if sy == 1 else "up" if sy == -1 else None


def _one_step(a: Cell, b: Cell) -> bool:
    """a is one move from b (a wrap with the helmet included)."""
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dy == 0 and dx in (1, COLS - 1)) or (dx == 0 and dy in (1, ROWS - 1))


@dataclass
class FlowItem:
    cell: Cell
    kind: str                     # planner kind ("triple", "extra50", ...), "unknown" for a new server type
    raw: str                      # server type
    spawned_at: float
    expires_at: float
    exact_expiry: bool            # the spawn carried a lifetime (else ITEM_LIFE_S or the learned lifetime)


class FlowDirectState:
    """Reducer over the Flow message stream (one round; a new round resets on ``levelPrepared`` after the end)."""

    # v19.12: the server sends foodEaten / superFoodEaten about 3 ms
    # *before* the gameTick of the same step, already carrying the moved snake. v19.11 took that snake but kept
    # ``tick_index`` / ``direction`` / ``moved`` at the previous tick, so a key decided on the event was stamped one
    # tick early (measured "late", which taught the key lead 1) and a queued key the step had already carried out was
    # replayed as a forced move. On: an event snake exactly one step past the last one (its neck is the old head) *is*
    # that step: tick_index, moved and direction advance with it (``ahead``), and the gameTick that then confirms the
    # same head does not advance again (``ahead_confirmed``). Off: v19.11.
    STEP_AHEAD_V1912 = True
    # v19.13 (harness seeds 120, 142, 143, 185): a one-cell event snake (a shrink eaten at length 1 or 2) has no neck,
    # so the step was not recognised: a key decided on the event was stamped one tick early, the gameTick then
    # decided again with that key "in flight" and chained a second key 1 ms behind it (both lost: wall at the level
    # start). On: a one-cell snake one step from the current head is that step too.
    STEP_AHEAD_SHORT_V1913 = True
    # v19.13: the restart verdict as soon as the round's
    # first triple SPAWNS (``foodEaten.superFood.type == triplePoints``) instead of when it is eaten: s0 can only grow by
    # the foods eaten on the way (no other item can spawn while the triple is up, so the combo state is final). Abandon
    # when even s0 + RESTART_SPAWN_MARGIN projects below the threshold; keep when s0 already projects to it; in between
    # wait for the pickup (the v19.11 rule). Off: decided at the pickup only.
    RESTART_AT_SPAWN_V1913 = True
    RESTART_SPAWN_MARGIN = 2            # points (foods) the snake may still eat before it reaches the triple
    # v19.13: ``superFoodCounts`` counts SPAWNS per kind this game and the server caps them
    # (triplePoints 10, slowDown 3). With 10 triples spawned and none on the board no triple can come: the end-game
    # (T10) state, even when one was missed. Off: T10 = 10 triples eaten.
    T10_SPAWNS_V1913 = True
    TRIPLE_CAP = 10
    SLOWDOWN_CAP = 3

    def __init__(self):
        self.item_lives: List[float] = []       # observed spawn -> superFoodExpired lifetimes (s), kept across rounds
        self.ahead_events = 0                   # v19.12: event snakes taken as the next step (diagnostics)
        self.round_no = 0
        self._out_level: Optional[int] = None   # v19.11: level of the page's last outgoing prepareLevel/startLevel
        self.reset_round()

    # -- state ------------------------------------------------------------------------------------------------
    def reset_round(self):
        self.level = 1
        self.phase = "idle"                     # idle prepared running ended over
        self.winner = None
        self.end_msg: Optional[dict] = None
        self.total_score: Optional[int] = None
        self.combo_slots: Tuple[Optional[str], ...] = (None, None, None)
        self.eaten: Dict[str, int] = {}         # server type -> count this round (triplePoints: the 10-triple cap)
        self.levels_cleared = 0
        # v19.11 restart gate (Controller.RESTART_GATE_V1910 in script mode, see restart_verdict)
        self.round_no += 1
        self.from_start: Optional[bool] = None  # the round was seen from its level 1 start (None: not settled yet)
        self.t1: Optional[Tuple[float, Optional[int], str]] = None   # (at, s0, combo) at the first triple pickup
        self.t1_spawn: Optional[Tuple[float, Optional[int], str]] = None   # v19.13: (at, s0, combo) when it spawned
        self.spawn_counts: Dict[str, int] = {}  # v19.13: the server's superFoodCounts (spawns per type this game)
        self.dead_t: Optional[float] = None     # the combo died before any triple
        self._reset_level()

    def _reset_level(self):
        self.snake: Tuple[Cell, ...] = ()
        self.direction: Optional[str] = None
        self.moved: Optional[str] = None
        self.tick_ms = DEFAULT_TICK_MS
        self.tick_index = 0
        self.tick_at: Optional[float] = None
        self.server_ts: Optional[float] = None
        self.food: Optional[Cell] = None
        self.item: Optional[FlowItem] = None
        self.obstacles = frozenset()
        self.effects: Dict[str, float] = {}
        self.level_duration_s: Optional[float] = None
        self.started_at: Optional[float] = None
        self.time_left: Optional[Tuple[float, float]] = None   # fix1: (gameTick.timeRemaining s, receive time)
        self._tr_ms: Optional[float] = None                     # the last tick's timeRemaining (ms)
        self.last_sent: Optional[Tuple[str, float]] = None
        self.tick_gaps: List[float] = []
        self.ahead = False                      # v19.12: the snake is one step past the last gameTick (an event's)
        self.ahead_confirmed = False            # v19.12: the last gameTick confirmed such a step (no new tick index)

    def item_life_s(self) -> float:
        """Powerup lifetime: the shortest observed one once an expiry was seen, else the tutorial's 10 s."""
        return min(self.item_lives) if self.item_lives else ITEM_LIFE_S

    # -- reducer ----------------------------------------------------------------------------------------------
    def feed(self, msg: dict, at: float, outgoing: bool = False) -> Optional[str]:
        """Apply one message. Returns its event (or, outgoing, its type); None for an unusable message."""
        if not isinstance(msg, dict):
            return None
        if outgoing:
            kind = msg.get("type")
            if kind == "changeDirection" and msg.get("direction") in DIR_LETTER:
                self.last_sent = (DIR_LETTER[msg["direction"]], at)
            elif kind in ("prepareLevel", "startLevel") and _int(msg.get("level")) is not None:
                self._out_level = _int(msg.get("level"))
                if (kind == "startLevel" and self.from_start is None and self.phase == "prepared"
                        and self._out_level == 1 and not self.total_score):
                    self.from_start = True          # the page starts level 1 now: nothing of the round was missed
            return kind
        ev = msg.get("event")
        fn = getattr(self, "_on_" + str(ev), None)
        if fn is not None:
            fn(msg, at)
        return ev

    def _on_levelPrepared(self, m, at):
        fresh = self.phase in ("idle", "over")      # the first level of a round this state sees
        seen_end = self.phase == "over" and (self.end_msg or {}).get("event") == "levelEnded"
        if self.phase == "over":
            self.reset_round()
        if fresh:
            self.from_start = self._round_from_start(m, seen_end)
        self._out_level = None
        self._reset_level()
        if isinstance(m.get("level"), int):
            self.level = m["level"]
        self.snake = _cells(m.get("snake"))
        self.food = _cell(m.get("food"))
        self.obstacles = frozenset(_cells(m.get("obstacles")))
        if isinstance(m.get("levelDuration"), (int, float)):
            self.level_duration_s = m["levelDuration"] / 1000.0
        if m.get("direction") in DIR_LETTER:
            self.direction = DIR_LETTER[m["direction"]]
        elif len(self.snake) > 1:
            self.direction = DIR_LETTER.get(moved_direction(self.snake[0], self.snake[1]) or "")
        if isinstance(m.get("totalScore"), (int, float)):
            self.total_score = int(m["totalScore"])
        self._take_item(m.get("superFood"), at)
        self.phase = "prepared"

    def _round_from_start(self, m, seen_end: bool) -> Optional[bool]:
        """v19.11: is this levelPrepared the round's level 1 start? True on the server's or the page's level 1, or
        right after a round end this state saw (a new game starts at level 1); False on a later level or a score
        already made; None (unknown: an outgoing startLevel 1 may still settle it) for a replayed mid-round join."""
        score = m.get("totalScore")
        if isinstance(score, (int, float)) and not isinstance(score, bool) and score > 0:
            return False
        lv = _int(m.get("level"))
        if lv is None:
            lv = self._out_level
        if lv is not None:
            return lv == 1
        return True if seen_end else None

    def _on_levelStarted(self, m, at):
        self.started_at = at
        self.phase = "running"
        if self.from_start is None:
            self.from_start = False                 # the level runs and its start was never confirmed: joined late

    def _on_gameTick(self, m, at):
        cells = _cells(m.get("snake"))
        if not cells and not self.snake:
            return                                  # nothing to stand on yet (no levelPrepared seen)
        # v19.12: the step an event already brought (same head): not a new tick index
        confirm = bool(self.ahead and (not cells or (self.snake and cells[0] == self.snake[0])))
        self.ahead = False
        self.ahead_confirmed = confirm
        if cells:
            if len(cells) > 1:
                self.moved = DIR_LETTER.get(moved_direction(cells[0], cells[1]) or "", self.moved)
            self.snake = cells
        if m.get("direction") in DIR_LETTER:
            self.direction = DIR_LETTER[m["direction"]]
        tr = m.get("timeRemaining")
        if isinstance(tr, (int, float)) and not isinstance(tr, bool):
            if not (isinstance(m.get("tickMs"), (int, float)) and m["tickMs"] > 0) and self._tr_ms is not None:
                step = self._tr_ms - tr             # fix1: the server's own tick period (speedBoost included)
                if TICK_MS_RANGE[0] <= step <= TICK_MS_RANGE[1]:
                    self.tick_ms = int(round(step))
            self._tr_ms = float(tr)
            self.time_left = (max(0.0, tr / 1000.0), at)
        if isinstance(m.get("tickMs"), (int, float)) and m["tickMs"] > 0:
            self.tick_ms = int(m["tickMs"])
        if isinstance(m.get("serverTs"), (int, float)):
            self.server_ts = float(m["serverTs"])
        eff = m.get("activeEffects")
        if isinstance(eff, dict):
            self.effects = {k: float(v) for k, v in eff.items() if isinstance(v, (int, float)) and v > 0}
        if self.tick_at is not None:
            self.tick_gaps.append(at - self.tick_at)
            del self.tick_gaps[:-64]
        self.tick_at = at
        if not confirm:
            self.tick_index += 1
        if self.phase in ("prepared", "idle"):
            self.phase = "running"
            if self.started_at is None:
                self.started_at = at
            if self.from_start is None:
                self.from_start = False
        # not in the current client's use, but taken if the server ever puts them on a tick
        if m.get("food"):
            self.food = _cell(m["food"]) or self.food
        if "superFood" in m:
            if m["superFood"]:
                self._take_item(m["superFood"], at)
            else:
                self.item = None

    def _event_snake(self, cells: Tuple[Cell, ...]) -> None:
        """An event's snake. v19.12 (STEP_AHEAD_V1912): one step past the current one (the event came before that
        step's gameTick) advances the step state with it."""
        if not cells:
            return
        short = bool(self.STEP_AHEAD_SHORT_V1913 and len(cells) == 1 and self.snake
                     and _one_step(cells[0], self.snake[0]))
        if (self.STEP_AHEAD_V1912 and self.phase == "running" and self.snake and cells[0] != self.snake[0]
                and (short or (len(cells) > 1 and cells[1] == self.snake[0]))):
            mv = DIR_LETTER.get(moved_direction(cells[0], self.snake[0]) or "")
            if mv is not None:
                self.moved = mv
                self.direction = mv                 # gameTick.direction is the direction of the step just made
                self.tick_index += 1
                self.ahead = True
                self.ahead_events += 1
        self.snake = cells

    def _on_foodEaten(self, m, at):
        self._event_snake(_cells(m.get("snake")))
        self.food = _cell(m.get("food"))
        if isinstance(m.get("totalScore"), (int, float)):
            self.total_score = int(m["totalScore"])
        self.eaten["food"] = self.eaten.get("food", 0) + 1
        self._take_counts(m.get("superFoodCounts"))
        if m.get("superFood"):
            self._take_item(m["superFood"], at)

    def _take_counts(self, sc) -> None:
        """v19.13: the server's spawn counts (never lower than what this state already saw)."""
        if not isinstance(sc, dict):
            return
        for k, v in sc.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.spawn_counts[str(k)] = max(self.spawn_counts.get(str(k), 0), int(v))

    def _take_item(self, sf, at):
        if not isinstance(sf, dict):
            return
        c = _cell(sf)
        raw = str(sf.get("type", ""))
        if c is None or not raw:
            return
        same = self.item is not None and self.item.cell == c and self.item.raw == raw
        life, exact = None, False
        for k in EXPIRY_FIELDS:
            v = sf.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                life, exact = (v / 1000.0 if v > 100 else float(v)), True
                break
        if life is None and isinstance(sf.get("expiresAt"), (int, float)) and self.server_ts is not None:
            life, exact = max(0.0, (sf["expiresAt"] - self.server_ts) / 1000.0), True
        if same and not exact:
            return                                  # a repeat of the same spawn keeps its first timestamp
        spawned = self.item.spawned_at if same else at
        if life is None:
            life = self.item_life_s()
        self.item = FlowItem(c, KIND.get(raw, "unknown"), raw, spawned, at + life if exact else spawned + life, exact)
        if (not same and raw == "triplePoints" and self.t1 is None and self.t1_spawn is None
                and not self.eaten.get("triplePoints")):
            # v19.13: the round's first triple is on the board: s0 now (the score after the meal that spawned it)
            s0 = self.total_score if self.total_score is not None else (0 if self.from_start else None)
            self.t1_spawn = (at, s0, self.t1_combo())

    def _on_superFoodEaten(self, m, at):
        self._event_snake(_cells(m.get("snake")))
        sf = m.get("superFood") or {}
        t = sf.get("type")
        if t == "triplePoints" and self.t1 is None and not self.eaten.get("triplePoints"):
            # v19.11: T1, the round's first triple. s0 = the server score just before it (the x3 applies to it); the
            # combo from the server's slots as they were before this pickup (a triple never enters a slot)
            s0 = self.total_score if self.total_score is not None else (0 if self.from_start else None)
            self.t1 = (at, s0, self.t1_combo())
        if t:
            self.eaten[t] = self.eaten.get(t, 0) + 1
        if t in ("slowDown", "shield", "speedBoost") and isinstance(sf.get("duration"), (int, float)):
            self.effects[t] = float(sf["duration"])
        if isinstance(m.get("totalScore"), (int, float)):
            self.total_score = int(m["totalScore"])
        slots = m.get("comboSlots")
        if isinstance(slots, list):
            self.combo_slots = tuple(slots)
        if self.t1 is None and self.dead_t is None and not self.triples_eaten and self.combo_state() == "dead":
            self.dead_t = at                        # v19.11: an extra10 among the first extras, before any triple
        self.item = None

    def _on_superFoodExpired(self, m, at):
        if self.item is not None and not self.item.exact_expiry:
            life = at - self.item.spawned_at
            if 2.0 <= life <= 30.0:
                self.item_lives.append(life)
                del self.item_lives[:-16]
        self.item = None
        self._event_snake(_cells(m.get("snake")))

    def _on_levelEnded(self, m, at):
        if isinstance(m.get("totalScore"), (int, float)):
            self.total_score = int(m["totalScore"])
        if m.get("direction") in DIR_LETTER:
            self.direction = DIR_LETTER[m["direction"]]
        self.end_msg = dict(m)
        nxt = m.get("nextLevel")
        if nxt:
            self.levels_cleared = max(self.levels_cleared, self.level)
            self.level = int(nxt)
            self.phase = "ended"
        else:
            self.winner = m.get("winner")
            if self.winner == 1:
                self.levels_cleared = max(self.levels_cleared, self.level)
            self.phase = "over"

    def _on_sessionReplaced(self, m, at):
        self.phase = "over"
        self.end_msg = dict(m)

    # -- views ------------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.phase == "running" and bool(self.snake) and self.direction is not None

    @property
    def died(self) -> bool:
        return self.phase == "over" and self.winner != 1 and (self.end_msg or {}).get("event") == "levelEnded"

    @property
    def won(self) -> bool:
        return self.phase == "over" and self.winner == 1

    @property
    def triples_eaten(self) -> int:
        return self.eaten.get("triplePoints", 0)

    @property
    def triples_spawned(self) -> int:
        """v19.13: the server's spawn count of triples this game (superFoodCounts)."""
        return self.spawn_counts.get("triplePoints", 0)

    def triple_on_board(self) -> bool:
        return self.item is not None and self.item.raw == "triplePoints"

    @property
    def t10(self) -> bool:
        """The round's triples are spent: 10 eaten, or (T10_SPAWNS_V1913) 10 spawned and none left on the board."""
        if self.triples_eaten >= self.TRIPLE_CAP:
            return True
        return bool(self.T10_SPAWNS_V1913 and self.triples_spawned >= self.TRIPLE_CAP and not self.triple_on_board())

    @property
    def slowdowns_left(self) -> int:
        """v19.13: snowflakes the server can still spawn this game (cap 3)."""
        return max(0, self.SLOWDOWN_CAP - self.spawn_counts.get("slowDown", 0))

    def combo_state(self) -> str:
        """The x50 combo from the server's own slots: "open" (filled slots all extra50, not full), "done" (three
        equal), "dead" (anything else in a slot), "empty"."""
        filled = [s for s in self.combo_slots if s]
        if not filled:
            return "empty"
        if len(filled) == len(self.combo_slots) and len(set(filled)) == 1:
            return "done"
        if all(s == "extra50Points" for s in filled):
            return "open"
        return "dead"

    # -- v19.11 restart gate (the vision gate's rules, flow_combo.RoundScore196.restart_verdict, on server numbers)
    @property
    def late(self) -> bool:
        """The round was joined after its level 1 start (its score / combo history is incomplete)."""
        return self.from_start is False

    def t1_combo(self) -> str:
        """The combo as the vision gate names it: "open" (no extra yet, or only extra50s), "done", "dead", "late"."""
        if self.late:
            return "late"
        c = self.combo_state()
        return "open" if c == "empty" else c

    def restart_verdict(self, thr: float):
        """("abandon" | "keep" | None (undecided), projection or None, why). Same rule as the vision gate: at T1 the
        projection is 2 s0 with the x2 combo still open, else s0, and the round is abandoned below ``thr``; a combo
        that died before any triple abandons at once when ``thr`` >= flow_combo.RESTART_DEAD_MIN_THR."""
        from .. import flow_combo as fc
        if self.from_start is None:
            return None, None, ""
        if self.late:
            return "keep", None, "joined late"
        if self.t1 is not None:
            proj = fc.restart_projection(self.t1[1], self.t1[2])
            if proj is None:
                return "keep", None, "no projection"
            why = f"T1 s0 {self.t1[1]}, combo {self.t1[2]}: projection {proj} vs {thr}"
            return ("abandon" if proj < thr else "keep"), proj, why
        if self.RESTART_AT_SPAWN_V1913 and self.t1_spawn is not None and self.t1_spawn[1] is not None:
            _at, s0, combo = self.t1_spawn
            proj = fc.restart_projection(s0, combo)
            hi = fc.restart_projection(s0 + self.RESTART_SPAWN_MARGIN, combo)
            if proj is not None and hi is not None:
                why = f"T1 spawned at s0 {s0}, combo {combo}: projection {proj} vs {thr}"
                if hi < thr:
                    return "abandon", proj, why + f" (at most {hi} by the pickup)"
                if proj >= thr:
                    return "keep", proj, why
        if self.dead_t is not None and thr >= fc.RESTART_DEAD_MIN_THR:
            return "abandon", None, f"combo dead before the first triple (threshold {thr})"
        return None, None, ""

    def effect_left_s(self, name: str, now: float) -> float:
        v = self.effects.get(name)
        if not v or self.tick_at is None:
            return 0.0
        return max(0.0, v / 1000.0 - (now - self.tick_at))

    def clock_left(self, now: float) -> Optional[float]:
        if self.time_left is not None:              # fix1: the server's level clock from the last tick
            return max(0.0, self.time_left[0] - (now - self.time_left[1]))
        if self.level_duration_s is None:
            return None
        if self.started_at is None:
            return self.level_duration_s
        return max(0.0, self.level_duration_s - (now - self.started_at))

    def items(self, now: float) -> Dict[Cell, str]:
        it = self.item
        if it is None or now >= it.expires_at:
            return {}
        return {it.cell: it.kind}

    def life(self, now: float) -> Dict[Cell, float]:
        it = self.item
        return {} if it is None else {it.cell: max(0.0, it.expires_at - now)}

    def game_state(self, now: float) -> Optional[GameState]:
        """The vision bot's planner input type (model.GameState), exact: never frozen, jumped or turn-seen.
        ``obstacles`` are the bars; the powerup is reported separately (``items``), as the vision tracker does."""
        if not self.snake or self.direction is None:
            return None
        return GameState(width=COLS, height=ROWS, snake=self.snake,
                         food=frozenset({self.food}) if self.food else frozenset(), obstacles=self.obstacles,
                         direction=DIRECTION[LETTER_DIR[self.direction]], wrap=False, confidence=1.0, timestamp=now)
