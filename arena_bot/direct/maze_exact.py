"""maze v22: exact Script-mode steering.

Measured on 74 min of Script games (30,450 server ticks, 9,703 keys): the server steps on a fixed clock and, on every
step, moves the player ONE cell (TWO while ``speed`` has more than one tick left). Before each single cell it takes the
last key it holds if that direction is open there, else it keeps the key and goes straight on; a wall stops the player.
This rule predicts 99.7 % (normal) / 97 % (speed) of the steps after a key. The page gets 1 tick in 4 about 100-220 ms
late, i.e. together with the next one: a turn that is only sent when the player stands at the junction is lost then
(96 % of the wall stops and 22 missed turns a minute in those games).

``ScriptPilot`` replaces, for Script mode only, the vision controller's landing forecast, visual acknowledgement,
one-key-in-flight wait and holds: every tick the planner plans from the player's real cell, and the next turn of that
plan is sent as soon as it is certain to act at its own cell: at once at the current cell, or AHEAD when the turn is
closed on every cell before it (the server keeps the key until then). ``q`` is the key the server still holds."""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

from ..model import Direction


class ScriptPilot:
    LEAD_TICKS = 2                  # send a turn at most this many server steps ahead (1 late tick is then harmless)
    CARRY_V23 = True                # v23: a tick too late for a key keeps the older plan for the coast
    # v24 REST: at a level start / respawn the player stands still, whatever direction the server reports, until it holds
    # a key that is open there; a key for a closed way replaces the start key and the player never starts (live: 6 of the
    # 7 times such a key was sent there, 52 s standing, one death). So while it rests no turn is sent ahead, and the
    # first move of the plan is sent even when it equals the reported heading, again if it has not acted.
    REST_V24 = True
    REST_TICKS = 2                  # server steps a start key gets to act before it is sent again
    CANCEL = True                   # plan goes straight while an unwanted key is still held: send the heading instead

    def __init__(self, state):
        self.st = state             # MazeDirectState
        self.plan_ok = True         # False: this tick came too late for a key; belief only, no planning
        self.stats = dict(plans=0, now=0, ahead=0, cancel=0, straight=0, waits=0, lost=0, late=0, coast=0, start=0)
        self.index = None           # tick index of the newest message
        self.home = None            # v24: the start cell of the level (= respawn cell)
        self.reset()

    def reset(self):
        self.q: Optional[Direction] = None
        self.want: Optional[Direction] = None   # the key this tick's decision wants sent (None: straight / held)
        self.q_from = None          # first server step (tick index) that can take the key
        self.plan = None            # (tick index, state, path) of the newest plan
        self._last = None           # (tick index, cell, heading, paused, cells per step)
        self.rest = False           # v24: the player has not started (level start, respawn, or stuck with the way open)
        self.rest_cell = self.home  # ... where
        self.rest_key = None        # ... (key sent to start it, unpaused ticks seen since)

    def life(self, home=None):
        """v24: a level is prepared (``home``: its start cell) or the player was caught: it rests at the start cell."""
        self.reset()
        if home is not None:
            self.home = home
        self.rest = bool(self.REST_V24 and self.home is not None)
        self.rest_cell = self.home

    def _rest_tick(self, last, paused):
        """v24: has the resting player started? Or is a player that should be moving standing still?"""
        st = self.st
        if self.rest:
            if st.player != self.rest_cell:
                self.rest, self.rest_key = False, None
            elif self.rest_key is not None and not paused:
                self.rest_key = (self.rest_key[0], self.rest_key[1] + 1)
            return
        if last is None or paused or last[3] or st.player != last[1] or last[2] is None:
            return
        s = st.maze_state()
        if s is not None and self._open(s, last[1], last[2]):
            self.rest, self.rest_key, self.rest_cell = True, None, st.player      # no step although the way was open
            self.q = None

    # -- the server's rules ------------------------------------------------------------------------------------
    def cells_next(self) -> int:
        """Cells the player moves on the next server step."""
        e = self.st.effects.get('speed')
        return 2 if e is not None and e[0] > (self.st.tick_ms or 160.0) else 1

    def heading(self) -> Optional[Direction]:
        from .maze_state import DIRECTION
        return DIRECTION.get(self.st.server_dir or '') or self.st.heading

    @staticmethod
    def _open(s, c, d) -> bool:
        n = s.neighbor(c, d)
        return n is not None and s.passable(n)

    @classmethod
    def step(cls, s, cell, heading, q, cells) -> Tuple[tuple, Direction, Optional[Direction]]:
        """(cells entered, heading, key still held) after one server step."""
        out = []
        for _ in range(cells):
            if q is not None and cls._open(s, cell, q):
                heading, q = q, None
            if heading is None or not cls._open(s, cell, heading):
                break
            cell = s.neighbor(cell, heading)
            out.append(cell)
        return tuple(out), heading, q

    # -- feedback ----------------------------------------------------------------------------------------------
    def on_tick(self, index):
        """Every server tick (also those no decision is made on): has the held key acted, or was it lost?"""
        st = self.st
        self.index = index
        h, paused = self.heading(), bool(st.paused)
        last, self._last = self._last, (index, st.player, h, paused)
        if self.REST_V24:
            self._rest_tick(last, paused)
        if self.q is None:
            return
        if h is self.q:
            self.q = None
            return
        if last is None or paused or last[3] or self.q_from is None or index is None or index < self.q_from:
            return
        s = st.maze_state()
        if s is not None and last[1] is not None and self._open(s, last[1], self.q):
            self.q = None                       # it was open at the step's first cell and did not act: not held
            self.stats['lost'] += 1

    def sent(self, d, index, late=False):
        if self.rest:
            self.rest_key = (d, 0)
        self.q = d
        self.q_from = None if index is None else int(index) + (2 if late else 1)
        if d is self.heading():
            self.q = None                       # a cancel: nothing is held any more

    # -- one decision ------------------------------------------------------------------------------------------
    def key_for(self, s, path, at=None) -> Tuple[Optional[Direction], str, Optional[tuple]]:
        """(key to send now or None, why, cell where it acts) so that the server follows ``path`` from s.player.
        ``at``: (cell, heading, held key, cells per step) to use instead of the observed ones (coast)."""
        if self.rest and at is None:
            d = next((k for k in Direction if path and s.neighbor(s.player, k) == path[0]), None)
            key = self.rest_key
            if d is None or (key is not None and key[0] is d and key[1] < self.REST_TICKS):
                return None, 'held', s.player
            return d, 'start', s.player
        start, h, q, k = at if at is not None else (s.player, self.heading(), self.q, self.cells_next())
        cell, seen = start, []
        limit = self.LEAD_TICKS * k
        for j, nxt in enumerate(self._forced(s, start, path, limit + 1)):
            d = next((k for k in Direction if s.neighbor(cell, k) == nxt), None)
            if d is None:
                break
            if d is not h:
                if j >= limit and q is not d:
                    break
                if j and any(self._open(s, c, d) for c in seen):
                    self.stats['waits'] += 1
                    break                       # open earlier: the server would turn too soon; wait for the cell
                if q is d:
                    return None, 'held', cell
                return d, 'now' if j == 0 else 'ahead', cell
            seen.append(cell)
            cell = nxt
        if self.CANCEL and q is not None and h is not None and q is not h and self._open(s, start, h):
            return h, 'cancel', start
        return None, 'straight', None

    @staticmethod
    def _forced(s, start, path, n):
        """``path`` (first n cells), carried on round bends where there is only one way on: a plan that ends at a dot
        just before a corner still needs the corner's turn in time."""
        out = list(path[:n])
        prev = out[-2] if len(out) > 1 else start
        while out and len(out) < n:
            ways = {c for c in (s.neighbor(out[-1], d) for d in Direction) if c is not None and s.passable(c)}
            ways.discard(prev)
            if len(ways) != 1:
                break
            prev = out[-1]
            out.append(ways.pop())
        return out

    def carry(self, state):
        """v23: a tick too late to plan on: the older plan goes on from the player's cell if that is still on it."""
        if self.plan is None or self.index is None:
            return None
        path = self.plan[2]
        if state.player == self.plan[1].player:
            return self.index, state, path
        if state.player in path[:4]:
            return self.index, state, path[path.index(state.player) + 1:]
        return None

    def coast(self, index, missing=1) -> Optional[Direction]:
        """The next server step has happened but its message is late: the key for the step after it, from the plan of
        this tick (``index``) and the server's own movement rule. None: nothing to send, or no plan that still fits.
        ``missing``: how many step messages are overdue (v23: 2 late ones in a row)."""
        if self.plan is None or self.plan[0] != index or self.st.paused or self.rest:
            return None
        s, path = self.plan[1:]
        e = self.st.effects.get('speed')
        tick = self.st.tick_ms or 160.0
        cell, h, q, k, n = s.player, self.heading(), self.q, self.cells_next(), 0
        for i in range(1, missing + 1):
            due = q is not None and self.q_from is not None and self.q_from <= index + i
            cells, h, held = self.step(s, cell, h, q if due else None, k)
            if not cells or cells != tuple(path[n:n + len(cells)]):
                return None                         # stopped, or not where the plan goes: wait for the message
            q = held if due else q
            n += len(cells)
            cell = cells[-1]
            k = 2 if e is not None and e[0] - i * tick > tick else 1
        d, how, _ = self.key_for(s, path[n:], (cell, h, q, k))
        if d is not None:
            self.stats['coast'] += 1
        return d

    def tune(self, planner):
        """The planner's clock and latency knobs, exact for Script mode (vision values: 0.25 s between two turns,
        0.25 s idle at a life start)."""
        tick = (self.st.tick_ms or 160.0) / 1000.0
        k = self.cells_next()
        planner.speed_factor = float(k)
        planner.ext_tick_s = tick / k
        planner.script_exact = True
        planner.shield_held = 'shield' in self.st.effects
        mag = self.st.effects.get('magnet')
        planner.magnet_left_s = max(0.0, float(mag[0])) / 1000.0 if mag is not None else 0.0    # v23
        cfg = getattr(planner, 'v14', None)
        if cfg is not None:
            cfg.turn_gap_s = tick
            cfg.idle_ex_s = 0.0
            cfg.idle_straight = 0

    def decide(self, ctl, state):
        from ..controller import Decision
        from ..model import Plan
        self.want = None
        old, self.plan = self.carry(state) if self.CARRY_V23 and not self.plan_ok else None, None
        if not self.plan_ok:
            self.plan = old
            self.stats['late'] += 1
            return Decision(None, 'Tick came late; the next one decides')
        h = self.heading()
        planner = ctl._ensure_maze_planner()
        self.tune(planner)
        root = state if h is None or state.direction is h else replace(state, direction=h)
        self.stats['plans'] += 1
        plan = planner.choose(root)
        if plan is None or plan.direction is None or not plan.path:
            out = ctl._last_ditch(root, getattr(plan, 'reason', '') or 'planner stopped')
            self.want = out.plan.direction if out.plan is not None else None
            return out
        self.plan = (self.index, root, tuple(plan.path))
        d, how, cell = self.key_for(root, plan.path)
        self.stats[how if how in self.stats else 'straight'] += 1
        if d is None:
            return Decision(Plan(h or plan.direction, plan.path, plan.reason), plan.reason, True)
        note = {'ahead': f'Ahead {d.value} for {cell}: ', 'cancel': 'Cancel held key: '}.get(how, '')
        self.want = d
        return Decision(Plan(d, plan.path, plan.reason), note + plan.reason, True)
