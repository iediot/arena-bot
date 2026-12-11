"""IQOS Flow (Snake) planner v1 -- stdlib only.

Entry point: ``FlowPlanner().choose(state) -> Plan`` (same contract as
``arena_bot.planner.choose_move``: ``Plan.direction`` is None only for an
invalid state or when every move is fatal; a reversal is never returned).

Proven techniques used (no invented strategy):

* Hamiltonian cycle with safe shortcuts -- John Tapsell, Nokia 6110 snake article
  (2015 write-up + code: follow a fixed Hamiltonian cycle, take a shortcut only
  when every body segment stays "behind" the head in cycle order, never past
  the tail), and the HamiltonSolver of Chuyang Liu's ``snake`` repository
  (github.com/chuyangliu/snake). Here the shortcut test is the exact one:
  after the move, following the cycle from the new head must never reach a
  body cell before that segment has moved away (segment ``k`` of an ``L``-long
  body vacates after ``L - k + pending`` ticks; the meal on the board delays
  every segment still present when it is eaten). The plain cycle successor
  needs only that exact test; a shortcut must also leave room for
  ``SHORTCUT_MARGIN`` further meals and is allowed only while the snake fills
  less than ``SHORTCUT_MAX`` of the cycle (Tapsell also stops cutting corners
  on a half-full board). A shortcut never jumps past the food in cycle order
  (else the food falls "behind" the head and the snake circles forever).
  Among the passing moves the one with the shortest time-aware BFS distance
  to the food wins.
* Cycle construction: even rows -> serpentine with a return column, even
  columns -> the transpose. An odd x odd grid has no Hamiltonian cycle (a grid
  graph is bipartite); two cycles over all-but-one cell are used instead (one
  omits the corner (0, H-1), the other omits (1, H-2)); the planner uses the
  one that contains the food. Any obstacle inside the grid disables the cycles
  (fallback below).
* Shortest path to food + "virtual snake" safety -- the GreedySolver of the same
  ``snake`` repository and the classic Snake-bot recipe: BFS to the food, replay
  the path with the exact movement model, and accept it only when the
  post-meal snake can still reach its own tail (time-aware BFS in which body
  segment ``i`` frees up after ``len - i + pending`` ticks).
* Tail chasing fallback (same GreedySolver): when no safe food path exists,
  step to the neighbour that keeps the tail reachable and is FARTHEST from the
  tail (approximates the longest path to the tail, buys time for the board to
  open up).
* Flood fill (reachable area) as the last resort and as a tie-breaker.

Mode policy (``last_mode``):
  (rounds are timed, so a short snake -- below ``CYCLE_FROM`` of the cycle --
  skips cycle mode and goes straight for the food with the 'food' rule)
  'ham'/'ham_shortcut'  a cycle exists and at least one legal move passes the
                        cycle-safety test: pick the passing move closest to food
                        ('ham' when it is the plain cycle successor).
  'food'                no cycle-safe move (obstacles on the board, the start of a
                        round, a body that is not in cycle order yet, ...): BFS
                        food path + virtual snake.
  'tail'                no safe food path: tail chase.
  'space'               nothing keeps the tail reachable: maximise flood fill.

Input lag is handled by the caller: the runtime plans on the input-delay
forecast (``InputTiming.forecast``) and sends one key per acknowledged tick.
"""
from __future__ import annotations

import time
from typing import Optional

from .model import Direction, GameState, Plan
from . import planner as _planner
from .planner import (DIRECTIONS, _advance, _clean_food, _explore, _forbidden, _grid_of,
                      _is_safe, _reconstruct, _replay, validate_state)

__all__ = ["FlowPlanner", "hamiltonian_cycles", "cycle_index"]

_INF = 1 << 30


# --------------------------------------------------------------------------- cycles

def _serpentine_even_rows(w: int, h: int) -> list:
    """Hamiltonian cycle for even ``h`` (rows): row 0 left->right over all columns,
    rows 1..h-1 snake over columns 1..w-1, column 0 is the way back up."""
    order = [(x, 0) for x in range(w)]
    for y in range(1, h):
        xs = range(w - 1, 0, -1) if y % 2 == 1 else range(1, w)
        order.extend((x, y) for x in xs)
    order.extend((0, y) for y in range(h - 1, 0, -1))
    return order


def _odd_cycles(w: int, h: int) -> list:
    """Two cycles over all but one cell of an odd x odd grid (w, h >= 3)."""
    base = _serpentine_even_rows(w, h - 1)          # rows 0..h-2 (h-1 is even)
    y2, y3 = h - 2, h - 1
    out = []
    # Row h-2 runs right->left; the edge (x,y2)->(x-1,y2) is replaced by a detour
    # through (x,y3),(x-1,y3) for x = w-1, w-3, ..., 2 -> row h-1 except (0,y3).
    a = []
    for c in base:
        a.append(c)
        if c[1] == y2 and c[0] >= 2 and (w - 1 - c[0]) % 2 == 0:
            a.extend([(c[0], y3), (c[0] - 1, y3)])
    out.append(a)
    # Variant: (1,y3)->(0,y3)->(0,y2) instead of (1,y3)->(1,y2)->(0,y2).
    b = [c for c in a if c != (1, y2)]
    i = b.index((1, y3))
    b.insert(i + 1, (0, y3))
    out.append(b)
    return out


def _valid_cycle(order: list) -> bool:
    if len(set(order)) != len(order) or len(order) < 4:
        return False
    for a, b in zip(order, order[1:] + order[:1]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
    return True


def hamiltonian_cycles(w: int, h: int) -> list:
    """Cycles (lists of cells in order) usable on a w x h grid without obstacles.

    One full cycle when w or h is even; two all-but-one-cell cycles when both
    are odd; [] for degenerate sizes."""
    if w < 2 or h < 2:
        return []
    if h % 2 == 0:
        cyc = [_serpentine_even_rows(w, h)]
    elif w % 2 == 0:
        cyc = [[(y, x) for (x, y) in _serpentine_even_rows(h, w)]]
    elif w >= 3 and h >= 3:
        cyc = _odd_cycles(w, h)
    else:
        return []
    return [c for c in cyc if _valid_cycle(c)]


def cycle_index(order: list) -> dict:
    return {c: i for i, c in enumerate(order)}


# --------------------------------------------------------------------------- planner

_UNSET = object()

class FlowPlanner:
    # Cycle mode starts once the snake fills this fraction of the cycle; below it the
    # BFS food path with the virtual-snake check is faster and safe enough.
    CYCLE_FROM = 0.4
    SHORTCUT_MAX = 0.5       # no shortcuts once the snake is longer than this fraction of the cycle
    SHORTCUT_MARGIN = 2      # extra meals a shortcut must leave room for
    # v4: after a meal the board is often not recognised for a few ticks (an item spawns; live v3: 41 % of
    # meals were followed by a >0.3 s gap). Prefer food paths after which the snake can go straight on for
    # EAT_RUNWAY cells, so no turn is needed while blind; accept a path up to RUNWAY_EXTRA moves longer.
    EAT_RUNWAY = 2           # 0 = v3 behaviour (kill switch)
    # v9: a body that crossed an edge under the helmet is still one body when the walls turn solid again (helmet
    # ending, or after it). v7 night: "invalid state: snake not contiguous" left 77 rounds without a plan for
    # 1214 frames; 12 deaths, 4 of the 15 worst.
    WRAP_BODY = True
    # v9: segments the tracker could not place yet (rings next to the body beyond the tracked tail: a coiled
    # body is under-counted). The caller sets ``hidden_tail``; the planner treats them as pending growth, so the
    # tracked tail cells free up that many ticks later. Live v7: 24 tail-cell deaths with a "tail reachable"
    # plan; both first live level-2 deaths were coils with the body 4+ rings longer than tracked.
    HIDDEN_TAIL = True
    HIDDEN_MAX = 8
    hidden_tail = 0

    # v10: two turns on consecutive ticks are the riskiest keys: the second one is chained before the first is
    # seen, and live it lands late 10 % of the time at L1-L2 and 21 % at L3+. Live v8: 4 of 17 deaths were such
    # turns at an edge (turn into the edge row, then the forced turn did not land) or a one-wide U (the second
    # key is the reverse of the heading before the first lands). Among safe food paths at most TIGHT_EXTRA moves
    # longer, prefer one without a tight double turn in its first TIGHT_LOOK moves.
    AVOID_TIGHT = True
    TIGHT_EXTRA = 4
    TIGHT_LOOK = 4
    # v10 safety mode (set by the caller for long snakes / high levels): a meal must leave at least
    # SAFE_AREA_K x body length free cells reachable after it, else the snake follows its tail.
    safety = False
    SAFE_AREA_K = 1.5

    def _tight(self, grid, head, heading, path) -> bool:
        """A turn followed by a turn on the next tick, where going straight after the first turn is fatal
        (wall, obstacle) or the second turn reverses the heading before the first (one-wide U)."""
        seq = [heading]
        cur = head
        for c in path[:self.TIGHT_LOOK]:
            d = grid.direction_between(cur, c)
            if d is None:
                break
            seq.append(d)
            cur = c
        cells = [head] + list(path)
        for i in range(len(seq) - 2):
            a, b, c = seq[i], seq[i + 1], seq[i + 2]
            if a is None or b == a or c == b:
                continue
            if c == a.opposite:
                return True
            nxt = grid.step(cells[i + 1], b)
            if nxt is None or nxt in grid.obstacles:
                return True
        return False

    # v16: live play showed the snake reach the row or column NEXT to the target and go back and forth (review: 27
    # episodes in 32 min; 38 % the AVOID_TIGHT detour picked and dropped a frame later, 23 % the second key of a
    # double turn waiting for the first to show, 12 % switching between equal paths).
    # ONE_TURN_ENTRY: the BFS gives one path per first move, often a staircase; the L-shaped paths (one turn onto
    # the target line) are added as candidates, and among equally short paths the fewest turns win.
    # DOUBLE_TURN_COST: a path with turns on two consecutive cells ranks like a path one move longer, so a double
    # turn is planned only when no path of equal or +1 length avoids it.
    # TIGHT_COMMIT: a longer detour taken to avoid a tight double turn (or for the straight run after the meal) is
    # kept on the next frames while it stays safe, even though the direct path is shorter (v10-v15: the plan hold
    # keeps only shortest paths, so the detour was dropped a frame later and the snake went back and forth).
    # TIGHT_MIN_LEN_V16: the tight-turn rule never applies to a snake of length 3 or less (it cannot trap itself in a
    # double turn; live v15 123213 looped around food that way).
    # Shipped OFF in v16: in the live-calibrated simulator (30 seeds) the three planner changes together cost
    # survival (L1 44.2 -> 34.6 s, L3 30.2 -> 24.0 s against v16 without them); they need an ablation first.
    ONE_TURN_ENTRY = False
    DOUBLE_TURN_COST = False
    TIGHT_MIN_LEN_V16 = False
    TIGHT_COMMIT = False
    _hold_detour = False

    @staticmethod
    def _dirs(grid, head, heading, path):
        seq = [heading]
        cur = head
        for c in path:
            d = grid.direction_between(cur, c)
            if d is None:
                break
            seq.append(d)
            cur = c
        return seq

    def _turns(self, grid, head, heading, path) -> int:
        seq = self._dirs(grid, head, heading, path)
        return sum(1 for a, b in zip(seq, seq[1:]) if a is not None and a != b)

    def _double_turn(self, grid, head, heading, path) -> bool:
        seq = self._dirs(grid, head, heading, path)
        return any(a is not None and a != b and b != c for a, b, c in zip(seq, seq[1:], seq[2:]))

    def _cleaner_path(self, grid, body, food, info, moves, cands, hd, path, n, growth):
        """A path as short (ONE_TURN_ENTRY: fewer turns) or, instead of a double turn on consecutive cells, at most
        one move longer without one (DOUBLE_TURN_COST), passing the same checks as the chosen path; or None."""
        head = body[0]
        dbl = self.DOUBLE_TURN_COST and self._double_turn(grid, head, hd, path)
        turns = self._turns(grid, head, hd, path)
        lf = self._late_fatal_turn(grid, body, hd, path)
        if not dbl and (not self.ONE_TURN_ENTRY or turns <= 1):
            return None
        pool = list(cands) + (self._few_turn_paths(grid, body, moves, food, hd, n + 1) if self.ONE_TURN_ENTRY
                              else [])
        best = None
        for n2, _i2, d2, p2 in pool:
            if d2 not in info or tuple(p2) == tuple(path):
                continue
            t2 = self._turns(grid, head, hd, p2)
            dbl2 = self._double_turn(grid, head, hd, p2)
            if dbl:
                if dbl2 or n2 > n + 1:
                    continue
            elif n2 > n or t2 >= turns or (self.DOUBLE_TURN_COST and dbl2):
                continue
            if self._late_fatal_turn(grid, body, hd, p2) > lf:
                continue
            if self._late_fatal_within(grid, body, hd, p2, len(p2)) and not self._late_fatal_within(
                    grid, body, hd, path, len(path)):
                continue                # no turn of the new path may be fatal one cell late unless the old one was
            key = (n2, t2, d2 != hd, _i2)
            if best is not None and key >= best[0]:
                continue
            sim = _replay(grid, body, self._p0, food, p2, growth)
            if sim is None or not self._safe_after(grid, *sim, growth) or not info[d2]["tail_ok"]:
                continue
            if self.safety and not self._roomy(grid, sim[0], sim[1], growth):
                continue
            if self.EAT_RUNWAY and not self._runway_ok(grid, body, sim[0], sim[1], p2, growth):
                continue
            if self.AVOID_TIGHT and (self._tight_body(grid, body, food, hd, p2, growth) if self.FRAGILE
                                     else self._tight(grid, head, hd, p2)):
                continue
            best = (key, (n2, _i2, d2, tuple(p2)))
        return best[1] if best is not None else None

    def _few_turn_paths(self, grid, body, moves, food, heading, max_len):
        """(len, index, first move, path): per first move and food, the shortest path with the fewest turns over the
        whole route (BFS over cell and heading; ties in length broken by the turn count; body cells are free once
        the tail has left them)."""
        n_body = len(body)
        free_at = {c: n_body - i + self._p0 for i, c in enumerate(body)}
        out = []
        for d, b1, _p1, ate in moves:
            if ate:
                continue
            start = (b1[0], d)
            best = {start: (1, 0 if d == heading else 1)}
            parent = {start: None}
            layer = [start]
            t = 1
            found = {}
            while layer and t < max_len:
                nxt = {}
                for st in layer:
                    cell, cd = st
                    tr = best[st][1]
                    for nd in DIRECTIONS:
                        if nd == cd.opposite:
                            continue
                        nc = grid.step(cell, nd)
                        if nc is None or nc in grid.obstacles or free_at.get(nc, 0) > t + 1:
                            continue
                        ns = (nc, nd)
                        nt = tr + (1 if nd != cd else 0)
                        if ns in best and best[ns][0] <= t:
                            continue
                        if ns in nxt and nxt[ns][0] <= nt:
                            continue
                        nxt[ns] = (nt, st)
                t += 1
                layer = []
                for ns, (nt, par) in nxt.items():
                    best[ns] = (t, nt)
                    parent[ns] = par
                    if ns[0] in food:
                        if ns[0] not in found or found[ns[0]][0] > nt:
                            found[ns[0]] = (nt, ns)
                        continue        # a food cell ends the path (no passing through other food)
                    layer.append(ns)
                if found:
                    break
            for f, (_nt, ns) in found.items():
                path = []
                cur = ns
                while cur is not None:
                    path.append(cur[0])
                    cur = parent[cur]
                path.reverse()
                out.append((len(path), DIRECTIONS.index(d), d, tuple(path)))
        return out

    def _l_paths(self, grid, body, moves, food):
        """(len, index, first move, path) for the L-shaped paths (one turn) from each first move to each food."""
        out = []
        n_body = len(body)
        free_at = {c: n_body - i + self._p0 for i, c in enumerate(body)}
        for d, b1, _p1, ate in moves:
            if ate:
                continue
            h = b1[0]
            for f in food:
                dx, dy = f[0] - h[0], f[1] - h[1]
                if dx == 0 or dy == 0:
                    continue
                for order in ((0, 1), (1, 0)):
                    path = [h]
                    cur = h
                    ok = True
                    for axis in order:
                        delta = dx if axis == 0 else dy
                        step = (1 if delta > 0 else -1)
                        for _ in range(abs(delta)):
                            cur = (cur[0] + step, cur[1]) if axis == 0 else (cur[0], cur[1] + step)
                            t = len(path) + 1
                            if (not (0 <= cur[0] < grid.width and 0 <= cur[1] < grid.height)
                                    or cur in grid.obstacles or free_at.get(cur, 0) > t
                                    or (cur in food and cur != f)):
                                ok = False
                                break
                            path.append(cur)
                        if not ok:
                            break
                    if ok and len(path) > 1:
                        out.append((len(path), DIRECTIONS.index(d), d, tuple(path)))
        return out

    def _untight_path(self, grid, body, heading, food, max_len):
        """Shortest path to a food cell with no tight double turn (BFS over cell, heading and the heading before
        the last turn; body cells count as free once the tail has left them). The caller validates it."""
        from collections import deque
        n_body = len(body)
        free_at = {c: n_body - i + self._p0 for i, c in enumerate(body)}
        start = (body[0], heading, None)
        parent = {start: None}
        q = deque([(start, 0)])
        while q:
            st, t = q.popleft()
            if t >= max_len:
                continue
            cell, d, a = st
            for nd in DIRECTIONS:
                if d is not None and nd == d.opposite:
                    continue
                nc = grid.step(cell, nd)
                if nc is None or nc in grid.obstacles or free_at.get(nc, 0) > t + 1:
                    continue
                turn = d is not None and nd != d
                if turn and a is not None:
                    ahead = grid.step(cell, d)
                    if nd == a.opposite or ahead is None or ahead in grid.obstacles or (
                            self.FRAGILE and free_at.get(ahead, 0) > t + 1):
                        continue
                ns = (nc, nd, d if turn else None)
                if ns in parent:
                    continue
                parent[ns] = st
                if nc in food:
                    path = []
                    cur = ns
                    while cur is not None and cur != start:
                        path.append(cur[0])
                        cur = parent[cur]
                    return tuple(reversed(path))
                q.append((ns, t + 1))
        return None

    # v11: a turn whose straight continuation is fatal OR a dead end (the body, a closed pocket) needs a second turn
    # on the very next tick. Live v8/v9: 5 of 7 "no legal moves" deaths came 1-2 moves after such a turn (a one-wide
    # U next to the body, or a turn beside a pocket); the tracked board was wide open a move earlier. The tight
    # check counts dead ends too, and tail-chase / max-space moves rank robust moves first.
    FRAGILE = True

    def _dead_end(self, grid, body, pending, food, d, growth) -> bool:
        """Going ``d`` from ``body`` is fatal, or leaves no escape (tail unreachable and less room than the body)."""
        r = _advance(grid, body, pending, food, d, growth)
        if r is None:
            return True
        ex = _explore(grid, r[0], r[1], frozenset(), growth=growth)
        return not ex.reached_body and len(ex.dist) - 1 < len(r[0])

    def _fragile_move(self, grid, body, pending, food, heading, d, growth) -> bool:
        """``d`` is a turn and going straight one more cell after it is fatal or a dead end."""
        if heading is None or d == heading:
            return False
        r = _advance(grid, body, pending, food, d, growth)
        if r is None:
            return True
        return self._dead_end(grid, r[0], r[1], food, d, growth)

    def _tight_body(self, grid, body, food, heading, path, growth) -> bool:
        """``_tight`` plus dead ends: replays the path; a turn followed by a turn where going straight after the
        first one is fatal or a dead end for the real body."""
        cur_body, pend, d0 = body, self._p0, heading
        seq = [heading]
        for c in path[:self.TIGHT_LOOK]:
            d = grid.direction_between(cur_body[0], c)
            if d is None:
                return False
            if d != seq[-1] and seq[-1] is not None:
                r = _advance(grid, cur_body, pend, food, d, growth)
                if r is None:
                    return True
                nxt = path[len(seq)] if len(seq) < len(path) else None
                d2 = grid.direction_between(r[0][0], nxt) if nxt is not None else None
                if d2 is not None and d2 != d:      # a second turn right after this one
                    if d2 == seq[-1].opposite or self._dead_end(grid, r[0], r[1], food, d, growth):
                        return True
            r = _advance(grid, cur_body, pend, food, d, growth)
            if r is None:
                return True
            cur_body, pend = r[0], r[1]
            seq.append(d)
        return False

    def _roomy(self, grid, eb, ep, growth) -> bool:
        ex = _explore(grid, eb, ep, frozenset(), growth=growth)
        return len(ex.dist) >= min(self.SAFE_AREA_K * len(eb), grid.width * grid.height - len(eb) - len(grid.obstacles))

    @property
    def _p0(self) -> int:
        return min(int(self.hidden_tail or 0), self.HIDDEN_MAX) if self.HIDDEN_TAIL else 0
    RUNWAY_EXTRA = 6

    def __init__(self, growth: int = 1, time_budget: Optional[float] = 0.03, cycle_from: Optional[float] = None):
        self.growth = growth
        self.time_budget = time_budget
        self.cycle_from = self.CYCLE_FROM if cycle_from is None else cycle_from
        self.shortcut_max = self.SHORTCUT_MAX
        self.shortcut_margin = self.SHORTCUT_MARGIN
        self._cycles_key = None
        self._cycles: list = []
        self.reset()

    def reset(self):
        self.last_mode = "none"
        self.last_detail = ""
        self.last_candidates: list = []
        self.last_ms = 0.0
        self.stats = {"calls": 0, "total_s": 0.0, "errors": 0}

    # ------------------------------------------------------------- helpers
    def _get_cycles(self, w, h, obstacles):
        key = (w, h)
        if obstacles:
            return []
        if key != self._cycles_key:
            self._cycles_key = key
            self._cycles = [(order, cycle_index(order)) for order in hamiltonian_cycles(w, h)]
        return self._cycles

    @staticmethod
    def _cycle_safe(body, pending, idx, n_cyc, growth=0, food_step=None, extra=0) -> bool:
        """True when following the cycle from body[0] can never hit the body.

        Segment ``k`` of an ``L``-long body moves away after ``L - k + pending``
        ticks; the head reaches its cell after ``d_k`` cycle steps. A meal at cycle
        step ``food_step`` delays every segment still present by ``growth``;
        ``extra`` is a safety margin for meals not on the board yet."""
        head = body[0]
        hi = idx.get(head)
        if hi is None:
            return False
        L = len(body)
        extra = min(extra, max(0, n_cyc - L - pending - (growth if food_step is not None else 0)))
        for k in range(1, L):
            ci = idx.get(body[k])
            if ci is None:
                return False
            dk = (ci - hi) % n_cyc
            need = L - k + pending + extra + (1 if _planner.TAIL_SOLID else 0)
            if food_step is not None and food_step < dk:
                need += growth
            if dk < need:
                return False
        return True

    TAIL_SOLID = True       # v6: never move into the cell the tail occupies (kill switch: False)

    def choose(self, state: GameState) -> Plan:
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        solid0 = _planner.TAIL_SOLID
        _planner.TAIL_SOLID = bool(self.TAIL_SOLID)
        runway0 = self.EAT_RUNWAY
        if self.speed_mode and self.EAT_RUNWAY:
            self.EAT_RUNWAY = max(self.EAT_RUNWAY, self.SPEED_RUNWAY)
        relaxed = self._relax() if self.stalemate and not self._must else None
        try:
            plan = self._choose(state)
        except Exception as exc:          # never let a planner bug kill the loop silently
            self.stats["errors"] += 1
            self.last_mode, self.last_detail = "none", f"planner error: {exc!r}"[:160]
            plan = Plan(None, (), self.last_detail)
        finally:
            _planner.TAIL_SOLID = solid0
            if relaxed is not None:
                self._unrelax(relaxed)
            self.EAT_RUNWAY = runway0
        dt = time.perf_counter() - t0
        self.stats["total_s"] += dt
        self.last_ms = dt * 1000.0
        return plan

    __call__ = choose

    def _choose(self, state: GameState) -> Plan:
        self.last_candidates = []
        problems = validate_state(state, wrap_body=self.WRAP_BODY)
        if problems:
            self.last_mode, self.last_detail = "none", "invalid state: " + "; ".join(problems)
            return Plan(None, (), self.last_detail)
        growth = self.growth
        grid = _grid_of(state)
        body = tuple(state.snake)
        self._head = body[0]
        food = _clean_food(grid, state.food, body)
        banned = _forbidden(grid, body, state.direction)
        moves = []                      # (d, body1, pending1, ate)
        for d in DIRECTIONS:
            if d in banned:
                continue
            res = _advance(grid, body, self._p0, food, d, growth)
            if res is not None:
                moves.append((d,) + res)
        if not moves:
            self.last_mode, self.last_detail = "none", "no legal moves"
            return Plan(None, (), "no legal moves")

        # per-move BFS facts (time-aware): food distance, area, tail reachability
        info = {}
        for d, b1, p1, ate in moves:
            left = food - {b1[0]} if ate else food
            ex = _explore(grid, b1, p1, left, growth=growth)
            fd = 0 if ate else min((ex.dist[f] for f in left if f in ex.dist), default=_INF)
            tail_ok = (len(ex.dist) >= 3) if len(b1) == 1 else ex.reached_body
            tail_d = ex.dist.get(b1[-1], -1) if len(b1) > 1 else 0
            info[d] = dict(fd=fd, area=len(ex.dist) - 1, tail_ok=tail_ok, tail_d=tail_d, ate=ate)

        # 1) Hamiltonian cycle mode
        cycles = self._get_cycles(grid.width, grid.height, grid.obstacles) if not grid.wrap and not self._p0 else []
        if cycles and len(body) < self.cycle_from * len(cycles[0][0]):
            cycles = []
        if cycles:
            # Prefer the cycle that contains the food (odd grids have two variants).
            ordered = sorted(cycles, key=lambda c: 0 if all(f in c[1] for f in food) else 1)
            for order, idx in ordered:
                n_cyc = len(order)
                hi = idx.get(body[0])
                succ = order[(hi + 1) % n_cyc] if hi is not None else None
                # Never shortcut past the food in cycle order (otherwise the food ends up
                # "behind" the head and the snake can circle forever without eating).
                limit = min(((idx[f] - hi) % n_cyc for f in food if f in idx), default=n_cyc) \
                    if hi is not None else n_cyc
                safe = []
                for d, b1, p1, ate in moves:
                    ni = idx.get(b1[0])
                    if hi is not None and ni is not None and (ni - hi) % n_cyc > limit:
                        continue
                    left = [f for f in food if f in idx and f != b1[0]]
                    fstep = min(((idx[f] - ni) % n_cyc for f in left), default=None) if ni is not None else None
                    plain = b1[0] == succ
                    if plain:
                        # the plain successor never makes the ordering worse: exact check
                        ok = self._cycle_safe(b1, p1, idx, n_cyc, growth, fstep, 0)
                    else:
                        ok = (len(b1) <= self.shortcut_max * n_cyc
                              and self._cycle_safe(b1, p1, idx, n_cyc, growth, fstep, self.shortcut_margin * growth))
                    if ok:
                        fi = info[d]
                        cd = min(((idx[f] - idx[b1[0]]) % n_cyc for f in food if f in idx), default=_INF)
                        safe.append(((fi["fd"], cd, -fi["area"], DIRECTIONS.index(d)), d, b1))
                if safe:
                    safe.sort(key=lambda s: s[0])
                    self.last_candidates = [[s[1].value, [min(s[0][0], 9999), min(s[0][1], 9999)],
                                             "cycle-safe"] for s in safe[:4]]
                    for d, b1, p1, ate in moves:
                        if all(d != s[1] for s in safe):
                            self.last_candidates.append([d.value, None, "breaks cycle order"])
                    self.last_candidates = self.last_candidates[:4]
                    key, d, b1 = safe[0]
                    plain = b1[0] == succ
                    self.last_mode = "ham" if plain else "ham_shortcut"
                    fdist = "none" if key[0] >= _INF else str(key[0])
                    self.last_detail = (f"{'cycle' if plain else 'shortcut'}; food dist {fdist}; "
                                        f"{len(safe)}/{len(moves)} moves cycle-safe; cycle {n_cyc}")
                    return Plan(d, (b1[0],), self.last_detail)

        # 2) shortest safe food path + virtual snake (tail reachable after eating)
        deadline = time.monotonic() + self.time_budget if self.time_budget is not None else None
        refused = False
        hold, self._hold = self._hold, None
        if food:
            cands = []
            for d, b1, p1, ate in moves:
                if ate:
                    cands.append((1, DIRECTIONS.index(d), d, (b1[0],)))
                    continue
                ex = _explore(grid, b1, p1, food, food_terminal=True, max_food=4)
                for f in ex.foods:
                    path = (b1[0],) + _reconstruct(ex.parent, b1[0], f)
                    cands.append((len(path), DIRECTIONS.index(d), d, path))
            if self.STRAIGHT_FIRST and state.direction is not None:
                # v14: among equally short paths, a path whose first turn survives a late landing, then the one that
                # keeps the heading on the first move
                hd = state.direction
                cands.sort(key=lambda c: (c[0], self._late_fatal_turn(grid, body, hd, c[3]), c[2] != hd, c[1]))
            else:
                cands.sort(key=lambda c: (c[0], c[1]))
            if self.TIGHT_COMMIT and self._hold_detour and hold is not None:
                rest = self._held_rest(grid, body, hold, food, info)
                if rest is not None:
                    n, _i, d, path = rest
                    sim = _replay(grid, body, self._p0, food, path, growth)
                    if sim is not None and self._safe_after(grid, *sim, growth) and info[d]["tail_ok"] and (
                            not self.safety or self._roomy(grid, sim[0], sim[1], growth)):
                        self.detour_holds = getattr(self, "detour_holds", 0) + 1
                        return self._food_plan(info, moves, d, path, n, "; detour held", detour=True)
            if self.PLAN_HOLD and hold is not None and cands:
                rest = self._held_rest(grid, body, hold, food, info)
                if rest is not None and rest[0] <= cands[0][0]:
                    cands.insert(0, rest)
                    self.plan_holds = getattr(self, "plan_holds", 0) + 1
            rejected = 0
            risky = None
            tight = None
            for n, _i, d, path in cands:
                if deadline is not None and time.monotonic() > deadline and (rejected or risky or tight):
                    break
                if risky is not None and n > risky[0] + self.RUNWAY_EXTRA:
                    break
                if tight is not None and n > tight[0] + self.TIGHT_EXTRA:
                    break
                sim = _replay(grid, body, self._p0, food, path, growth)
                if sim is None:
                    rejected += 1
                    continue
                eb, ep, ef = sim
                if self._safe_after(grid, eb, ep, ef, growth) and info[d]["tail_ok"]:
                    if self.safety and not self._roomy(grid, eb, ep, growth):
                        rejected += 1
                        continue
                    if self.EAT_RUNWAY and not self._runway_ok(grid, body, eb, ep, path, growth):
                        if risky is None:
                            risky = (n, d, path)
                        continue
                    if self.AVOID_TIGHT and not (self.TIGHT_MIN_LEN_V16 and len(body) <= 3) and (
                            self._tight_body(grid, body, food, state.direction, path, growth)
                            if self.FRAGILE else self._tight(grid, body[0], state.direction, path)):
                        if tight is None:
                            tight = (n, d, path)
                        continue
                    if self.STRAIGHT_TIES and self._stairs(grid, body[0], state.direction, path):
                        alt = self._straight_alt(grid, body, food, info, state.direction, path[-1],
                                                 n + (self.SPEED_STRAIGHT_EXTRA if self.speed_mode else 0), growth)
                        if alt is not None:
                            self.straight_ties = getattr(self, "straight_ties", 0) + 1
                            return self._food_plan(info, moves, alt[0], alt[1], len(alt[1]), "; straight ties")
                    if (self.ONE_TURN_ENTRY or self.DOUBLE_TURN_COST) and state.direction is not None and _i >= 0:
                        alt = self._cleaner_path(grid, body, food, info, moves, cands, state.direction, path, n,
                                                 growth)
                        if alt is not None:
                            self.clean_entries = getattr(self, "clean_entries", 0) + 1
                            return self._food_plan(info, moves, alt[2], alt[3], alt[0], "; one-turn entry")
                    return self._food_plan(info, moves, d, path, n, "")
                rejected += 1
            if tight is not None:
                n, d, path = tight
                alt = self._untight_path(grid, body, state.direction, food, n + self.TIGHT_EXTRA)
                if alt:
                    d2 = grid.direction_between(body[0], alt[0])
                    sim = _replay(grid, body, self._p0, food, alt, growth) if d2 in info else None
                    if sim is not None and self._safe_after(grid, *sim, growth) and info[d2]["tail_ok"] and (
                            not self.safety or self._roomy(grid, sim[0], sim[1], growth)) and not (
                            self.FRAGILE and self._tight_body(grid, body, food, state.direction, alt, growth)):
                        return self._food_plan(info, moves, d2, alt, len(alt), "; avoids a tight double turn")
                if self.RUNWAY_FRAGILE and self.FRAGILE:
                    # v14: another first move of about the same length without the tight turn (dead ends included)
                    for n2, _i2, d2, path2 in cands:
                        if n2 > n + self.TIGHT_EXTRA:
                            break
                        if d2 == d:
                            continue
                        sim = _replay(grid, body, self._p0, food, path2, growth)
                        if sim is None or not self._safe_after(grid, *sim, growth) or not info[d2]["tail_ok"]:
                            continue
                        if self.safety and not self._roomy(grid, sim[0], sim[1], growth):
                            continue
                        if not self._tight_body(grid, body, food, state.direction, path2, growth):
                            return self._food_plan(info, moves, d2, path2, n2, "; avoids a tight double turn")
                if not self._refuse_tight(grid, body, food, state.direction, moves, info, growth):
                    return self._food_plan(info, moves, d, path, n, "; tight double turn (no alternative)")
                refused = True
            if risky is not None and not refused:
                fragile = self.RUNWAY_FRAGILE and self.AVOID_TIGHT and self.FRAGILE
                alt = self._runway_path(grid, body, food, info, moves, growth, risky[0] + self.RUNWAY_EXTRA,
                                        heading=state.direction if fragile else None)
                if alt is not None:
                    return self._food_plan(info, moves, alt[1], alt[2], alt[0], "; straight run after the meal")
                n, d, path = risky
                if fragile and self._tight_body(grid, body, food, state.direction, path, growth):
                    for n2, _i2, d2, path2 in cands:
                        if n2 > n + self.TIGHT_EXTRA:
                            break
                        sim = _replay(grid, body, self._p0, food, path2, growth)
                        if sim is None or not self._safe_after(grid, *sim, growth) or not info[d2]["tail_ok"]:
                            continue
                        if not self._tight_body(grid, body, food, state.direction, path2, growth):
                            return self._food_plan(info, moves, d2, path2, n2, "; avoids a tight double turn")
                    if self._refuse_tight(grid, body, food, state.direction, moves, info, growth):
                        refused = True
                if not refused:
                    return self._food_plan(info, moves, d, path, n, "; no straight run after the meal")

        # 3) tail chase: keep the tail reachable, prefer the farthest step from the tail
        robust = {d: (not self.FRAGILE or not self._fragile_move(grid, body, self._p0, food, state.direction, d, growth))
                  for d, b1, p1, ate in moves}
        ok = [(robust[d], info[d]["tail_d"], info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
              for d, b1, p1, ate in moves if info[d]["tail_ok"]]
        if ok and self.COMPACT_GATE and food and not self._big(grid, body) and any(
                info[r[5]]["fd"] < _INF for r in ok):
            # direct: keep the tail reachable, then roomy, then closest to the food
            room = {r[5]: info[r[5]]["area"] >= len(r[6]) + self.ENCLOSURE_AREA for r in ok}
            ok2 = sorted(((r[0], room[r[5]], -info[r[5]]["fd"], r[1], r[2], r[4], r[5], r[6]) for r in ok),
                         reverse=True)
            best = ok2[0]
            self._cands_from(info, moves, "tail-safe step to food", best[6])
            self.last_mode = "tail"
            self.last_detail = (f"no safe food path; tail-safe step toward the food (food dist {info[best[6]]['fd']}, "
                                f"tail dist {best[3]})")
            return Plan(best[6], (best[7][0],), self.last_detail)
        if ok:
            ok.sort(reverse=True)
            best = ok[0][1:]
            self._cands_from(info, moves, "tail chase", best[4])
            self.last_mode = "tail"
            self.last_detail = (f"{'no safe food path' if food else 'no food'}; chase tail "
                                f"(tail dist {best[0]}, area {best[1]})")
            return Plan(best[4], (best[5][0],), self.last_detail)

        # 4) last resort: maximise reachable space
        sc = sorted(((robust[d], info[d]["area"], -info[d]["fd"], -DIRECTIONS.index(d), d, b1)
                     for d, b1, p1, ate in moves), reverse=True)
        best = sc[0][1:]
        self._cands_from(info, moves, "max space", best[3])
        self.last_mode = "space"
        self.last_detail = f"no move keeps the tail reachable; max area {best[0]}"
        return Plan(best[3], (best[4][0],), self.last_detail)

    # v13: staircases (turns on consecutive cells) cost moves live: the second key waits for the first turn to show
    # and the snake overshoots a cell (3.8-6 % of all moves in v9-v11); 74 % of such plans had an equal-length path
    # in which every turn is followed by a straight cell. Prefer that path (item plans too, through choose_item).
    # While the lightning is active the rule may take up to SPEED_STRAIGHT_EXTRA more moves.
    # Off by default: in the live-calibrated simulation it cut the long-snake survival on level 2 from 25.4 s to
    # 19-20 s and raised the moves per meal. The plan is redone every frame, so only its first move counts: the
    # alternative changes the move now (often a turn earlier or later than the shortest path would make it), and
    # keeping the first move unchanged makes the rule a no-op.
    STRAIGHT_TIES = False
    STRAIGHT_LOOK = 6

    # v14: direct routes unless the snake is very big. Live v12: with no safe food path for the moment, the tail chase
    # stepped to the cell FARTHEST from the tail (a longest-path coil). On a mostly empty board that folds the snake
    # into tight back-and-forth coils far from the food (flow-v12-live.md). Below BIG_FRAC of the free cells the tail
    # chase now keeps the tail reachable and steps toward the food; the coil (and max-space) ranking stays for a
    # very big snake.
    COMPACT_GATE = True
    BIG_FRAC = 0.35
    # v14 straight first. Live v12: food candidates were sorted by (length, direction index), so when turning and going
    # straight were equally short, up/down beat a straight left/right; the forecast head was already past the turn
    # cell, the snake overshot and weaved (28 % of turn keys were turns where straight was as short; 104212 at 212 s:
    # 17 turn keys and 24 extra moves for food 11 cells away on the same row). Equal-length paths now keep the
    # heading on the first move (only the first move: the plan is redone every frame).
    STRAIGHT_FIRST = True
    # v14: the straight-run-after-the-meal path (and its fallback) must pass the FRAGILE tight-turn check. Live v12:
    # both self-enclosure deaths (104212 at 250 s, 104820 at 197 s) were runway paths with two turns on back-to-back
    # ticks beside a pocket closed by the body; the second key did not land in time. An equally short path without
    # the tight turn existed both times.
    RUNWAY_FRAGILE = True
    # v14 self-enclosure check. A meal is accepted only if, after the whole path with growth, the snake can still reach
    # its tail with the body ENCLOSURE_K cells longer than tracked (slack for an under-counted body and the next
    # meal), or the free area around the head (body as walls) holds the body plus ENCLOSURE_AREA cells. Live v12:
    # the snake ate into a pocket whose only exit was its tail freeing on the exact tick (flow-v12-live.md).
    # A triple (must-take) needs only the plain tail check.
    ENCLOSURE = True
    ENCLOSURE_K = 2
    ENCLOSURE_AREA = 4
    _must = False
    # v15: live v14 112034 (L5, 148 ms tick): the food (1,12) next to the wall; the straight-run detour went down to
    # the bottom row and turned there, the turn landed a cell late and the snake hit the wall. A straight-run detour
    # with a turn in its first cells that would be fatal one cell late is not taken; the shorter path stays.
    RUNWAY_LATE_SAFE = True

    # v15 plan hold. Live v13 110113: food 4 cells away, and the plan switched every frame between equally short
    # alternatives ("avoids a tight double turn", "straight run", "no straight run"); with a chained turn every second
    # tick the snake wove between two rows for 2 s and then entered the food with no room to turn. The rest of the
    # previous food plan is tried first while it is still among the shortest paths to the same target (and it must
    # pass every check a new path passes).
    PLAN_HOLD = True
    _hold = None

    # v15 stalemate (set by the controller: 1 after 6 s with food on the board and no meal, 2 after 12 s). Level 1
    # drops the straight run after the meal and prefers paths without turns on consecutive cells; level 2 also drops
    # the tight-turn preference and refusal, the enclosure margin and the safety mode. The tail route after the meal
    # (the virtual snake) is always checked.
    stalemate = 0
    STALEMATE_RULES = ({"EAT_RUNWAY": 0, "STRAIGHT_TIES": True},
                       {"AVOID_TIGHT": False, "FRAGILE_REFUSE": False, "ENCLOSURE": False, "safety": False})

    def _relax(self):
        saved = {}
        for level, rules in enumerate(self.STALEMATE_RULES, 1):
            if self.stalemate < level:
                break
            for k, v in rules.items():
                saved.setdefault(k, self.__dict__.get(k, _UNSET))
                setattr(self, k, v)
        self.stalemate_plans = getattr(self, "stalemate_plans", 0) + 1
        return saved

    def _unrelax(self, saved):
        for k, v in saved.items():
            if v is _UNSET:
                self.__dict__.pop(k, None)
            else:
                setattr(self, k, v)
    _head = None

    def _held_rest(self, grid, body, hold, food, info):
        """``(n, -1, d, path)`` for the rest of the previous plan from the current head, or None."""
        h0, path = hold
        head = body[0]
        if head == h0:
            rest = path
        elif head in path:
            rest = path[path.index(head) + 1:]
        else:
            return None
        if not rest or rest[-1] not in food or any(c in food for c in rest[:-1]):
            return None
        d = grid.direction_between(head, rest[0])
        if d is None or d not in info:
            return None
        cur = rest[0]
        for c in rest[1:]:
            if grid.direction_between(cur, c) is None:
                return None
            cur = c
        return (len(rest), -1, d, tuple(rest))

    def _late_fatal_turn(self, grid, body, heading, path) -> int:
        """1 when the first turn of ``path`` lands on a wall, an obstacle or the body if it acts one cell late."""
        n = len(body)
        seg = {c: i for i, c in enumerate(body)}
        prev, cur = heading, body[0]
        for t, c in enumerate(path):
            d = grid.direction_between(cur, c)
            if d is None:
                return 0
            if d != prev:
                ahead = grid.step(cur, prev)
                if ahead is None or ahead in grid.obstacles:
                    return 1
                i = seg.get(ahead)
                return 1 if i is not None and n - i + self._p0 > t + 1 else 0
            prev, cur = d, c
        return 0

    # v14: a food path whose only versions need two turns on back-to-back ticks with a fatal late landing (a dead end,
    # the body or a wall straight after the first turn) is not taken while a robust, tail-safe single step exists:
    # live, the second key waits for the first turn to show and lands a cell late (v12 104212, 104820; v13 105536,
    # three self-traps, all "no alternative" or straight-run paths of this kind). The planner steps instead and plans
    # again next tick.
    FRAGILE_REFUSE = True

    def _refuse_tight(self, grid, body, food, heading, moves, info, growth) -> bool:
        if not (self.FRAGILE_REFUSE and self.FRAGILE) or self._must:
            return False
        return any(info[d]["tail_ok"] and not self._fragile_move(grid, body, self._p0, food, heading, d, growth)
                   for d, *_ in moves)

    def _big(self, grid, body) -> bool:
        free = grid.width * grid.height - len(grid.obstacles)
        return len(body) >= self.BIG_FRAC * free

    @staticmethod
    def _free_area(grid, body) -> int:
        """Cells reachable from the head when every body cell is a wall (no timing)."""
        from collections import deque
        solid = set(body)
        seen = {body[0]}
        q = deque([body[0]])
        while q:
            c = q.popleft()
            for n in grid.open_neighbors(c):
                if n not in seen and n not in solid:
                    seen.add(n)
                    q.append(n)
        return len(seen) - 1

    def _escape_ok(self, grid, eb, ep, ef, growth) -> bool:
        """The v14 enclosure margin for the post-meal snake (see ENCLOSURE)."""
        if not self.ENCLOSURE or self._must or len(eb) < 3:
            return True
        # time-aware reachable area (a body cell is passable once its segment has gone) at least the body length
        if len(_explore(grid, eb, ep, ef, growth=growth).dist) - 1 < len(eb):
            return False
        if self._free_area(grid, eb) >= len(eb) + self.ENCLOSURE_AREA:
            return True
        return _is_safe(grid, eb, ep + self.ENCLOSURE_K, ef, growth)

    def _safe_after(self, grid, eb, ep, ef, growth) -> bool:
        return _is_safe(grid, eb, ep, ef, growth) and self._escape_ok(grid, eb, ep, ef, growth)
    SPEED_STRAIGHT_EXTRA = 2
    SPEED_RUNWAY = 3        # v13: straight cells after a meal while the lightning is active
    speed_mode = False      # set by the caller while the lightning is active

    def _stairs(self, grid, head, heading, path) -> int:
        """Turns on consecutive cells in the first STRAIGHT_LOOK moves of ``path``."""
        seq = [heading]
        cur = head
        for c in path[:self.STRAIGHT_LOOK]:
            d = grid.direction_between(cur, c)
            if d is None:
                break
            seq.append(d)
            cur = c
        return sum(1 for i in range(len(seq) - 2)
                   if seq[i] is not None and seq[i + 1] != seq[i] and seq[i + 2] != seq[i + 1])

    def _straight_path(self, grid, body, heading, target, max_len):
        """Shortest path to ``target`` in which every turn in the first STRAIGHT_LOOK moves is followed by at least
        one straight cell (time-aware body, as in ``_untight_path``), at most ``max_len`` moves, or None."""
        from collections import deque
        n_body = len(body)
        free_at = {c: n_body - i + self._p0 for i, c in enumerate(body)}
        start = (body[0], heading, 2)
        parent = {start: None}
        q = deque([(start, 0)])
        while q:
            st, t = q.popleft()
            if t >= max_len:
                continue
            cell, d, run = st
            for nd in ((d,) + tuple(x for x in DIRECTIONS if x != d) if d is not None else DIRECTIONS):
                if d is not None and nd == d.opposite:
                    continue
                turn = d is not None and nd != d
                if turn and run < 2 and t < self.STRAIGHT_LOOK:
                    continue
                nc = grid.step(cell, nd)
                if nc is None or nc in grid.obstacles or free_at.get(nc, 0) > t + 1:
                    continue
                ns = (nc, nd, (1 if turn else 2) if t + 1 < self.STRAIGHT_LOOK else 2)
                if ns in parent:
                    continue
                parent[ns] = st
                if nc == target:
                    path = []
                    cur = ns
                    while cur is not None and cur != start:
                        path.append(cur[0])
                        cur = parent[cur]
                    return tuple(reversed(path))
                q.append((ns, t + 1))
        return None

    def _straight_alt(self, grid, body, food, info, heading, target, max_len, growth):
        """(first move, path) of a staircase-free path to ``target`` that passes every food-path check, or None."""
        alt = self._straight_path(grid, body, heading, target, max_len)
        if not alt:
            return None
        d2 = grid.direction_between(body[0], alt[0])
        if d2 not in info or not info[d2]["tail_ok"]:
            return None
        if any(c in food for c in alt[:-1]):
            return None             # an earlier food on the way: the plain path is right
        sim = _replay(grid, body, self._p0, food, alt, growth)
        if sim is None or not self._safe_after(grid, *sim, growth):
            return None
        if self.safety and not self._roomy(grid, sim[0], sim[1], growth):
            return None
        if self.EAT_RUNWAY and not self._runway_ok(grid, body, sim[0], sim[1], alt, growth):
            return None
        if self.AVOID_TIGHT and (self._tight_body(grid, body, food, heading, alt, growth) if self.FRAGILE
                                 else self._tight(grid, body[0], heading, alt)):
            return None
        return d2, alt

    # v15: live v14 114209 (L2): just after the lightning the longer straight run after the meal (SPEED_RUNWAY)
    # chose "up" toward the bar (12-15,5) two cells ahead, the recogniser lost the snake for a moment, the turn at
    # (15,6) landed late and the snake hit the bar. A straight-run detour (RUNWAY_LATE_SAFE) is not taken when one
    # of its turns in the first ALT_LATE_CELLS cells would be fatal one cell late.
    ALT_LATE_CELLS = 3

    def _late_fatal_within(self, grid, body, heading, path, cells) -> bool:
        """A turn among the first ``cells`` cells of ``path`` hits a wall, an obstacle or the body one cell late."""
        n = len(body)
        seg = {c: i for i, c in enumerate(body)}
        prev, cur = heading, body[0]
        for t, c in enumerate(path[:cells]):
            d = grid.direction_between(cur, c)
            if d is None:
                return False
            if d != prev:
                ahead = grid.step(cur, prev)
                if ahead is None or ahead in grid.obstacles:
                    return True
                i = seg.get(ahead)
                if i is not None and n - i + self._p0 > t + 1:
                    return True
            prev, cur = d, c
        return False

    def choose_item(self, state: GameState, cell, must: bool = False) -> Plan:
        """Plan to a bonus item as the only target. The straight-run rule is for meals only (a meal spawns
        the next item, which is what blinds the recogniser); picking up an item spawns nothing.

        ``must`` (v14, the triple): the path only has to keep a tail route after the pickup; the safety mode,
        the enclosure margin and the straight-run tie-break do not apply, and the tight-turn preference may not
        make the path longer."""
        from dataclasses import replace as _dc_replace
        keep = self.EAT_RUNWAY, self._must, self.safety, self.STRAIGHT_TIES, self.TIGHT_EXTRA
        self.EAT_RUNWAY = 0
        if must:
            self._must, self.safety, self.STRAIGHT_TIES, self.TIGHT_EXTRA = True, False, False, 0
        try:
            return self.choose(_dc_replace(state, food=frozenset([cell]),
                                           obstacles=frozenset(state.obstacles) - {cell}))
        finally:
            self.EAT_RUNWAY, self._must, self.safety, self.STRAIGHT_TIES, self.TIGHT_EXTRA = keep

    def _food_plan(self, info, moves, d, path, n, note, detour=None):
        if self.PLAN_HOLD and path:
            self._hold = (self._head, tuple(path))
        self._hold_detour = bool(detour if detour is not None else
                                 ("avoids a tight" in note or "straight run after" in note))
        self._cands_from(info, moves, "food path ok", d)
        self.last_mode = "food"
        self.last_detail = f"food at {path[-1]} in {n} steps; tail reachable after eating{note}"
        return Plan(d, path, self.last_detail)

    def _runway_ok(self, grid, body, eb, ep, path, growth) -> bool:
        """After the meal the snake can keep its heading for ``EAT_RUNWAY`` cells."""
        prev = path[-2] if len(path) > 1 else body[0]
        last = grid.direction_between(prev, path[-1])
        if last is None:
            return True
        b, p = eb, ep
        for _ in range(self.EAT_RUNWAY):
            res = _advance(grid, b, p, frozenset(), last, growth)
            if res is None:
                return False
            b, p, _ate = res
        return True

    def _runway_path(self, grid, body, food, info, moves, growth, max_len, heading=None):
        """Shortest tail-safe food path that enters the food from a side with a straight run after it. With
        ``heading`` (v14 RUNWAY_FRAGILE) a path with a tight double turn next to a dead end is skipped."""
        from dataclasses import replace as _dc_replace
        best = None
        for f in food:
            for d_in in DIRECTIONS:
                n_cell = grid.step(f, d_in.opposite)        # approach cell: entering f heading d_in
                if n_cell is None or n_cell in grid.obstacles or n_cell == body[0]:
                    continue
                g2 = _dc_replace(grid, obstacles=grid.obstacles | (food - {n_cell}))
                ex = _explore(g2, body, self._p0, frozenset([n_cell]), food_terminal=True, max_food=1)
                if n_cell not in ex.dist:
                    continue
                path = _reconstruct(ex.parent, body[0], n_cell) + (f,)
                if len(path) > max_len or (best is not None and len(path) >= best[0]):
                    continue
                d = grid.direction_between(body[0], path[0])
                if d is None or d not in info or not info[d]["tail_ok"]:
                    continue
                sim = _replay(grid, body, self._p0, food, path, growth)
                if sim is None:
                    continue
                eb, ep, ef = sim
                if not self._safe_after(grid, eb, ep, ef, growth) or not self._runway_ok(grid, body, eb, ep, path, growth):
                    continue
                if heading is not None and self._tight_body(grid, body, food, heading, path, growth):
                    continue
                if self.RUNWAY_LATE_SAFE and heading is not None and self._late_fatal_within(grid, body, heading, path,
                                                                                              self.ALT_LATE_CELLS):
                    continue
                best = (len(path), d, path)
        return best

    def _cands_from(self, info, moves, note, chosen):
        rows = []
        for d, *_ in moves:
            fi = info[d]
            rows.append([d.value, [min(fi["fd"], 9999), fi["area"], fi["tail_d"]],
                         (note + " *" if d == chosen else ("tail ok" if fi["tail_ok"] else "tail lost"))])
        self.last_candidates = rows[:4]


def choose_move_v1(state: GameState, planner: Optional[FlowPlanner] = None) -> Plan:
    """Functional wrapper (a fresh planner unless one is given)."""
    return (planner or FlowPlanner()).choose(state)
