"""Script mode for IQOS Flow: one decision per server tick from exact state, through the same planner as vision.

What the vision path has to estimate and this path reads:

* tick and phase: every ``gameTick`` *is* the phase; ``tickMs`` is in the message. A key sent on receipt of tick k
  acts on tick k+1 when it reaches the server within tickMs - (one-way latency), as a human's would.
* the direction the server moves in (``gameTick.direction``): a turn is confirmed or not, never "seen".
* item kind, position, spawn time and the removal event (``superFoodExpired``): lifetime is measured, not guessed.
* true length (the server's ``snake`` array) and exact score / combo slots / triples eaten.
* no display freeze: the socket stream does not depend on the canvas being painted or captured.

The client (club_static_js_3001 module 70159, class zt) keeps up to two pending turns and sends a turn only after
the server confirmed the previous one (``inFlight``); a turn opposite to the head's last real step waits, a
reversal of the confirmed direction is dropped. The bot mirrors that queue: it never presses a key the client
would drop, and it plans from the state after the turn(s) already in flight.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .. import flow_simple as fs
from .flow_state import COLS, ROWS, FlowDirectState

OPP = {"u": "d", "d": "u", "l": "r", "r": "l"}


@dataclass
class DirectDecision:
    key: Optional[str]                  # letter to press now ("u" "r" "d" "l") or None
    reason: str
    plan: Optional[fs.SimplePlan] = None
    forced: Tuple[str, ...] = ()        # turns in flight the plan started after
    tick_index: int = 0


@dataclass
class _Press:
    letter: str
    at: float
    seen_sent: bool = False             # the client's changeDirection for it was observed
    tick: int = 0                       # the server tick index the key was pressed on
    outside: bool = False               # v19.12: not the bot's (a changeDirection no bot press explains)


@dataclass
class DirectStats:
    decisions: int = 0
    keys: int = 0
    confirmed_on_time: int = 0          # acted on the tick after the one it was pressed on (as planned)
    confirmed_late: int = 0             # acted a tick (or more) later than that
    lost: int = 0                       # never sent by the client / never confirmed
    plan_ms: List[float] = field(default_factory=list)
    restart_abandon: int = 0            # v19.11: restart-gate verdicts (one per round)
    restart_keep: int = 0
    abandon_ticks: int = 0              # decisions made while abandoning
    crash_keys: int = 0                 # turns pressed to reach a fatal cell
    t10_noguard: int = 0                # v19.12: plans made without the level-end meal guard (10 triples eaten)
    landing_straight: int = 0           # v19.12 LANDING_CHECK: a turn landing on a fatal cell on time -> straight on
    landing_swapped: int = 0            #   ... -> the other turn instead
    landing_kept: int = 0               #   ... every move fatal: the planner's turn kept
    outside_inputs: int = 0             # v19.12 OUTSIDE_INPUT: changeDirection sends no bot press explains
    freeze_targets: int = 0             # v19.13 FREEZE_TAKE: plans that route to the snowflake
    food_first: int = 0                 # v19.13 FOOD_FIRST: plans that eat the food before the item
    loop_breaks: int = 0                # v19.13 LOOP_BREAK: plans made again without turn pairs
    stall_late: int = 0                 # v19.13 STALL_LATE: decisions planned late-safe after a tick gap


class DirectFlowController:
    """Feed it every message (``on_message``); it returns a decision after each new server tick."""

    # Strategy switches mirror the vision controller's (read from Controller at decision time when available),
    # so both modes play the same game plan; script mode only removes perception.
    MIRROR_CONTROLLER_POLICY = True
    COMBO50 = True                       # Controller.COMBO50_V196
    T10_SURVIVE = True                   # Controller.T10_SURVIVE_V196 (and not PLAY_ON_V199)
    SURVIVE_COMBO = True                 # Controller.SURVIVE_COMBO_V199
    TRIPLE_CAP = 10
    # v19.12: after
    # the round's 10th triple Script mode keeps playing as before T10 (food and every item, shortest route, the
    # planner's normal room / tail checks and LANDING_CHECK_V1912), whatever the vision controller's T10 policy is
    # (Controller.T10_SURVIVE_V196 / PLAY_ON_V199 stay vision's: their freeze-model gate does not apply here). v19.11b
    # mirrored T10 survive: food blocked, so no item ever spawned again, and a 22-48-move tail loop for the rest of the
    # game. No length cap (Controller.PLAYON_MAXLEN_V1910 is not mirrored: a food stop is the same loop).
    # OFF by default: the v19.12 sim gate (section 6.3; Script-like config, seeds
    # 100-199) completed 40/100 with play-on vs 73/100 with survive (33 T10 rounds lost, mostly L5 bars / body with a
    # long snake); the gate allowed at most -2. Off = the vision policy mirrored, as v19.11b.
    T10_PLAY_ON = False
    # v19.13: with T10_PLAY_ON, the post-T10 plans are flow_simple play-on plans (plan(playon=True): late-safe legs,
    # more end slack, a late-safe fallback that heads for the target instead of looping on the tail). Off: v19.12's
    # play-on (the pre-T10 planner unchanged).
    PLAYON_SAFE_V1913 = True
    # v19.12: ``careful`` plans (Controller.CAREFUL_T10_V1910, on with PLAY_ON_V199 in vision) are never made here:
    # they detour around turn pairs / exact-tick turns, a vision timing hedge Script mode's exact timing does not need.
    CAREFUL_T10 = False
    # v19.12: a changeDirection the page sends that no bot press explains (someone at the keyboard; live round 59 died
    # to one: the client queued an outside "left" 8 ms before the tick at the (0, 0) corner and dropped the bot's "r"
    # as its reversal) joins the key queue as a press on the current tick: forced_moves, the planner and the landing
    # check all walk it, and the runner logs an ``outside_input`` note and says "manual input detected".
    OUTSIDE_INPUT_V1912 = True
    LOST_RECALL_S = 1.0                  # a bot press dropped as lost this recently still explains a late send
    # Planning switches available only with exact state (off until validated live, see the report):
    DIRECT_MIN_GAP: Optional[int] = None  # 1: back-to-back turns are ordinary moves (the client queues the second)
    DIRECT_HELMET_WRAP = False           # plan through the border while the helmet has > path time left
    PAIR_START = True                    # the walked state's last turn (a queued key) may be the first of a pair
    # v19.13 (live: one round circled the food for 26.7 s; v19.11b: 5 loops of
    # 15-48 s): the bot's own key that just acted on time (confirmed this tick, one tick after its press) may also be
    # the first of a pair. Script mode presses one key per decision and decides every tick, so the pair's second key
    # is pressed now and acts on the next step (94.8 % live); flow_simple's K2-late copy check (PAIR_K2LATE_V199)
    # still refuses a pair whose second key arriving one step late would be fatal. Before: pair_start only while the
    # first key was still in flight, so the planner refused the second turn, went straight and planned a new pair.
    PAIR_LANDED_V1913 = True
    # v19.13 backstop: the same (head, heading, first target) planned again LOOP_MIN_MOVES or more head moves later with
    # no meal in between (a lap) -> plan this tick with free pairs off (fs.FREE_PAIR_TP), and note "loop_break". (Two
    # decisions on one head, e.g. foodEaten then gameTick, are not a lap.)
    LOOP_BREAK_V1913 = True
    # v19.13 (harness seed 162): a server stall ends with its tick and, 20-60 ms later, a catch-up tick that does not
    # read the inbox (live Script: 173 of 239 gaps > 300 ms were followed by a < 60 ms tick). A key decided on the
    # stall's last tick then acts one cell late; a turn next to a barrier went into it. On: the first decision after a
    # tick gap > STALL_GAP_X ticks plans with flow_simple plan(late_safe=True).
    STALL_LATE_V1913 = True
    STALL_GAP_X = 1.5
    LOOP_MIN_MOVES = 4
    # v19.13: notes for the recording (runner): landing-check vetoes, keyless straight-on decisions whose plan changed
    # target or grew by 2+ moves, loop breaks. (at, kind, fields), the last 64; note_count grows forever.
    NOTES_V1913 = True
    MAX_QUEUE = 2                        # the client's pendingDirections limit
    SENT_SEEN_S = 0.20                   # an outgoing changeDirection must show within this (when observable)
    LOST_TICKS = 2.5                     # unconfirmed this many ticks after the press: lost
    # Key lead: the ticks a key needs beyond the next one. Script mode sees exactly which tick each key acted on;
    # when most recent keys acted a tick late (one-way latency + client frame > tickMs / 2), the plan starts from the
    # cell where a key pressed now will act instead of the next one.
    # v19.12: off, i.e. a fixed lead of 0. Live v19.11b: over 91 % of
    # keys act on the next tick; the learned lead 1 (mostly taught by event-stamped keys, see
    # FlowDirectState.STEP_AHEAD_V1912) made every turn land one cell early, 8 of the session's 10 accidental deaths.
    LEAD_LEARN = False
    LEAD_MAX = 1
    LEAD_WINDOW = 8
    # v19.11: the v19.10 restart gate on exact server numbers (FlowDirectState.restart_verdict). Mirrors
    # Controller.RESTART_GATE_V1910 / RESTART_LOG_V1910 when MIRROR_CONTROLLER_POLICY; the threshold is the vision
    # one (settings.json snake_restart_threshold, else flow_combo.RESTART_THR_V1910), read once per round.
    RESTART_GATE = True
    RESTART_LOG = True
    # v19.12: before every planned turn is pressed, its on-time landing (lead 0, after the keys in flight) is checked
    # against walls (unless the helmet is on), bars and body cells that will not have moved by then; a fatal landing
    # goes straight on instead (when straight is safe; else the other turn when that is safe; else the planner's
    # turn is kept). The restart gate's deliberate crash keys are not checked. Off: v19.11.
    LANDING_CHECK_V1912 = True
    # v19.13: a round abandoned at its first triple's spawn (FlowDirectState.RESTART_AT_SPAWN_V1913) crashes by a way
    # that does not cross the triple (it is left on the board); with no such way, the plain nearest crash.
    CRASH_AVOID_TRIPLE_V1913 = True
    # v19.13: before the round's first triple, items left on the board block every spawn
    # (spawns only on an empty board). Scissors and helmets are targets already (both modes); +10s stay skipped while
    # the x50 combo is open (COMBO50: a +10 among the first three extras kills the x2). The snowflake was an obstacle:
    # on, it is a target when reaching it plus its freeze is shorter than the block it would leave: route moves x tick
    # + FREEZE_S + FREEZE_TAKE_MARGIN_S < its remaining life (and the level clock has that time plus 2 s). Off: v19.12.
    FREEZE_TAKE_V1913 = True
    FREEZE_S = 5.0                       # slowDown duration (the server's item definition: 5000 ms)
    FREEZE_TAKE_MARGIN_S = 0.5
    # v19.13: no key while the snake is frozen (activeEffects.slowDown): a key sent then is applied when the freeze
    # ends, long after the bot counted it lost. The first move after a freeze is straight on (a snowflake target needs
    # that move to be safe: flow_simple._end_ok). Off: v19.12 (keys as usual).
    FREEZE_HOLD_V1913 = True
    # v19.13: before the round's first triple is eaten, plan "food, then the item" when the
    # food is on a shortest walk to the item (flow_simple.FOOD_FIRST_V1913 / FOOD_FIRST_EXTRA): +1 point per such card.
    # Off: v19.12 (the item first; the legs step around the food).
    FOOD_FIRST_V1913 = True

    def __init__(self, state: Optional[FlowDirectState] = None, observes_outgoing: bool = False,
                 clock=time.monotonic):
        self.state = state or FlowDirectState()
        self.observes_outgoing = observes_outgoing
        self.clock = clock
        self.queue: List[_Press] = []
        self.stats = DirectStats()
        self._decided_tick = -1
        self.delays: List[int] = []         # ticks from press to the tick it acted on (1 = on time)
        self.lead = 0
        self.verdict = None                 # v19.11: (round_no, verdict, projection, why, at) once decided
        self.verdicts: List[tuple] = []     # every round's verdict (diagnostics, status line), the last 32
        self.verdict_count = 0              # v19.12: verdicts ever made (the runner logs on growth; verdicts is capped)
        self.outside_log: List[tuple] = []  # v19.12: (at, letter, tick_index) of outside presses, the last 32
        self.outside_count = 0              # v19.12: outside presses ever seen (the runner logs on growth)
        self._lost_recent: List[_Press] = []
        self._thr = None                    # (round_no, threshold)
        self._k1_landed = -1                # v19.13 PAIR_LANDED: the tick on which the bot's key acted on time
        self._loop_seen: dict = {}          # v19.13 LOOP_BREAK: (head, heading, target) -> move count, since the last meal
        self._loop_moves = 0                # head moves seen (a decision on the same head is not a new move)
        self._loop_head = None
        self._loop_mark = None              # (round_no, level, total_score) of that set
        self._prev_plan = None              # v19.13 notes: (first target, moves) of the last plan
        self.notes: List[tuple] = []        # v19.13: (at, kind, fields)
        self.note_count = 0

    # -- policy ------------------------------------------------------------------------------------------------
    def _policy(self):
        combo50, t10, surv_combo = self.COMBO50, self.T10_SURVIVE, self.SURVIVE_COMBO
        if self.MIRROR_CONTROLLER_POLICY:
            try:
                from ..controller import Controller as C
                combo50 = bool(C.COMBO50_V196)
                t10 = bool(C.T10_SURVIVE_V196 and not getattr(C, "PLAY_ON_V199", False))
                surv_combo = bool(getattr(C, "SURVIVE_COMBO_V199", True))
            except Exception:
                pass
        if self.T10_PLAY_ON:
            t10 = False                     # v19.12: Script mode plays on after T10
        return combo50, t10, surv_combo

    def t10_state(self) -> bool:
        """The round's end game: 10 triples eaten, or (FlowDirectState.T10_SPAWNS_V1913) 10 spawned and none left on
        the board (the server's superFoodCounts: a missed triple is burned, no 11th can come)."""
        st = self.state
        return bool(st.triples_eaten >= self.TRIPLE_CAP or st.t10)

    def modes(self):
        """(skip kinds, survive) from exact round state; same meaning as Controller._v196_modes."""
        combo50, t10, surv_combo = self._policy()
        st = self.state
        combo = st.combo_state()
        skip = frozenset({"extra10"}) if combo50 and combo in ("empty", "open") else frozenset()
        survive = bool(t10 and self.t10_state())
        if survive and surv_combo and combo == "open":
            survive = False
        return skip, survive

    # -- v19.11 restart gate ----------------------------------------------------------------------------------------
    def _gate_switches(self):
        gate, log = self.RESTART_GATE, self.RESTART_LOG
        if self.MIRROR_CONTROLLER_POLICY:
            try:
                from ..controller import Controller as C
                gate = bool(C.RESTART_GATE_V1910)
                log = bool(getattr(C, "RESTART_LOG_V1910", log))
            except Exception:
                pass
        return gate, log

    def restart_threshold(self):
        """The vision gate's threshold: settings.json snake_restart_threshold, else flow_combo.RESTART_THR_V1910
        (read once per round)."""
        rn = self.state.round_no
        if self._thr is None or self._thr[0] != rn:
            from .. import flow_combo as fc
            thr = fc.RESTART_THR_V1910
            try:
                from ..appinfo import snake_restart_threshold
                v = snake_restart_threshold()
                if v is not None:
                    thr = v
            except Exception:
                pass
            self._thr = (rn, thr)
        return self._thr[1]

    def _restart_gate(self, now: float) -> Optional[DirectDecision]:
        """A decision while the round is being abandoned, else None. Abandon: go straight into the nearest wall, bar
        or still-occupied body cell, or turn toward one (Controller._v1910_crash_dir: a turn counts at the worse of
        its on-time and one-tick-late landings). The helmet (exact ms from activeEffects) makes walls passable: then
        only bars and the body count. The round ends on the server's levelEnded; the restart is ScriptRestart's."""
        gate, log = self._gate_switches()
        if not (gate or log):
            return None
        st = self.state
        if self.verdict is None or self.verdict[0] != st.round_no:
            v, proj, why = st.restart_verdict(self.restart_threshold())
            if v is None:
                return None
            self.verdict = (st.round_no, v, proj, why, now)
            self.verdicts.append((st.round_no, v, proj, why, bool(gate)))
            del self.verdicts[:-32]
            self.verdict_count += 1
            setattr(self.stats, "restart_" + v, getattr(self.stats, "restart_" + v) + 1)
        _, v, proj, why, _t0 = self.verdict
        if v != "abandon" or not gate:
            return None
        self.stats.abandon_ticks += 1
        tag = f"restart gate: {why}; ending the round"
        if self.queue:
            return DirectDecision(None, tag + " · key in flight", None, (), st.tick_index)
        body = st.snake
        if len(body) < 2 or st.direction is None:
            return DirectDecision(None, tag, None, (), st.tick_index)
        from ..controller import Controller
        soft = st.effect_left_s("shield", now) > 0.0
        avoid = frozenset({st.item.cell}) if (self.CRASH_AVOID_TRIPLE_V1913 and st.triple_on_board()) else frozenset()
        d, k, _cells = Controller._v1910_crash_dir(COLS, ROWS, body, st.direction, st.obstacles, soft, avoid)
        if d is None and avoid:
            d, k, _cells = Controller._v1910_crash_dir(COLS, ROWS, body, st.direction, st.obstacles, soft)
        if d is None:
            return DirectDecision(None, tag + " · no fatal cell in reach (helmet): straight on", None, (),
                                  st.tick_index)
        if d == st.direction:
            return DirectDecision(None, tag + f" · straight on into a fatal cell in {k} moves", None, (),
                                  st.tick_index)
        if st.moved is not None and d == OPP.get(st.moved):
            return DirectDecision(None, tag + " · turn would reverse the last step", None, (), st.tick_index)
        self.stats.crash_keys += 1
        return DirectDecision(d, tag + f" · turn {d}: fatal cell in {k} moves", None, (), st.tick_index)

    # -- key bookkeeping ---------------------------------------------------------------------------------------
    def note_pressed(self, letter: str, at: Optional[float] = None) -> None:
        self.queue.append(_Press(letter, self.clock() if at is None else at, tick=self.state.tick_index))
        self.stats.keys += 1

    def _learn(self, delay: int) -> None:
        self.delays.append(delay)
        del self.delays[:-self.LEAD_WINDOW]
        if self.LEAD_LEARN and len(self.delays) >= 3:
            late = sum(1 for d in self.delays if d >= 2)
            self.lead = min(self.LEAD_MAX, 1) if late * 2 > len(self.delays) else 0

    def _settle_queue(self, now: float) -> None:
        st = self.state
        tick_s = st.tick_ms / 1000.0
        if self.observes_outgoing and st.last_sent is not None:
            for p in self.queue:
                if not p.seen_sent and p.letter == st.last_sent[0] and st.last_sent[1] >= p.at - 0.005:
                    p.seen_sent = True
        while self.queue and self.queue[0].letter == st.direction and st.tick_index > self.queue[0].tick:
            p = self.queue.pop(0)
            if p.outside:
                continue                    # v19.12: not the bot's key: no delay statistics
            delay = st.tick_index - p.tick
            if delay == 1 and not self.queue:
                self._k1_landed = st.tick_index     # v19.13 PAIR_LANDED: it turned the head on the step just made
            else:
                self._k1_landed = -1
            if delay <= 1:
                self.stats.confirmed_on_time += 1
            else:
                self.stats.confirmed_late += 1
            self._learn(delay)
        keep = []
        for p in self.queue:
            age = now - p.at
            lost = age > self.LOST_TICKS * tick_s + 0.1 + self.lead * tick_s
            if self.observes_outgoing and not p.seen_sent and age > self.SENT_SEEN_S:
                lost = True
            if lost:
                if not p.outside:
                    self.stats.lost += 1
                    self._lost_recent.append(p)
            else:
                keep.append(p)
        self.queue = keep
        self._lost_recent = [p for p in self._lost_recent[-8:] if now - p.at <= self.LOST_RECALL_S]

    def _outside_input(self, at: float) -> bool:
        """v19.12: the changeDirection just observed (state.last_sent): True when no bot press explains it; it is then
        queued as an outside press (after the presses already sent, before those the client still holds)."""
        st = self.state
        letter = st.last_sent[0]
        for p in self.queue:
            if not p.outside and not p.seen_sent and p.letter == letter and at >= p.at - 0.005:
                return False
        for p in self._lost_recent:
            if p.letter == letter and at >= p.at - 0.005:
                self._lost_recent.remove(p)     # a late send of a bot key counted lost: it is in flight after all
                p.seen_sent = True
                self.stats.lost = max(0, self.stats.lost - 1)
                i = sum(1 for q in self.queue if q.seen_sent)
                self.queue.insert(i, p)
                return False
        if not st.running:
            return False
        i = sum(1 for q in self.queue if q.seen_sent)
        self.queue.insert(i, _Press(letter, at, seen_sent=True, tick=st.tick_index, outside=True))
        self.stats.outside_inputs += 1
        self.outside_count += 1
        self.outside_log.append((at, letter, st.tick_index))
        del self.outside_log[:-32]
        return True

    def forced_moves(self, lead: Optional[int] = None):
        """The server moves before a key pressed now can act: queued turns on their expected ticks (one per tick,
        the client sends the next only after the previous is confirmed), straight on otherwise. ``lead``: the
        learned one by default (0 for the on-time landing check)."""
        st = self.state
        lead = self.lead if lead is None else lead
        cur, hd = st.tick_index, st.direction
        acts, t = {}, cur
        for p in self.queue:
            a = max(p.tick + 1 + lead, t + 1)
            acts[a] = p.letter
            t = a
        mine = max(cur + 1 + lead, t + 1)
        moves = []
        for k in range(cur + 1, mine):
            hd = acts.get(k, hd)
            moves.append(hd)
        return tuple(moves)

    # -- messages ----------------------------------------------------------------------------------------------
    def on_message(self, msg: dict, at: Optional[float] = None, outgoing: bool = False) -> Optional[DirectDecision]:
        at = self.clock() if at is None else at
        ev = self.state.feed(msg, at, outgoing=outgoing)
        if outgoing:
            outside = (self.OUTSIDE_INPUT_V1912 and self.observes_outgoing and ev == "changeDirection"
                       and self.state.last_sent is not None and self.state.last_sent[1] == at
                       and self._outside_input(at))
            self._settle_queue(at)
            if outside and self.state.running and not any(not p.outside and p.tick >= self.state.tick_index
                                                          for p in self.queue):
                self._decided_tick = -1     # plan again around the outside press (no bot key out this step)
                return self.decide(at)
            return None
        if ev in ("levelPrepared", "levelEnded", "sessionReplaced"):
            self.queue.clear()
            self._decided_tick = -1
            return None
        if ev == "gameTick" and self.state.running:
            if self.state.ahead_confirmed and (not self.queue or self.queue[-1].tick < self.state.tick_index):
                # v19.12: this tick's step was decided on its event already; with no key out for it, decide again
                # with the tick's fields (effects, clock); a key that went out keeps the step decided
                self._decided_tick = -1
            return self.decide(at)
        if ev in ("foodEaten", "superFoodEaten", "superFoodExpired") and self.state.running:
            # targets changed between ticks: decide again for the same tick if no key went out for it yet
            if not self.queue or self.queue[-1].tick < self.state.tick_index:
                self._decided_tick = -1
                return self.decide(at)
        return None

    # -- decision ----------------------------------------------------------------------------------------------
    def _vision_inputs(self, now: float, survive: bool):
        """fix1: the planner inputs the vision controller adds (Controller._v19_plan), from exact state:
        ``clock_left`` only inside end_meal_w() + 8 s (vision: _v192_clock_left, else None; v19.12: None once the
        round's 10 triples are eaten, as Controller._v1912_clock), ``boost`` while the
        lightning runs (flow_simple.BOOST_STRICT_V1910 / BOOST_FB_LATE_V1910), ``careful`` (CAREFUL_T10_V1910 with
        PLAY_ON_V199 after the round's 10th triple)."""
        st = self.state
        clk = st.clock_left(now)
        if clk is not None and clk > fs.end_meal_w() + 8.0:
            clk = None
        if clk is not None and fs.END_MEAL_TIGHT_V1912 and self.t10_state():
            clk = None          # v19.12: no level-end meal guard once the round's 10 triples are eaten
            self.stats.t10_noguard += 1
        boost = bool((getattr(fs, "BOOST_STRICT_V1910", False) or getattr(fs, "BOOST_FB_LATE_V1910", False))
                     and st.effect_left_s("speedBoost", now) > 0.0)
        careful = False
        if self.MIRROR_CONTROLLER_POLICY:
            try:
                from ..controller import Controller as C
                careful = bool(self.CAREFUL_T10 and getattr(C, "CAREFUL_T10_V1910", False)
                               and getattr(C, "PLAY_ON_V199", False)
                               and not survive and self.t10_state())
            except Exception:
                careful = False
        return clk, boost, careful

    def _walk(self, body, heading, forced, edibles):
        """The body after the turns already in flight (each one is the next server move). None on a collision."""
        board = fs.Board(COLS, ROWS, self.state.obstacles)
        r = fs.simulate(board, body, 0, list(forced), dict(edibles))
        if r is None:
            return None
        b, grow, eaten = r
        return b, forced[-1], grow, {c for _, c, _ in eaten}

    def decide(self, now: Optional[float] = None) -> DirectDecision:
        now = self.clock() if now is None else now
        st = self.state
        if not st.running:
            return DirectDecision(None, f"not running ({st.phase})")
        if st.tick_index == self._decided_tick:
            return DirectDecision(None, "already decided this tick", tick_index=st.tick_index)
        self._decided_tick = st.tick_index
        self._settle_queue(now)
        self.stats.decisions += 1
        g = self._restart_gate(now)
        if g is not None:
            return g
        heading = st.direction
        body = st.snake
        forced = self.forced_moves()
        items, life = st.items(now), st.life(now)
        foods = (st.food,) if st.food else ()
        edibles = dict(items)
        for f in foods:
            edibles.setdefault(f, "food")
        grow = 0
        if forced:
            w = self._walk(body, heading, forced, edibles)
            if w is not None:
                body, heading, grow, gone = w
                items = {c: k for c, k in items.items() if c not in gone}
                life = {c: v for c, v in life.items() if c not in gone}
                foods = tuple(f for f in foods if f not in gone)
            else:
                forced = ()
        skip, survive = self.modes()
        tick_s = st.tick_ms / 1000.0
        if self.FREEZE_HOLD_V1913 and st.effect_left_s("slowDown", now) > 0.0:
            return DirectDecision(None, "frozen (snowflake): no key until it ends", None, forced, st.tick_index)
        shield_left = st.effect_left_s("shield", now)
        wrap = bool(self.DIRECT_HELMET_WRAP and shield_left > tick_s * (len(body) + 4))
        clk, boost, careful = self._vision_inputs(now, survive)
        take_freeze = self._take_freeze(body, heading, grow, items, life, tick_s, survive, now)
        playon = bool(self.T10_PLAY_ON and self.PLAYON_SAFE_V1913 and not survive and self.t10_state())
        food_first = bool(self.FOOD_FIRST_V1913 and not survive and st.t1 is None and not st.triples_eaten)
        stall = bool(self.STALL_LATE_V1913 and st.tick_gaps and st.tick_gaps[-1] > self.STALL_GAP_X * tick_s)
        if stall:
            self.stats.stall_late += 1
        pair_start = bool(self.PAIR_START and ((forced and forced[-1] != st.direction)
                                               or (self.PAIR_LANDED_V1913 and not forced
                                                   and self._k1_landed == st.tick_index)))
        kw = dict(obstacles=st.obstacles, food=foods, items=items, level=st.level,
                  grow=grow, wrap=wrap, tick_s=tick_s, life=life, min_gap=self.DIRECT_MIN_GAP,
                  soft_walls=shield_left > tick_s, clock_left=clk, skip_kinds=skip,
                  survive=survive, pair_start=pair_start,
                  boost=boost, careful=careful, take_freeze=take_freeze, playon=playon, late_safe=stall,
                  food_first=food_first)
        t0 = time.perf_counter()
        p = fs.plan(COLS, ROWS, body, heading, **kw)
        if self.LOOP_BREAK_V1913 and p.targets and body:
            mark = (st.round_no, st.level, st.total_score)
            if mark != self._loop_mark:
                self._loop_mark, self._loop_seen = mark, {}
            here = (st.round_no, st.level, tuple(st.snake[0]) if st.snake else None)
            if here != self._loop_head:
                self._loop_head = here
                self._loop_moves += 1
            key = (tuple(body[0]), heading, tuple(p.targets[0]))
            at = self._loop_seen.get(key)
            if at is not None and self._loop_moves - at >= self.LOOP_MIN_MOVES:
                was = fs.FREE_PAIR_TP
                fs._set_free_pair(False)
                try:
                    p2 = fs.plan(COLS, ROWS, body, heading, **kw)
                finally:
                    fs._set_free_pair(was)
                if p2.direction is not None and p2.mode == "route" and p2.safe:
                    p = p2
                    p.reason = "loop break (no turn pairs): " + p.reason
                    self.stats.loop_breaks += 1
                    self._note(now, "loop_break", head=list(body[0]), heading=heading, target=list(key[2]),
                               level=st.level)
                self._loop_seen = {}
            elif at is None:
                self._loop_seen[key] = self._loop_moves
        self.stats.plan_ms.append((time.perf_counter() - t0) * 1000.0)
        if food_first and len(p.kinds) > 1 and p.kinds[0] == "food":
            self.stats.food_first += 1
        if take_freeze and p.kinds and p.kinds[-1] == "freeze":
            self.stats.freeze_targets += 1
        del self.stats.plan_ms[:-256]
        d = p.direction
        last = forced[-1] if forced else st.direction
        prev, self._prev_plan = self._prev_plan, ((p.targets[0] if p.targets else None), len(p.path))
        if d is None:
            return DirectDecision(None, "no legal move: " + p.reason, p, forced, st.tick_index)
        if d == last:
            if (prev is not None and p.targets and prev[0] is not None and prev[0] in edibles
                    and (prev[0] != p.targets[0] or len(p.path) >= prev[1] + 1)):
                # v19.13: a keyless step whose plan changed target or got 2+ moves longer (expected: one shorter)
                self._note(now, "straight_replan", head=list(body[0]), heading=heading, moves=len(p.path),
                           before=prev[1], target=list(p.targets[0]), same_target=prev[0] == p.targets[0],
                           why=p.reason[:80])
            return DirectDecision(None, "straight on: " + p.reason, p, forced, st.tick_index)
        if d == OPP.get(last):
            return DirectDecision(None, "reversal (the client drops it)", p, forced, st.tick_index)
        if len(self.queue) >= self.MAX_QUEUE:
            return DirectDecision(None, "client queue full", p, forced, st.tick_index)
        if self.LANDING_CHECK_V1912:
            kept = self.stats.landing_kept
            chk = self._landing_check(d, shield_left > tick_s, now)
            if chk is not None:
                self._note(now, "landing_veto", turn=d, head=list(body[0]), heading=heading, key=chk[0],
                           why=chk[1].split(";")[-1].strip(" ·"))
                return DirectDecision(chk[0], chk[1] + p.reason, p, forced, st.tick_index)
            if self.stats.landing_kept > kept:
                self._note(now, "landing_veto", turn=d, head=list(body[0]), heading=heading, key=d,
                           why="every move fatal on time: the planned turn kept")
        return DirectDecision(d, p.reason, p, forced, st.tick_index)

    def _note(self, at, kind, **fields):
        """v19.13 NOTES_V1913: a note the runner writes into the recording."""
        if not self.NOTES_V1913:
            return
        self.notes.append((at, kind, fields))
        del self.notes[:-64]
        self.note_count += 1

    def _take_freeze(self, body, heading, grow, items, life, tick_s, survive, now) -> bool:
        """v19.13 FREEZE_TAKE_V1913: is the snowflake on the board a target for this plan?"""
        st = self.state
        if not self.FREEZE_TAKE_V1913 or survive or st.t1 is not None or st.t1_spawn is not None:
            return False
        if st.triples_eaten or not body:
            return False
        cell = next((c for c, k in items.items() if k == "freeze"), None)
        if cell is None:
            return False
        left = life.get(cell)
        if left is None:
            return False
        r = fs.leg(fs.Board(COLS, ROWS, st.obstacles), tuple(body), grow, heading, fs.start_gap(tuple(body), heading),
                   cell)
        if r is None:
            return False
        need = len(r[0]) * max(tick_s, 0.05) + self.FREEZE_S + self.FREEZE_TAKE_MARGIN_S
        clk = st.clock_left(now)
        if clk is not None and clk < need + 2.0:
            return False
        return need < left

    # -- v19.12 landing check ------------------------------------------------------------------------------------
    def _on_time_walk(self, now: float):
        """(body, grow, edibles, heading) after the keys in flight at lead 0: the state a key pressed now turns from;
        None when the walk collides."""
        st = self.state
        edibles = dict(st.items(now))
        if st.food:
            edibles.setdefault(st.food, "food")
        body, grow, heading = st.snake, 0, st.direction
        forced = self.forced_moves(lead=0)
        if forced:
            r = fs.simulate(fs.Board(COLS, ROWS, st.obstacles), body, 0, list(forced), dict(edibles))
            if r is None:
                return None
            body, grow, eaten = r
            heading = forced[-1]
            gone = {c for _, c, _ in eaten}
            edibles = {c: k for c, k in edibles.items() if c not in gone}
        return body, grow, edibles, heading

    def landing_fatal(self, d: str, soft: bool, now: float) -> Optional[bool]:
        """Is the move ``d`` fatal where a key pressed now acts (lead 0)? None: the on-time state is unknown."""
        w = self._on_time_walk(now)
        if w is None or not w[0]:
            return None
        body, grow, edibles, _h = w
        board = fs.Board(COLS, ROWS, self.state.obstacles, wrap=soft)
        return fs.simulate(board, body, grow, [d], edibles) is None

    def _landing_check(self, d: str, soft: bool, now: float):
        """None to press ``d``; else (key or None, reason prefix)."""
        w = self._on_time_walk(now)
        if w is None or not w[0] or w[3] is None:
            return None
        body, grow, edibles, heading = w
        board = fs.Board(COLS, ROWS, self.state.obstacles, wrap=soft)

        def ok(m):
            return fs.simulate(board, body, grow, [m], edibles) is not None
        if ok(d):
            return None
        if ok(heading):
            self.stats.landing_straight += 1
            return None, f"landing check: {d} lands on a fatal cell on time; straight on · "
        other = OPP.get(d)                  # d is a turn: its opposite is the other turn
        reverses = not self.queue and self.state.moved is not None and other == OPP.get(self.state.moved)
        if ok(other) and not reverses:
            self.stats.landing_swapped += 1
            return other, f"landing check: {d} lands on a fatal cell on time; {other} instead · "
        self.stats.landing_kept += 1
        return None
