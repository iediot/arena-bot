"""Snake v18.4: the v18.3 wall-death fixes of

1. controller PENDING_HOLD_ESCAPE_V18E: the straight key while the server holds the fatal move of the turn in flight.
2. flow_timing CORNER_ANCHOR_V18E: a corner-lag heading read does not move the arrival anchor.
3. flow_core RECHECK_VALIDATE_V18E: a re-check route is taken only when it is still kept one cell later.
Each switch is tested on and off."""
import os
import sys
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)
from types import SimpleNamespace as NS

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot import controller as C, flow_core, flow_timing as FT  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.dispatch import should_send  # noqa: E402
from arena_bot.flow_core import FlowCore, step  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402

BAR = (14, 12)
ESC = "Hold escape · the turn in flight is fatal"


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def gs(snake, food=(), obst=(), heading=D.DOWN, frozen=False, frozen_s=0.0):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading, display_frozen=frozen,
                     frozen_s=frozen_s)


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=NS(progress=0.0, head=NS(u=0.0, v=0.0))),
                   input_delay_ms=0)
    c.timing.store = None
    c._flow_v18a_switches()
    c.timing._tick, c.timing.level_samples = 160.0, 50
    return c


def body(y, n=5):
    return [(13, y - k) for k in range(n)]


class HoldCase:
    """Live v18.3 230217 (L4): heading down column 13, a bar at (14, 12); the 'r' planned for (13, 13) acted one cell
    early, at (13, 12), and the server held the move for its grace while the bot waited for the acknowledgement."""

    def __init__(self, bar=True, key_lead=0.05, frozen=False, still=6, then=None, food=((13, 13),), key=D.RIGHT,
                 obst=(), stop=12, planned=None, still_pg=-0.1):
        self.c = c = ctrl()
        self.obst = ({(14, stop)} if bar else set()) | set(obst)
        self.food = food
        self.t = 10.0
        self.decs = []
        for y in range(stop - 6, stop):
            for pg in (-0.4, -0.1, 0.2):
                self.frame(body(y), pg, record=False)
        # the key in flight: sent ``key_lead`` s before the head stops at (13, stop)
        c.command_sent(key, now=self.t - key_lead)
        assert c.timing.pending and c.timing.pending_direction is key
        if planned is not None:
            c.timing._planned = planned
        self.frame(body(stop), -0.4)
        for k in range(still):
            st_frozen = frozen and k > 0
            self.frame(body(stop), still_pg, frozen=st_frozen, frozen_s=0.03 * k if st_frozen else 0.0)
        if then is not None:
            for k, sn in enumerate(then):
                self.frame(sn, -0.3 + 0.2 * k)

    def frame(self, sn, pg, frozen=False, frozen_s=0.0, record=True):
        c = self.c
        c.tracker.last_detection = NS(progress=pg, head=NS(u=float(sn[0][0]), v=float(sn[0][1])))
        st = gs(sn, food=self.food, obst=self.obst, frozen=frozen, frozen_s=frozen_s)
        d = c._process_observation(NS(state=st, reason="ok"), self.t)
        if record:
            self.decs.append((self.t, sn[0], d))
        self.t += 0.03
        return d

    def keys(self):
        return [(h, d.plan.direction, should_send(self.c, d)) for _t, h, d in self.decs
                if d.plan is not None and d.plan.direction is not None and should_send(self.c, d)]

    def escapes(self):
        return [(h, d.plan.direction) for _t, h, d in self.decs if (d.reason or "").startswith(ESC)]


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class PendingHoldEscape(unittest.TestCase):
    def test_straight_key_once_in_the_hold(self):
        h = HoldCase()
        self.assertEqual(h.escapes(), [((13, 12), D.DOWN)], [d.reason for _t, _h, d in h.decs])
        self.assertEqual(h.keys(), [((13, 12), D.DOWN, True)])       # sent (retry), and only once
        self.assertEqual(getattr(h.c, "flow_pending_escapes", 0), 1)

    def test_display_frozen_path(self):
        h = HoldCase(frozen=True)
        self.assertEqual(h.escapes(), [((13, 12), D.DOWN)], [d.reason for _t, _h, d in h.decs])
        self.assertEqual(len(h.keys()), 1)

    def test_needs_two_still_frames(self):
        for still in (0, 1):            # the head drawn at one progress on one frame only: no hold seen yet
            self.assertEqual(HoldCase(still=still).escapes(), [])
        self.assertEqual(len(HoldCase(still=2).escapes()), 1)

    def test_turn_planned_further_on(self):
        # the turn is planned two cells ahead: a stop here is a stall, not the hold of an early landing (scored sim
        # seeds 105 / 120: the escape replaced a turn that had not acted, and sent the snake past its wall turn)
        h = HoldCase(stop=10, food=((13, 13),), planned=(13, 12))
        self.assertEqual(h.escapes(), [], [d.reason for _t, _h, d in h.decs])
        h = HoldCase(stop=10, food=((13, 13),), planned=(13, 11))      # one cell ahead: an early landing is possible
        self.assertEqual(h.escapes(), [((13, 10), D.DOWN)])

    def test_frozen_mid_glide_never(self):
        # a display freeze stops the picture mid-glide while the server moves on; a held move rests at the glide end
        h = HoldCase(frozen=True, still_pg=0.35)
        self.assertEqual(h.escapes(), [], [d.reason for _t, _h, d in h.decs])
        h = HoldCase(still_pg=-0.3)
        self.assertEqual(h.escapes(), [])
        self.assertEqual(len(HoldCase(still_pg=0.0).escapes()), 1)

    def test_turn_free_no_escape(self):
        h = HoldCase(bar=False)           # the turn is safe where the head stopped: wait for it
        self.assertEqual(h.escapes(), [])

    def test_straight_fatal_not_this_rule(self):
        h = HoldCase(obst=[(13, 13)], food=((2, 2),))    # straight is fatal too: the turn-now rules decide
        self.assertEqual(h.escapes(), [])

    def test_young_key_waits(self):
        h = HoldCase(key_lead=0.0, still=2)     # sent as the head stopped: younger than the latency at the hold
        self.assertGreater(h.c.timing.latency_ms, 70.0)
        self.assertEqual(h.escapes(), [])
        self.assertEqual(len(HoldCase(key_lead=0.05, still=2).escapes()), 1)

    def test_moving_head_never(self):
        c = ctrl()
        obst = {BAR}
        t = 10.0
        for y in range(6, 12):
            for pg in (-0.4, -0.1, 0.2):
                c.tracker.last_detection = NS(progress=pg, head=NS(u=13.0, v=float(y)))
                c._process_observation(NS(state=gs(body(y), food=((13, 13),), obst=obst), reason="ok"), t)
                t += 0.03
        c.command_sent(D.RIGHT, now=t - 0.1)
        reasons = []
        for pg in (-0.45, -0.35, -0.25, -0.15, -0.05, 0.05):     # moving inside (13, 12): progress changes
            c.tracker.last_detection = NS(progress=pg, head=NS(u=13.0, v=12.0))
            d = c._process_observation(NS(state=gs(body(12), food=((13, 13),), obst=obst), reason="ok"), t)
            reasons.append(d.reason or "")
            t += 0.03
        self.assertFalse(any(r.startswith(ESC) for r in reasons), reasons)

    def test_handback_after_the_straight_move(self):
        h = HoldCase(then=[body(13)], food=((5, 13),))
        self.assertEqual(len(h.escapes()), 1)
        c = h.c
        self.assertFalse(c.timing.pending)                       # the replaced turn is forgotten
        self.assertEqual(getattr(c, "flow_pending_escape_backs", 0), 1)
        self.assertIsNone(getattr(c, "_flow_pe_fired", None))
        last = h.decs[-1][2]
        self.assertNotIn("Waiting for visual turn acknowledgement", last.reason or "")

    def test_no_handback_while_still(self):
        h = HoldCase(still=8)
        self.assertTrue(h.c.timing.pending)
        self.assertEqual(getattr(h.c, "flow_pending_escape_backs", 0), 0)

    def test_switch_off(self):
        switch(self, C, "PENDING_HOLD_ESCAPE_V18E", False)
        h = HoldCase()
        self.assertEqual(h.escapes(), [])
        self.assertEqual(h.keys(), [])
        self.assertTrue(all("Waiting for visual turn acknowledgement" in (d.reason or "")
                            for _t, hd, d in h.decs if hd == (13, 12)), [d.reason for _t, _h, d in h.decs])


# ----------------------------------------------------------------------------------------------- 2 corner anchor
def corner_run(tm, heading_after_turn, pg=0.3, dt=0.03, T=0.16):
    """Straight right along row 5, then one turn down; the first frame of (8, 6) reads ``heading_after_turn``."""
    t = 10.0
    sn = [(3, 5), (2, 5), (1, 5)]
    for x in range(3, 9):
        sn = [(x, 5)] + sn[:2]
        for k in range(5):
            tm.observe(gs(sn, heading=D.RIGHT), t, progress=-0.5 + k * 0.2)
            t += dt
    sn = [(8, 6)] + sn[:2]
    tm.observe(gs(sn, heading=heading_after_turn), t, progress=pg)
    return t


class CornerAnchor(unittest.TestCase):
    def timing(self):
        tm = FT.FlowTiming(use_store=False, seed_tick_ms=160, seed_latency_ms=85)
        tm._tick = 160.0
        return tm

    def test_corner_lag_uses_the_fallback(self):
        tm = self.timing()
        t = corner_run(tm, D.RIGHT)               # the head still drawn with the old heading
        T = tm.tick_ms
        want = t - 0.5 * tm.frame_ms / 1000.0 - FT.GLIDE_TURN * T / 1000.0
        self.assertAlmostEqual(tm._arrival, want, places=6)
        self.assertEqual(getattr(tm, "corner_anchor_fixes", 0), 1)

    def test_correct_heading_unaffected(self):
        a = []
        for on in (True, False):
            switch(self, FT, "CORNER_ANCHOR_V18E", on)
            tm = self.timing()
            t = corner_run(tm, D.DOWN)
            a.append(tm._arrival)
            self.assertEqual(getattr(tm, "corner_anchor_fixes", 0), 0)
        self.assertAlmostEqual(a[0], a[1], places=9)
        T = tm.tick_ms
        self.assertAlmostEqual(a[0], t - ((0.3 + 0.5) * 1.25 + FT.GLIDE_TURN) * T / 1000.0, places=6)

    def test_straight_moves_unaffected(self):
        tm = self.timing()
        t = 10.0
        sn = [(3, 5), (2, 5), (1, 5)]
        for x in range(3, 7):
            sn = [(x, 5)] + sn[:2]
            tm.observe(gs(sn, heading=D.UP if x == 6 else D.RIGHT), t, progress=0.1)   # a misread, but no turn
            t += 0.16
        self.assertEqual(getattr(tm, "corner_anchor_fixes", 0), 0)

    def test_switch_off(self):
        switch(self, FT, "CORNER_ANCHOR_V18E", False)
        tm = self.timing()
        t = corner_run(tm, D.RIGHT)
        T = tm.tick_ms
        want = t - ((0.3 + 0.5) * 1.25 + FT.GLIDE_TURN) * T / 1000.0      # progress taken along the wrong axis
        self.assertAlmostEqual(tm._arrival, want, places=6)


# --------------------------------------------------------------------------------------- 3 re-check, one cell on
class RecheckNextCell(unittest.TestCase):
    """RECHECK_VALIDATE_V18E (live v18.3 215105): the re-check route must pass the keep check of the next cell."""

    OBS = [(8, 2), (8, 4), (7, 3), (9, 3)]

    def setUp(self):
        switch(self, flow_core, "RECHECK_VALIDATE_V18E", True)     # ships off (sim); the behaviour is tested on

    def test_ships_off(self):
        import importlib.util
        spec = importlib.util.find_spec("arena_bot.flow_core")
        src = open(spec.origin).read()
        self.assertIn("\nRECHECK_VALIDATE_V18E = False\n", src)

    def _run(self, core=None):
        core = core or FlowCore()
        core.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", obstacles=self.OBS, food=[(18, 12)],
                    items={(8, 3): ("triple", 8.0)}, score=50, level=2, now=0.0)
        d2 = core.decide(21, 14, [(6, 7), (5, 7), (4, 7)], "r", obstacles=[], food=[(18, 12)],
                         items={(8, 3): ("triple", 7.8)}, score=50, level=2, now=0.2)
        return core, d2

    def test_sound_recheck_still_taken(self):
        core, d2 = self._run()
        self.assertEqual((d2.kind, d2.replan), ("triple", "recheck"))
        self.assertEqual(core.stats.get("recheck_vetoes", 0), 0)

    def _failing_next_cell(self, core):
        orig = core._validate
        calls = []

        def val(w, body, pend, h0, route, start, min_level=1):
            calls.append((body, pend, h0, start, min_level, route.kind))
            if route.kind == "triple" and start == 1:
                return None             # the 215105 case: dropped as "unsafe" one cell later
            return orig(w, body, pend, h0, route, start, min_level)
        core._validate = val
        return calls

    def test_vetoed_when_the_next_cell_drops_it(self):
        core = FlowCore()
        calls = self._failing_next_cell(core)
        core, d2 = self._run(core)
        self.assertEqual(d2.kind, "food")
        self.assertNotEqual(d2.replan, "recheck")
        self.assertEqual(core.stats.get("recheck_vetoes", 0), 1)
        nxt = [c for c in calls if c[5] == "triple" and c[3] == 1]
        self.assertEqual(len(nxt), 1)

    def test_next_cell_is_the_stepped_body(self):
        core = FlowCore()
        calls = self._failing_next_cell(core)
        core, _d2 = self._run(core)
        (b, p, h, start, ml, kind), = [c for c in calls if c[5] == "triple" and c[3] == 1]
        g = core._wb[0].g
        head = 7 * 21 + 6
        self.assertEqual(b[1], head)                       # one move from the head (6, 7)
        self.assertEqual(g.nb[head][h], b[0])              # along the route's first move
        self.assertEqual(ml, 1)                            # the keep floor of the next cell (no survival here)

    def test_switch_off(self):
        switch(self, flow_core, "RECHECK_VALIDATE_V18E", False)
        core = FlowCore()
        self._failing_next_cell(core)
        core, d2 = self._run(core)
        self.assertEqual((d2.kind, d2.replan), ("triple", "recheck"))

    def test_one_move_route_needs_no_keep_check(self):
        core = FlowCore()
        r = flow_core.Route(5, "triple", 1, (4,), (1,), 1.0, 1, 1, 0, None, None)
        self.assertTrue(core._kept_next_cell(None, (4, 3), 0, r, set()))

    def test_survival_floor_applies(self):
        core = FlowCore()
        core._sv = 2
        seen = []
        core._validate = lambda w, b, p, h, r, s, ml=1: seen.append(ml)
        from test_flow_core import world, body_of
        w = world(21, 14)
        b = body_of(21, [(6, 7), (5, 7), (4, 7)])
        r = flow_core.Route(7 * 21 + 9, "triple", 1, (b[0], b[0] + 1, b[0] + 2), (1, 1, 1), 3.0, 3, 3, 0, None, None)
        self.assertFalse(core._kept_next_cell(w, b, 0, r, set()))
        self.assertEqual(seen, [core._min_level("triple", r.target, set())])
        self.assertEqual(seen, [2])


# v18.6 (flow_core SHORT_ROUTE_V18H / SHORT_ORDER_V18H, tests/test_flow_v18h.py): the route tests of this module check
# the v18.5 route rules (cost search, survival floors, exit pick, pair order, food bank), so those switches are off here.
_V18H_PINS = {"SHORT_ROUTE_V18H": False, "SHORT_ORDER_V18H": False}
_v18h_saved = {}


def setUpModule():
    from tests.flow_test_clock import pin_fast_clock
    pin_fast_clock()                    # the search's wall-clock safety nets must not depend on the runner's speed
    from arena_bot import flow_core as _fc
    for _n, _v in _V18H_PINS.items():
        _v18h_saved[_n] = getattr(_fc, _n)
        setattr(_fc, _n, _v)


def tearDownModule():
    from tests.flow_test_clock import unpin_fast_clock
    unpin_fast_clock()
    from arena_bot import flow_core as _fc
    for _n, _v in _v18h_saved.items():
        setattr(_fc, _n, _v)


if __name__ == "__main__":
    unittest.main()
