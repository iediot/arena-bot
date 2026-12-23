"""Snake v18.5: the score changes of section 5.

1. hud CLOCK_COUNTDOWN_V18G (Flow reader only) + flow_core CLOCK_FALLBACK_V18G: the level clock reaches the meal guard.
2. flow_core COMBO_X50_V18G: extra10s are left before the round's first score item (the combo kind is extra50).
3. flow_core SPEED_L13_V18G: with the gate open, the L1-L3 lightning is routed on the ordinary item rules.
4. flow_core TRIPLE_BANK_V18G: a triple may wait for 1-2 foods on the way.
5. flow_core L5_SCORE_V18G: L5 before the cap, extras and triples without the open-pickup test.
6. flow_timing TICK_BAND_V18G: the learned tick is read inside a band around the level's server tick.
Each switch is tested on and off."""
import os
import sys
import unittest

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot import flow_core, flow_timing, hud  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.flow_core import ComboRound, CoreParams, FlowCore, grid_of  # noqa: E402
from arena_bot.flow_hud import FlowHudReader  # noqa: E402
from arena_bot.hud import HudReader  # noqa: E402


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def reader(cls=FlowHudReader):
    return cls(reader=object(), threaded=False, clock=lambda: 0.0)


def feed(r, reads):
    for ts, v in reads:
        r.ingest({"time_left": v}, ts)


# ------------------------------------------------------------------------------------------- 1. level clock
class HudCountdown(unittest.TestCase):
    """CLOCK_COUNTDOWN_V18G: a new level's clock (a run-up) is accepted on the second reading when it counts down
    from the first; the v18.4 rule wanted two equal readings, which a 1 Hz read of a 1 s countdown never gives."""

    NEW_LEVEL = [(0.0, 2), (1.0, 1), (4.2, 89), (5.25, 88), (6.3, 87)]

    def test_new_level_accepted_on_the_second_reading(self):
        r = reader()
        feed(r, self.NEW_LEVEL[:3])
        self.assertEqual(r._time, (1.0, 1.0))              # the run-up waits
        self.assertIsNone(r.hints(4.2)["time_left"])       # (the last value is stale)
        feed(r, self.NEW_LEVEL[3:4])
        self.assertEqual(r._time, (88.0, 5.25))
        self.assertAlmostEqual(r.hints(5.75)["time_left"], 87.5)

    def test_v18_4_rule_never_accepts_it(self):
        switch(self, hud, "CLOCK_COUNTDOWN_V18G", False)
        r = reader()
        feed(r, self.NEW_LEVEL)
        self.assertEqual(r._time, (1.0, 1.0))
        self.assertIsNone(r.hints(6.3)["time_left"])

    def test_maze_reader_unchanged(self):
        self.assertFalse(HudReader.countdown_confirm)
        self.assertTrue(FlowHudReader.countdown_confirm)
        r = reader(HudReader)
        feed(r, self.NEW_LEVEL)
        self.assertEqual(r._time, (1.0, 1.0))
        r = reader(HudReader)
        feed(r, [(0.0, 2), (4.0, 89), (5.0, 89)])          # the equal-readings rule still works there
        self.assertEqual(r._time, (89.0, 5.0))

    def test_equal_readings_still_confirm(self):
        r = reader()
        feed(r, [(0.0, 2), (4.0, 89), (4.6, 89)])
        self.assertEqual(r._time, (89.0, 4.6))

    def test_single_misread_spike_rejected(self):
        r = reader()
        feed(r, [(0.0, 45), (1.0, 44), (2.0, 95)])         # "45" misread as 95 once
        self.assertEqual(r._time, (44.0, 1.0))
        self.assertAlmostEqual(r.hints(2.0)["time_left"], 43.0)
        feed(r, [(3.0, 42)])
        self.assertEqual(r._time, (42.0, 3.0))
        self.assertIsNone(r._time_up)

    def test_run_up_not_counting_down_rejected(self):
        r = reader()
        feed(r, [(0.0, 45), (1.0, 95), (2.0, 60)])         # two different misreads: neither counts down from the other
        self.assertEqual(r._time, (45.0, 0.0))
        feed(r, [(3.0, 31)])                               # 60 at 2.0 -> 59 at 3.0, not 31
        self.assertEqual(r._time, (31.0, 3.0))             # (a reading below the clock is taken, as in v18.4)
        feed(r, [(4.0, 75), (5.2, 70)])                    # 75 - 1.2 = 73.8: 70 is off by 3.8 s
        self.assertEqual(r._time, (31.0, 3.0))

    def test_tolerance(self):
        r = reader()
        feed(r, [(0.0, 1), (3.0, 90), (5.0, 87)])          # 90 - 2 = 88, 87 within 1.5 s
        self.assertEqual(r._time, (87.0, 5.0))
        r = reader()
        feed(r, [(0.0, 1), (3.0, 90), (5.0, 86)])          # off by 2 s
        self.assertEqual(r._time, (1.0, 0.0))


class ClockFallback(unittest.TestCase):
    """CLOCK_FALLBACK_V18G: with no recent HUD clock value, the level end is the level start (first call with the next
    HUD level number) + LEVEL_S, moved to every clock value of the level."""

    def test_from_the_level_start(self):
        c = FlowCore()
        c._note_clock(None, 1, 10.0)
        c._note_clock(None, 2, 73.0)                       # L2 starts (believed once it holds 1.5 s)
        self.assertEqual(c._lvc[0], 1)
        c._note_clock(None, 2, 74.6)
        self.assertEqual(c._lvc, [2, 163.0, "start"])      # from the first call with level 2
        self.assertAlmostEqual(c.clock_left(73.0 + 85.0), 5.0)
        self.assertAlmostEqual(c.clock_left(160.0, 2), 3.0)
        self.assertIsNone(c.clock_left(160.0, 3))          # another level: unknown
        self.assertTrue(c._meal_guard_on(160.0, 2))
        self.assertFalse(c._meal_guard_on(140.0, 2))

    def test_clock_values_move_the_end(self):
        c = FlowCore()
        c._note_clock(None, 2, 100.0)                      # estimate: 190
        c._note_clock(30.0, 2, 110.0)                      # read: 140
        self.assertEqual(c._lvc[1:], [140.0, "clock"])
        c._note_clock(None, 2, 120.0)                      # the HUD value goes stale
        self.assertIsNone(c._tl)
        self.assertAlmostEqual(c.clock_left(135.0), 5.0)

    def test_recent_clock_value_comes_first(self):
        c = FlowCore()
        c._note_clock(None, 2, 0.0)
        c._note_clock(9, 2, 50.0)
        c._note_clock(9, 2, 50.9)
        self.assertAlmostEqual(c.clock_left(50.9), 8.1)    # the v18.3 estimate
        self.assertAlmostEqual(c.clock_left(53.0), 8.0)

    def test_slips_are_no_level_start(self):
        c = FlowCore()
        c._note_clock(None, 2, 0.0)
        c._note_clock(None, 3, 10.0)                       # one read of the next level: a slip
        c._note_clock(None, 3, 10.9)
        c._note_clock(None, 2, 11.0)
        c._note_clock(None, 4, 12.0)                       # skipped level
        c._note_clock(None, 4, 13.0)
        c._note_clock(None, 1, 13.5)                       # lower level
        c._note_clock(None, 2, 14.0)
        self.assertEqual(c._lvc, [2, 90.0, "start"])
        c._note_clock(None, 3, 90.0)
        c._note_clock(None, 3, 91.6)
        self.assertEqual(c._lvc, [3, 210.0, "start"])

    def test_last_levels_clock_at_the_start_ignored(self):
        c = FlowCore()
        c._note_clock(None, 1, 0.0)
        c._note_clock(0.4, 2, 63.0)                        # the last level's clock still on the hint
        c._note_clock(0.0, 2, 64.6)
        self.assertEqual(c._lvc, [2, 153.0, "start"])
        c._note_clock(85.0, 2, 69.0)                       # this level's clock
        self.assertEqual(c._lvc, [2, 154.0, "clock"])

    def test_last_rounds_level_on_the_hint(self):
        # the round starts with the HUD hint still at the last round's level 5: level 1 is believed after 2.5 s, from
        # when it was first seen
        c = FlowCore()
        c._note_clock(None, 5, 0.0)
        c._note_clock(None, 1, 1.0)
        c._note_clock(None, 1, 2.0)
        self.assertEqual(c._lvc[0], 5)
        c._note_clock(None, 1, 3.6)
        self.assertEqual(c._lvc, [1, 61.0, "start"])
        c._note_clock(None, 2, 64.0)
        c._note_clock(None, 2, 65.6)
        self.assertEqual(c._lvc, [2, 154.0, "start"])

    def test_after_the_end_unknown(self):
        c = FlowCore()
        c._note_clock(None, 2, 0.0)
        self.assertAlmostEqual(c.clock_left(91.5), -1.5)
        self.assertIsNone(c.clock_left(93.0))
        self.assertFalse(c._meal_guard_on(91.5, 2))

    def test_meal_guard_without_a_clock(self):
        c = FlowCore()
        kw = dict(food=[(7, 7)], score=100, level=2, hud_score=100)
        d = c.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", now=0.0, time_left=None, **kw)
        self.assertEqual(d.kind, "food")
        d = c.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", now=84.0, time_left=None, **kw)
        self.assertNotEqual(d.kind, "food")
        self.assertIn("meal guard", d.reason)

    def test_switch_off(self):
        switch(self, flow_core, "CLOCK_FALLBACK_V18G", False)
        c = FlowCore()
        c._note_clock(None, 2, 0.0)
        self.assertIsNone(c.clock_left(85.0))
        self.assertFalse(c._meal_guard_on(85.0, 2))


class ClockEndToEnd(unittest.TestCase):
    """The Flow reader's hint through the core: a new level's clock reaches the meal guard from the 2nd reading."""

    def test_reads_to_guard(self):
        r = reader()
        c = FlowCore()
        c.p.clock_fallback = False                       # the reader's part alone
        feed(r, [(0.0, 1)])
        reads = [(3.0 + k * 1.02, 90 - k) for k in range(0, 85)]
        got = []
        for ts, v in reads:
            r.ingest({"time_left": v}, ts)
            tl = r.hints(ts + 0.01)["time_left"]
            c._note_clock(tl, 2, ts + 0.01)
            got.append(c._meal_guard_on(ts + 0.01, 2))
        self.assertTrue(r._time is not None and r._time[0] == reads[-1][1])
        self.assertFalse(any(got[:75]))
        self.assertTrue(all(got[-3:]))


# ------------------------------------------------------------------------------------------- 2. combo kind
class ComboX50(unittest.TestCase):
    """COMBO_X50_V18G (score100m.md E2): before the round's first score item, up to 4 extra10s are left."""

    def test_first_extra10s_left(self):
        cr = ComboRound()
        for k in range(4):
            self.assertEqual(cr.state("extra10", 5, 0.7, (k, 1), 3, 4), "skip")
        self.assertEqual(cr.state("extra10", 5, 0.7, (0, 1), 3, 4), "skip")     # the same item again
        self.assertIsNone(cr.state("extra10", 5, 0.7, (9, 9), 3, 4))            # a 5th is taken
        self.assertIsNone(cr.state("extra50", 5, 0.7, (8, 8), 3, 4))            # an extra50 always

    def test_then_the_hold_as_before(self):
        cr = ComboRound()
        cr.kinds = ["extra50"]
        self.assertEqual(cr.state("extra10", 100, 0.7, (1, 1), 3, 4), "skip")   # 10 < 0.7 x 100
        self.assertIsNone(cr.state("extra10", 10, 0.7, (2, 1), 3, 4))           # worth keeping
        cr = ComboRound()
        cr.kinds = ["extra10"]                                                  # an extra10 came first anyway
        self.assertIsNone(cr.state("extra10", 100, 0.7, (1, 1), 3, 4))
        self.assertEqual(cr.state("extra10", 100, 0.7, (1, 1), 3, 4), None)
        cr.kinds = ["extra10", "extra10"]
        self.assertEqual(cr.state("extra10", 100, 0.7, (1, 1), 3, 4), "complete")

    def test_pending_pickup_counts_as_eaten(self):
        cr = ComboRound()
        cr.pending = [(0.0, "extra50")]
        self.assertEqual(cr.state("extra10", 5, 0.7, (1, 1), 3, 4), None)       # 10 >= 0.7 x 5: no hold skip

    def test_unsure_or_decided_takes_it(self):
        cr = ComboRound()
        cr.unsure = True
        self.assertIsNone(cr.state("extra10", 5, 0.7, (1, 1), 3, 4))

    def test_through_the_core(self):
        items = {(5, 5): ("extra10", 8.0)}
        bl, gr, sh, tg = FlowCore()._classify(grid_of(21, 14), set(), (), [(1, 1)], items, 3, 1, 3)
        self.assertNotIn("extra10", {t[3] for t in tg})
        self.assertIn(5 * 21 + 5, bl)                                           # not run over either
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(18, 2)], items={(10, 7): ("extra10", 8.0)},
                              score=3, level=1, hud_score=3)
        self.assertEqual(d.kind, "food")

    def test_released_when_no_safe_move(self):
        # a corridor along the top row with the extra10 the only way on: the skip is dropped for that decision
        obst = [(x, 1) for x in range(0, 21)] + [(3, 0)]
        c = FlowCore()
        d = c.decide(21, 14, [(5, 0), (4, 0)], "r", obstacles=obst, food=[(15, 0)], items={(6, 0): ("extra10", 8.0)},
                     score=3, level=1, hud_score=3)
        self.assertEqual(d.direction, "r")
        self.assertEqual(c.stats.get("combo_x50_released"), 1)

    def test_switch_off(self):
        switch(self, flow_core, "COMBO_X50_V18G", False)
        self.assertFalse(FlowCore().p.combo_x50)
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(18, 2)], items={(10, 7): ("extra10", 8.0)},
                              score=3, level=1, hud_score=3)
        self.assertEqual(d.kind, "extra10")


# ------------------------------------------------------------------------------------------- 3. lightning L1-L3
class SpeedL13(unittest.TestCase):
    """SPEED_L13_V18G: the gate (unchanged) decides; once open at L1-L3 the lightning is an ordinary item target. L4 and
    L5 stay closed."""

    CORNER = dict(food=[(10, 10)], items={(0, 0): ("speed", 8.0)}, score=100, hud_score=100)

    def core(self, **timing):
        c = FlowCore()
        c._timing = dict(latency_ms=90.0, jitter_ms=5.0, **timing)
        return c

    def test_corner_lightning_taken_l1_to_l3(self):
        for lv in (1, 2, 3):
            d = self.core().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", level=lv, **self.CORNER)
            self.assertEqual(d.kind, "speed", lv)

    def test_l4_l5_closed(self):
        for lv in (4, 5):
            c = self.core()
            d = c.decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", level=lv, **self.CORNER)
            self.assertEqual(d.kind, "food", lv)
            self.assertFalse(c.speed_gate_open(lv))

    def test_l4_with_the_open_never_level_keeps_the_strict_rule(self):
        c = self.core(base_tick_ms=163.5)
        c.p.speed_never_level = 5
        c._level = 4
        self.assertTrue(c.speed_gate_open(4))
        self.assertFalse(c._speed_plain())
        self.assertEqual(c._min_level("speed", 7, frozenset()), 2)
        self.assertTrue(c._needs_open("speed"))

    def test_stale_hud_level_needs_the_tick_to_agree(self):
        c = self.core(base_tick_ms=163.5)                  # L4 tick, the HUD hint still says 3
        c._level = 3
        self.assertFalse(c._speed_plain())
        self.assertEqual(c._min_level("speed", 7, frozenset()), 2)
        c._timing["base_tick_ms"] = 167.0
        self.assertTrue(c._speed_plain())

    def test_gate_unchanged(self):
        c = FlowCore()
        c._timing = {"latency_ms": 110.0, "jitter_ms": 15.0}
        self.assertTrue(c.speed_gate_open(1))
        self.assertFalse(c.speed_gate_open(2))
        d = c.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(18, 2)], items={(10, 7): ("speed", 8.0)},
                     score=100, level=2, hud_score=100)
        self.assertEqual(d.kind, "food")                  # closed: an obstacle as before

    def test_floor_and_open_test(self):
        c = self.core()
        c._level = 2
        self.assertEqual(c._min_level("speed", 7, frozenset()), 1)
        self.assertEqual(c._min_level("speed", 7, frozenset({7})), 1)   # never a relaxed robust-0 route
        self.assertFalse(c._needs_open("speed"))
        c._sv = 2
        self.assertFalse(c._speed_plain())

    def test_switch_off(self):
        switch(self, flow_core, "SPEED_L13_V18G", False)
        d = self.core().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", level=1, **self.CORNER)
        self.assertEqual(d.kind, "food")


# ------------------------------------------------------------------------------------------- 4. triple bank
class TripleBank(unittest.TestCase):
    """TRIPLE_BANK_V18G: food first, then the triple (x3 on that food too), within bank_extra moves and arriving with
    2 s of the triple's life left; never for other items and never in survival."""

    SNAKE = [(5, 7), (4, 7), (3, 7)]

    def _d(self, kind="triple", rem=8.0, level=2, core=None, food=((8, 8),)):
        core = core or FlowCore()
        return core.decide(21, 14, self.SNAKE, "r", food=list(food), items={(12, 7): (kind, rem)}, score=100,
                           level=level, hud_score=100, tick_s=0.19)

    def test_food_banked(self):
        c = FlowCore()
        d = self._d(core=c)
        self.assertEqual(d.kind, "triple")
        self.assertIn("food banked", d.reason)
        self.assertIn((8, 8), d.path)
        self.assertEqual(c.stats.get("triple_bank"), 1)

    def test_life_margin(self):
        d = self._d(rem=3.0)                               # 9 moves x 0.19 s > 3.0 - 2.0
        self.assertEqual(d.kind, "triple")
        self.assertNotIn("food banked", d.reason)

    def test_not_in_survival(self):
        self.assertNotIn("food banked", self._d(level=5).reason)

    def test_not_for_other_items(self):
        d = self._d(kind="extra50")
        self.assertNotIn("food banked", d.reason)

    def test_two_foods_per_triple(self):
        c = FlowCore()
        c._tri_bank[(12 + 7 * 21, 2)] = {1, 2}
        self.assertNotIn("food banked", self._d(core=c).reason)
        c = FlowCore()
        c._tri_bank[(12 + 7 * 21, 2)] = {1}
        self.assertIn("food banked", self._d(core=c).reason)
        c = FlowCore()
        c._tri_bank[(12 + 7 * 21, 1)] = {1, 2}             # the same cell in another level: a new triple
        self.assertIn("food banked", self._d(core=c).reason)

    def test_switch_off(self):
        switch(self, flow_core, "TRIPLE_BANK_V18G", False)
        self.assertNotIn("food banked", self._d().reason)
        self.assertFalse(FlowCore().p.bank)               # NO_BANK_V18C unchanged


# ------------------------------------------------------------------------------------------- 5. L5 score items
class L5Score(unittest.TestCase):
    """L5_SCORE_V18G: L5 before the cap, an extra or a triple needs robust 2 and the pocket test, not two exits."""

    KW = dict(food=[(2, 12)], obstacles=[(9, 3), (11, 3)], score=100, hud_score=100, level=5)

    def _d(self, kind, core=None):
        core = core or FlowCore()
        return core.decide(21, 14, [(10, 6), (10, 7), (10, 8)], "u", items={(10, 3): (kind, 8.0)}, **self.KW)

    def test_on(self):
        switch(self, flow_core, "L5_SCORE_V18G", True)
        self.assertEqual(self._d("triple").kind, "triple")
        self.assertEqual(self._d("extra50").kind, "extra50")
        self.assertEqual(self._d("shield").kind, "food")   # other items keep the open test
        c = FlowCore()
        c.combo.triples_taken = 10                         # after the cap: as before
        self.assertEqual(self._d("extra50", c).kind, "food")
        c = FlowCore()
        c._sv = 2
        self.assertEqual(c._min_level("triple", 7, frozenset()), 2)

    def test_off(self):
        switch(self, flow_core, "L5_SCORE_V18G", False)
        self.assertEqual(self._d("triple").kind, "food")
        self.assertEqual(self._d("extra50").kind, "food")


# ------------------------------------------------------------------------------------------- 6. tick band
def timing(level=4):
    tm = FlowTiming(store=None, use_store=False)
    if level is not None:
        tm.set_board(21, 14, level)
    return tm


class TickBand(unittest.TestCase):
    def test_low_tick_is_lifted_to_the_band(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        tm = timing(4)
        tm._tick = 138.6                                    # live 121816 at the fatal key (server 160)
        self.assertAlmostEqual(tm.tick_ms, 0.95 * 160.0)
        tm._tick = 158.0
        self.assertEqual(tm.tick_ms, 158.0)                 # inside the band: the learner's value
        tm._tick = 181.0
        self.assertAlmostEqual(tm.tick_ms, 1.05 * 160.0)
        self.assertEqual(tm._tick, 181.0)                   # the learner's state is not changed

    def test_off_is_the_raw_learner(self):
        switch(self, flow_timing, "TICK_BAND_V18G", False)
        tm = timing(4)
        tm._tick = 138.6
        self.assertEqual(tm.tick_ms, 138.6)

    def test_band_follows_the_level(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        for lv, srv in ((1, 190.0), (2, 180.0), (3, 170.0), (4, 160.0), (5, 150.0)):
            tm = timing(lv)
            tm._tick = 0.85 * srv
            self.assertAlmostEqual(tm.tick_ms, 0.95 * srv, msg=f"L{lv}")

    def test_boosted_band_is_divided_by_the_factor(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        tm = timing(3)
        tm._tick = 170.0
        tm.expect_speed(1.43, now=10.0, duration_s=5.5)
        c = 170.0 / 1.43
        self.assertAlmostEqual(tm.tick_ms, 170.0 / 1.43, delta=0.5)
        tm._tick = 0.88 * c
        self.assertAlmostEqual(tm.tick_ms, 0.95 * c)
        tm._effects_tick(20.0)                              # expired: back to the level band
        tm._tick = 0.88 * 170.0
        self.assertAlmostEqual(tm.tick_ms, 0.95 * 170.0)

    def test_far_estimates_are_left_to_the_learner(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        tm = timing(4)
        tm._tick = 160.0 / 1.43                             # an unseen lightning: no band
        self.assertAlmostEqual(tm.tick_ms, 160.0 / 1.43)
        tm._tick = 0.77 * 160.0                             # a window collapsed by three low samples: banded
        self.assertAlmostEqual(tm.tick_ms, 0.95 * 160.0)
        tm._tick = 1.3 * 160.0
        self.assertAlmostEqual(tm.tick_ms, 1.3 * 160.0)

    def test_no_band_without_the_hud_level(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        tm = timing(None)
        tm._tick = 140.0
        self.assertEqual(tm.tick_ms, 140.0)

    def test_seed_is_not_banded_and_the_store_gets_the_raw_value(self):
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        tm = timing(4)
        tm._tick = None
        self.assertEqual(tm.tick_ms, tm.seed_tick_ms)
        tm._tick = 140.0
        self.assertNotEqual(tm.tick_ms, 140.0)

    def test_noisy_learner_stays_in_band(self):
        """A noisy straight run at L4 (sd ~22 % per move): once the window is full the read tick stays in
        [0.95, 1.05] x 160, and with the switch off it does not."""
        import random
        from test_flow_timing import state
        switch(self, flow_timing, "TICK_BAND_V18G", True)
        rng = random.Random(5)
        tm = timing(4)
        t, x, got = 0.0, 2, []
        for k in range(240):
            t += 0.160 + rng.gauss(0.0, 0.035)
            x += 1
            tm.observe(state((x % 21, 6)), t, progress=-0.3)
            if tm._tick is not None and len(tm._arr_samples) >= 9:
                got.append((tm.tick_ms, tm._tick))
        self.assertGreater(len(got), 150)
        self.assertTrue(all(0.95 * 160.0 - 1e-9 <= v <= 1.05 * 160.0 + 1e-9 for v, _ in got))
        self.assertTrue(any(not 0.95 * 160.0 <= raw <= 1.05 * 160.0 for _, raw in got))


class Defaults(unittest.TestCase):
    def test_switches(self):
        self.assertTrue(hud.CLOCK_COUNTDOWN_V18G)
        self.assertTrue(flow_timing.TICK_BAND_V18G)
        self.assertEqual((flow_timing.TICK_BAND_LO, flow_timing.TICK_BAND_HI), (0.95, 1.05))
        self.assertEqual(flow_timing.LEVEL_NOMINAL_TICK_MS, {1: 190.0, 2: 180.0, 3: 170.0, 4: 160.0, 5: 150.0})
        p = CoreParams()
        self.assertEqual(p.combo_first_skips, 4)
        self.assertEqual(p.triple_bank_left_s, 2.0)
        self.assertEqual(flow_core.SPEED_NEVER_LEVEL_V18D, 4)
        self.assertTrue(flow_core.SPEED_NEVER_L5_V18D)
        from arena_bot import appinfo
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")   # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3, v19.2, v19.1, v19, v18.7)


# v18.6 (flow_core SHORT_ROUTE_V18H / SHORT_ORDER_V18H, tests/test_flow_v18h.py): the route tests of this module check
# the v18.5 route rules (cost search, survival floors, exit pick, pair order, food bank), so those switches are off here;
# v18.5's COMBO_X50_V18G and TRIPLE_BANK_V18G (off in v18.6) stay on for their tests.
_V18H_PINS = {"MEAL_GUARD_OFF_V18I": False,     # v18.7 turns the meal guard off; these tests check the guard
              "SHORT_ROUTE_V18H": False, "SHORT_ORDER_V18H": False, "COMBO_X50_V18G": True, "TRIPLE_BANK_V18G": True,
              "COMBO_V18F": True, "MEAL_TIMING_V18F": True}
_v18h_saved = {}


def setUpModule():
    from arena_bot import flow_core as _fc
    for _n, _v in _V18H_PINS.items():
        _v18h_saved[_n] = getattr(_fc, _n)
        setattr(_fc, _n, _v)


def tearDownModule():
    from arena_bot import flow_core as _fc
    for _n, _v in _v18h_saved.items():
        setattr(_fc, _n, _v)


if __name__ == "__main__":
    unittest.main()
