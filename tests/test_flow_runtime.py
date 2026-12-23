"""Snake (Flow) runtime path, recorder, HUD parsing, settings and the shared instance lock.

No Qt: nothing here imports PySide6, arena_bot.app or arena_bot.simple_ui, and no screen or keyboard I/O is
touched (trackers, controllers and the recorder are fed synthetic states).
"""
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from arena_bot.model import Direction, GameState  # noqa: E402
from arena_bot.vision import Observation, VisionConfig  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.runtime import ContinuousController  # noqa: E402
from arena_bot import appinfo, decision_rec, flow_hud  # noqa: E402
from arena_bot.instance_lock import InstanceLock, default_path  # noqa: E402
from arena_bot.iqos_flow import AdaptiveFlowTracker, IQOSFlowTracker, estimate_geometry  # noqa: E402

PROJECT = ROOT.parents[1]          # private recorded frames live in <project>/artifacts (tests skip without them)


def state(snake, food=(), direction=Direction.RIGHT, w=21, h=14, obstacles=(), ts=0.0):
    return GameState(w, h, tuple(snake), frozenset(food), frozenset(obstacles), direction, False, 1.0, ts)


class ScriptTracker:
    """Returns pre-built observations in order (last one repeats)."""

    def __init__(self, states):
        self.states = list(states)
        self.i = 0
        self.last_detection = None

    def observe(self, frame, timestamp=None):
        s = self.states[min(self.i, len(self.states) - 1)]
        self.i += 1
        if s is None:
            return Observation(None, 'board_not_found')
        return Observation(s, 'ok')

    def reset(self):
        pass


def walk(start_x=3, y=5, n=3, steps=8, food=(15, 5)):
    out = []
    for k in range(steps):
        hx = start_x + k
        out.append(state([(hx - i, y) for i in range(n)], [food]))
    return out


class FlowControllerPath(unittest.TestCase):
    # v17: the v1 planner path (the core is off here; test_flow_v17.CoreInController covers the core path)
    def setUp(self):
        self._core0 = Controller.FLOW_CORE_V17
        Controller.FLOW_CORE_V17 = False

    def tearDown(self):
        Controller.FLOW_CORE_V17 = self._core0

    def make(self, states, delay=None):
        return Controller(VisionConfig(), kind='flow', tracker=ScriptTracker(states), input_delay_ms=delay,
                          max_missed_steps=2)

    def test_v1_planner_is_used_and_never_reverses(self):
        ctl = self.make(walk())
        self.assertIsNotNone(ctl.flow_planner)
        t = 0.0
        plans = []
        for _ in range(8):
            d = ctl.process(np.zeros((4, 4, 3), np.uint8), now=t)
            t += 0.15
            if d.plan is not None and d.plan.direction is not None:
                plans.append(d.plan.direction)
        self.assertTrue(plans)
        self.assertNotIn(Direction.LEFT, plans)            # heading right: left would be a reversal
        self.assertGreater(ctl.flow_planner.stats['calls'], 0)

    def test_timed_path_plans_on_forecast(self):
        ctl = self.make(walk(), delay=0)
        for k in range(6):
            ctl.process(np.zeros((4, 4, 3), np.uint8), now=k * 0.15)
        self.assertIsNotNone(ctl.flow_forecast)

    def test_planner_exception_falls_back_to_legacy(self):
        ctl = self.make(walk())

        def boom(_s):
            raise RuntimeError('x')
        ctl.flow_planner.choose = boom
        got = None
        for k in range(4):
            d = ctl.process(np.zeros((4, 4, 3), np.uint8), now=k * 0.15)
            if d.plan is not None:
                got = d
        self.assertIsNotNone(got)
        self.assertGreater(ctl.flow_planner_errors, 0)
        self.assertFalse(got.stop)

    def test_legacy_switch(self):
        old = Controller.FLOW_PLANNER
        try:
            Controller.FLOW_PLANNER = 'legacy'
            ctl = self.make(walk())
            self.assertIsNone(ctl.flow_planner)
            d = None
            for k in range(3):
                d = ctl.process(np.zeros((4, 4, 3), np.uint8), now=k * 0.15)
            self.assertIsNotNone(d)
        finally:
            Controller.FLOW_PLANNER = old

    def test_recovery_keeps_planner_new_round_replaces_it(self):
        states = walk()
        cc = ContinuousController(lambda: self.make(states, delay=0))
        p0 = cc.active.flow_planner
        cc.suspend('test')
        fresh = cc._fresh_controller()
        self.assertIs(fresh.flow_planner, p0)
        cc.new_round()
        self.assertIsNot(cc.active.flow_planner, p0)

    def test_maze_controller_has_no_flow_planner(self):
        from arena_bot.maze import MazeVision  # noqa: F401  (maze path imports stay intact)
        ctl = Controller(VisionConfig(), kind='maze')
        self.assertIsNone(ctl.flow_planner)


class FakeTiming:
    delay_ms = 120.0
    tick_ms = 150.0
    horizon = 1
    pending = False


class FlowRecorderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rec = decision_rec.Recorder(self.tmp.name)

    def tearDown(self):
        self.rec.close()
        self.tmp.cleanup()

    def _ctl(self):
        from arena_bot.flow_planner import FlowPlanner

        class C:
            kind = 'flow'
            FLOW_PLANNER = 'v1'
            flow_planner = FlowPlanner()
            tracker = ScriptTracker([None])
            timing = FakeTiming()
            period = 0.15
            flow_forecast = None
            flow_planner_errors = 0
            state = None
        return C()

    def test_flow_game_files_and_events(self):
        from arena_bot.controller import Decision
        from arena_bot.model import Plan
        ctl = self._ctl()
        t0 = time.monotonic()
        snake = [(3, 5), (2, 5), (1, 5)]
        food = (6, 5)
        frame = np.full((40, 60, 3), 110, np.uint8)
        for k in range(30):
            hx = snake[0][0] + 1
            grow = (hx, 5) == food
            snake = [(hx, 5)] + (snake if grow else snake[:-1])
            if grow:
                food = (hx + 5, 7)
            s = state(snake, [food], ts=t0 + k * 0.15, w=40)
            ctl.state = s
            plan = ctl.flow_planner.choose(s)
            self.rec.tick(ctl, Observation(s, 'ok'), t0 + k * 0.15, frame, Decision(plan, plan.reason, True), 0.001)
            if plan.direction is not None:
                self.rec.sent(ctl, plan.direction, t0 + k * 0.15 + 0.01)
        self.rec.tick(ctl, Observation(None, 'board_not_found'), t0 + 5.0, frame, Decision(None, 'x'), 0.001)
        self.rec.close()
        games = [d for d in Path(self.tmp.name).iterdir() if d.is_dir()]
        self.assertEqual(len(games), 1)
        g = games[0]
        meta = json.loads((g / 'meta.json').read_text())
        self.assertEqual(meta['format'], 'flow-rec-1')
        self.assertEqual(meta['game'], 'flow')
        frames = [json.loads(x) for x in (g / 'frames.jsonl').read_text().splitlines()]
        events = [json.loads(x) for x in (g / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any('sn' in f for f in frames))
        row = next(f for f in frames if f.get('pc'))
        for key in ('m', 'why', 'cand', 'd', 'dr', 'n', 'hd', 'fd', 'dly', 'tk'):
            self.assertIn(key, row)
        self.assertTrue(any('k' in f for f in frames))
        evs = {e['ev'] for e in events}
        for ev in ('game_start', 'game_start_flow', 'grow', 'food_spawn', 'speed', 'board_lost'):
            self.assertIn(ev, evs)
        self.assertEqual(self.rec.errors, 0, self.rec.last_error)
        # the facts analyser reads the recording
        from arena_bot import flow_facts as ff
        rows = {r['fact']: r for r in ff.analyse([g])}
        self.assertEqual(rows['games analysed']['value'], 1)
        self.assertIn('40x14', rows['grid sizes [cols, rows]']['value'])
        self.assertEqual(rows['growth per food (segments: count)']['status'], 'measured (recording)')

    def test_maze_ticks_unaffected(self):
        class M:
            kind = 'maze'
            maze_planner = None
        self.rec.tick(M(), Observation(None, 'x'), time.monotonic(), None, None, 0.0)
        self.assertIsNone(self.rec.flow)
        self.assertIsNone(self.rec.t0)

    def test_recorder_never_imports_qt(self):
        self.assertNotIn('PySide6', sys.modules)


class FlowHudTest(unittest.TestCase):
    def test_parse_live_layout(self):
        got = flow_hud.parse_flow_hud(['TIMP RĂMAS:', '45s', 'Scor 3', 'Combo', 'Nivel 1'])
        self.assertEqual(got, {'time_left': 45, 'score': 3, 'level': 1})

    def test_strip_above_board(self):
        x, y, w, h = flow_hud.strip_roi((124, 359, 456, 304))
        self.assertLess(y + h, 360)
        self.assertLessEqual(y, 359 - 86)
        self.assertGreater(w, 456)

    def test_poll_rate_and_failure_safe(self):
        class IO:
            n = 0

            def capture(self, roi):
                IO.n += 1
                raise ValueError('off screen')
        r = flow_hud.FlowHudReader(threaded=False, clock=lambda: 0.0)
        for _ in range(5):
            r.poll(IO(), (124, 359, 456, 304), now=0.0)
        self.assertEqual(IO.n, 1)
        self.assertEqual(r.capture_errors, 1)


class SettingsAndLockTest(unittest.TestCase):
    def test_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sub' / 'settings.json'
            self.assertEqual(appinfo.remembered_game(p), 'maze')
            self.assertTrue(appinfo.remember_game('flow', p))
            self.assertEqual(appinfo.remembered_game(p), 'flow')
            self.assertFalse(appinfo.remember_game('pong', p))
            p.write_text('{broken')
            self.assertEqual(appinfo.remembered_game(p), 'maze')

    def test_names(self):
        self.assertEqual(appinfo.APP_NAME, 'Arena Bot')
        self.assertEqual(appinfo.GAME_LABELS, {'maze': 'Maze', 'flow': 'Snake'})
        self.assertTrue(appinfo.version_line().startswith('1.5.0'))

    def test_one_lock_for_both_games(self):
        # The lock path does not depend on the game: a Maze bot and a Snake bot exclude each other.
        old = os.environ.pop('ARENA_BOT_LOCK', None)
        try:
            if sys.platform == 'darwin':
                self.assertEqual(default_path(), Path.home() / 'Library' / 'Logs' / 'ArenaBot' / 'bot.lock')
            else:
                from arena_bot.platform.paths import log_dir
                self.assertEqual(default_path(), log_dir() / 'bot.lock')
        finally:
            if old is not None:
                os.environ['ARENA_BOT_LOCK'] = old
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bot.lock'
            a = InstanceLock(path)
            self.assertTrue(a.acquire())
            ctx = multiprocessing.get_context('spawn')
            q = ctx.Queue()
            p = ctx.Process(target=_try_lock, args=(str(path), q))
            p.start()
            p.join(20)
            self.assertFalse(q.get(timeout=5))
            a.release()

    def test_ui_source_uses_shared_lock_and_toggle(self):
        src = (ROOT / 'arena_bot' / 'simple_ui.py').read_text()
        self.assertIn('InstanceLock()', src)
        self.assertIn("def choose_game", src)
        self.assertIn("if self.running or game not in GAME_LABELS", src)
        app = (ROOT / 'arena_bot' / 'app.py').read_text()
        self.assertIn('AdaptiveFlowTracker()', app)
        self.assertIn('FlowHudReader()', app)


def _try_lock(path, q):
    sys.path.insert(0, str(ROOT))
    from arena_bot.instance_lock import InstanceLock as L
    q.put(L(path).acquire())


class NoBundledSpritesTest(unittest.TestCase):
    def test_runtime_never_loads_sprite_crops(self):
        # Snake vision is colour/shape based; arena_bot/templates/*.png are optional test material only.
        for f in sorted((ROOT / 'arena_bot').glob('*.py')):
            src = f.read_text()
            self.assertNotIn("'templates'", src, f.name)
            self.assertNotIn('"templates"', src, f.name)
            self.assertNotIn('templates/', src.replace('arena_bot/templates/*.png', ''), f.name)


class AdaptiveGeometryTest(unittest.TestCase):
    @staticmethod
    def board(w, h, bg=(101, 101, 98), pad=12):
        img = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.uint8)
        img[:] = (40, 44, 50)
        img[pad:pad + h, pad:pad + w] = bg
        return img

    def test_club_and_chrome_shapes(self):
        g = estimate_geometry(self.board(347, 284))
        self.assertEqual((g['cols'], g['rows']), (21, 17))
        self.assertEqual(g['background'], (101, 101, 98))
        g = estimate_geometry(self.board(452, 300, (114, 113, 112)))
        self.assertEqual((g['cols'], g['rows']), (21, 14))

    def test_cut_board_is_not_guessed(self):
        img = self.board(347, 284)[:150]
        self.assertIsNone(estimate_geometry(img))

    def test_adapts_and_fails_closed_on_empty_board(self):
        tr = AdaptiveFlowTracker()
        obs = tr.observe(self.board(694, 568), timestamp=1.0)
        self.assertIsNone(obs.state)                    # no snake: never a state
        self.assertEqual((tr.config.cols, tr.config.rows), (21, 17))

    def test_recorded_chrome_frames_unchanged(self):
        import glob
        files = sorted(glob.glob(str(PROJECT / 'artifacts' / 'live-flow-board-*.png')))
        if not files:
            self.skipTest('private recorded frames not present')
        from PIL import Image
        from arena_bot import iqos_flow
        # v18.3: the live tracker runs at half resolution (HALF_RES_V18D); the reference is the same live config
        a, b = IQOSFlowTracker(iqos_flow.live_flow_config()), AdaptiveFlowTracker()
        for i, f in enumerate(files):
            img = np.asarray(Image.open(f).convert('RGB'))
            o1, o2 = a.observe(img, timestamp=i * 0.1), b.observe(img, timestamp=i * 0.1)
            self.assertEqual(o1.reason, o2.reason)
            self.assertEqual(o1.state.snake if o1.state else None, o2.state.snake if o2.state else None)
        self.assertEqual(b.adaptations, 0)


if __name__ == '__main__':
    unittest.main()
