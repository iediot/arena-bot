import unittest
from types import SimpleNamespace as NS
from unittest import mock
from arena_bot import v14_planner
from arena_bot.runtime import ContinuousController
from arena_bot.controller import Controller,Decision
from arena_bot.model import Direction,GameState,Plan
from arena_bot.maze import MazeState,MazeObservation
from arena_bot.timing import InputTiming

class Engine:
    def __init__(self):
        self.state=None;self.timing=None;self.period=None;self.tracker=object()
        self.last_grid=None;self.last_maze_walls=None;self.last_snake=None;self.last_change=None;self.sent=[]
    def process(self,frame,now=None):
        if frame=='bad':
            self.state=None
            return Decision(None,'player not found',stop=True)
        self.state=GameState(20,20,((frame,2),(frame-1,2)))
        self.last_snake=self.state.snake
        return Decision(Plan(Direction.DOWN,((frame,3),)),f'fresh {frame}',True)
    def command_sent(self,direction,now=None): self.sent.append(direction)

class RuntimeTests(unittest.TestCase):
    def test_new_round_resets_old_cell_and_tracker_but_retains_latency_seed(self):
        def factory():
            e=Engine();e.timing=InputTiming(initial_delay_ms=320);return e
        r=ContinuousController(factory);r.process(3,now=0)
        old_tracker=r.active.tracker
        r.blocked_player=(3,2)
        r.timing.command_sent(Direction.UP,r.state,now=.1)
        r.new_round(now=1)
        self.assertIsNot(r.active.tracker,old_tracker)
        self.assertIsNone(r.blocked_player)
        self.assertFalse(r.timing.pending)
        self.assertEqual(r.timing.delay_ms,320)
        self.assertIsNone(r.process(3,now=1.11).plan)
        self.assertIsNotNone(r.process(3,now=1.12).plan)
    def test_bad_frame_waits_and_two_fresh_frames_recover(self):
        r=ContinuousController(Engine)
        self.assertIsNotNone(r.process(3,now=0).plan)
        d=r.process('bad',now=.1)
        self.assertFalse(d.stop);self.assertIsNone(d.plan)
        self.assertIsNone(r.process(4,now=.5).plan)
        self.assertIsNone(r.process(5,now=.86).plan)
        d=r.process(6,now=.9)
        self.assertEqual(d.plan.path,((6,3),))
        self.assertFalse(r.recovering)
    def test_invalid_frame_resets_confirmation_and_never_uses_old_plan(self):
        r=ContinuousController(Engine);r.process('bad',now=0)
        r.process(4,now=.8);r.process('bad',now=.85)
        self.assertIsNone(r.process(7,now=.9).plan)
        self.assertEqual(r.process(8,now=.95).plan.path,((8,3),))
    def test_pending_input_settles_before_recovery(self):
        def factory():
            e=Engine();e.timing=NS(delay_ms=230,initial_delay_ms=230);return e
        r=ContinuousController(factory);r.suspend('focus changed',now=0)
        self.assertIsNone(r.process(3,now=.8).plan)
        self.assertIsNone(r.process(4,now=.95).plan)
        self.assertIsNotNone(r.process(5,now=1).plan)
    def test_dispatch_is_not_recorded_during_recovery(self):
        r=ContinuousController(Engine);r.suspend('board hidden',now=0)
        r.command_sent(Direction.LEFT,now=.1)
        self.assertEqual(r.active.sent,[])
    def test_long_absence_remains_waiting_not_a_stop(self):
        r=ContinuousController(Engine)
        for now in (0,1,10,60):
            result=r.process('bad',now=now)
            self.assertFalse(result.stop);self.assertIsNone(result.plan)

    def test_pending_input_cleared_but_delay_retained_after_gap(self):
        def factory():
            e=Engine();e.timing=InputTiming(initial_delay_ms=320);return e
        r=ContinuousController(factory);r.process(3,now=0)
        r.timing.command_sent(Direction.UP,r.state,now=.01)
        self.assertTrue(r.timing.pending)
        r.suspend('board hidden',now=.02)
        r.process(4,now=1.3);d=r.process(5,now=1.4)
        self.assertIsNotNone(d.plan)
        self.assertFalse(r.timing.pending)
        self.assertEqual(r.timing.delay_ms,320)

    def test_acknowledged_input_does_not_add_a_long_blind_recovery_pause(self):
        def factory():
            e=Engine();e.timing=InputTiming(initial_delay_ms=320);return e
        r=ContinuousController(factory);r.process(3,now=0)
        r.suspend('missed frame',now=.1)
        self.assertIsNone(r.process(4,now=.15).plan)
        self.assertIsNone(r.process(5,now=.21).plan)
        self.assertIsNotNone(r.process(6,now=.22).plan)

    def test_pending_settle_time_is_measured_from_actual_dispatch(self):
        def factory():
            e=Engine();e.timing=InputTiming(initial_delay_ms=230);return e
        r=ContinuousController(factory);r.process(3,now=0)
        r.timing.command_sent(Direction.UP,r.state,now=.01)
        r.suspend('missed frame',now=.8)
        self.assertIsNone(r.process(4,now=.91).plan)
        self.assertIsNone(r.process(5,now=.96).plan)
        self.assertIsNotNone(r.process(6,now=.97).plan)

    def test_frozen_board_never_resends_until_motion_and_two_fresh_frames(self):
        r=ContinuousController(Engine);r.process(3,now=0)
        r.suspend('Board stopped moving; input stopped',now=.1)
        for now in (.9,1,1.1,10,20):
            self.assertIsNone(r.process(3,now=now).plan)
        self.assertIsNone(r.process(4,now=21).plan)
        self.assertIsNotNone(r.process(5,now=21.1).plan)

    def test_focus_gap_discards_previous_confirmed_frame(self):
        r=ContinuousController(Engine);r.suspend('board hidden',now=0)
        self.assertIsNone(r.process(3,now=.8).plan)
        r.invalidate_view('Chrome is not in front',now=.85)
        self.assertIsNone(r.process(4,now=1).plan)
        self.assertIsNotNone(r.process(5,now=1.1).plan)

    def test_exhausted_retry_survives_unknown_frame_but_new_map_can_resume(self):
        class MazeEngine(Engine):
            kind='maze'
            def process(self,frame,now=None):
                if frame=='bad':
                    self.state=None
                    return Decision(None,'player not found',stop=True)
                self.state=frame;self.last_snake=frame.snake
                self.last_grid=(frame.width,frame.height);self.last_maze_walls=frame.walls
                return Decision(Plan(Direction.DOWN,((frame.player[0],frame.player[1]+1),)),'fresh')
        r=ContinuousController(MazeEngine)
        board=MazeState(9,5,(7,1),walls=frozenset({(0,0)}))
        r.process(board,now=0);r.active.retry_budget=0
        r.process('bad',now=.1)
        for now in (.9,1,2,10):
            self.assertIsNone(r.process(board,now=now).plan)
        noisy=MazeState(9,5,(7,1),walls=frozenset({(1,0)}))
        self.assertIsNone(r.process(noisy,now=10.1).plan)
        self.assertIsNone(r.process(noisy,now=10.2).plan)
        # A new level may spawn at the same coordinate, but has a different map.
        new=MazeState(9,5,(7,1),walls=frozenset({(x,0) for x in range(1,8)}))
        r.process(new,now=11)
        self.assertIsNotNone(r.process(new,now=11.1).plan)

    def test_real_maze_controller_dropped_keys_stay_bounded_with_default_planner(self):
        # The default planner may pick another direction while the flame moves; that is a new decision, not a retry
        # of the same key. The total stays small, the backoff keeps growing and the reason names the input.
        times,r,board=self._dropped_keys_run(1200)
        self.assertLessEqual(len(times),12)
        self.assertGreater(60-times[-1],4.0)
        self.assertTrue(r.input_blocked)

    def test_real_maze_controller_dropped_keys_cannot_refill_retry_budget(self):
        # One fixed planner choice (corner re-rating off), so that every key here is a retry.
        with mock.patch.object(v14_planner,'MAZE_CORNERED_V24',False):
            self._check_dropped_keys_retry_budget()

    def _dropped_keys_run(self,frames):
        class Tracker:
            def observe(self,frame,timestamp=None): return MazeObservation(frame,'ok')
            def reset(self): pass
        walls=frozenset({(x,y) for x in range(9) for y in range(5)
                         if x in (0,8) or y in (0,4)} | {(x,2) for x in range(2,7)})
        def board(player,enemy):
            return MazeState(9,5,player,pellets=frozenset({(7,3)}),walls=walls,
                             enemies=frozenset({enemy}))
        r=ContinuousController(lambda:Controller(None,kind='maze',tracker=Tracker()))
        times=[]
        for i in range(frames):
            now=i*.05
            frame=board((7,1),(1+i%3,3))
            decision=r.process(frame,now=now)
            self.assertFalse(decision.stop)
            if decision.plan and decision.plan.direction:
                # The adapter reports dispatch, but the simulated game drops it.
                times.append(now)
                r.command_sent(decision.plan.direction,now=now)
        return times,r,board

    def _check_dropped_keys_retry_budget(self):
        times,r,board=self._dropped_keys_run(240)
        # v8 owner update (REQ-CORE-1/3, documented in the core report): the
        # player is stopped against the wall at (8,1) and cannot move without
        # input. Guarantees kept: the inner budget is never refilled by these
        # frames (initial key + exactly ONE retry), then MAX_WALL_REISSUES single
        # re-issues, then only a slow backoff (>= REISSUE_BACKOFF_S apart) with an
        # explicit "input may not be reaching the game" reason -- a small bounded
        # total, never a silent forever wait and never key spam.
        cc=ContinuousController
        first=2+cc.MAX_WALL_REISSUES
        self.assertGreaterEqual(len(times),first)
        slow=times[first-1:]
        self.assertTrue(all(b-a>=cc.REISSUE_BACKOFF_S-1e-9 for a,b in zip(slow,slow[1:])),times)
        self.assertLessEqual(len(times),first+int(12/cc.REISSUE_BACKOFF_S))
        self.assertTrue(r.recovering)
        self.assertTrue(r.input_blocked)
        self.assertIn('Input may not be reaching the game',r.process(board((7,1),(2,3)),now=11.99).reason)
        self.assertIsNone(r.process(board((7,2),(1,3)),now=12).plan)
        self.assertIsNotNone(r.process(board((7,2),(2,3)),now=12.1).plan)
