"""Continuous screen control: wait and reacquire instead of ending on lost frames.

Only expected controller stops are recoverable here. Native I/O failures, Escape
and user cancellation remain the caller's hard stops. No keys are generated while
recovering, and a fresh plan is required after two recognized frames.
"""
from dataclasses import replace
from copy import deepcopy
import time
from .controller import Decision


class ContinuousController:
    def __init__(self,factory,*,settle_seconds=.75,stable_frames=2):
        self.factory=factory
        self.active=factory()
        self.settle_seconds=settle_seconds
        self.stable_frames=stable_frames
        self.recovering=False
        self.reason=''
        self.recoveries=0
        self.ready_after=0
        self.probe=None
        self.valid_frames=0
        self.probe_grid=None
        self.blocked_player=None
        self.blocked_board=None
        self.require_motion=False
        self.stopped_scene=None
        self.fresh_plan_requested=False
        self.wall_reissues=0
        self.fast_adoptions=0
        self.prekeys=0
        self._prekey_helper=None
        self._reset_reissue()

    @property
    def current(self):
        return self.probe if self.recovering and self.probe is not None else self.active
    @property
    def kind(self):
        return getattr(self.current,'kind','flow')
    @property
    def state(self):
        return self.current.state if not self.recovering or self.probe is not None else None
    @property
    def timing(self):
        return self.current.timing
    @property
    def period(self):
        return self.current.period

    def suspend(self,reason,now=None):
        now=time.monotonic() if now is None else now
        # Recovery always ends by replanning from its own confirmed frame.
        self.fresh_plan_requested=False
        if self.recovering:
            return
        self.recovering=True
        self.reason=reason
        self.recoveries+=1
        timing=self.active.timing
        delay=timing.delay_ms/1000 if timing else 0
        # Let any previous turn leave the input pipeline before a replacement.
        settle=max(self.settle_seconds,3*delay+.25)
        if timing is not None and hasattr(timing,'pending'):
            # An acknowledged turn needs no additional queue-draining pause.
            # For an old pending turn, count from dispatch, not from the error.
            sent=getattr(timing,'pending_since',None)
            self.ready_after=(max(now+.1,(now if sent is None else sent)+settle)
                              if timing.pending else now+.1)
        else:
            self.ready_after=now+settle
        self.probe=None
        self.valid_frames=0
        self.probe_grid=None
        state=self.active.state
        # A perception gap must not refill an exhausted per-cell retry budget.
        # last_snake remains available when the latest frame has no player.
        exhausted=getattr(self.active,'kind','flow')=='maze' and getattr(self.active,'retry_budget',1)<=0
        unacknowledged='not acknowledged' in reason
        parked_stop=getattr(self.active,'kind','flow')=='maze' and reason.startswith(
            ('Board stopped moving','Player parked while enemies move'))
        snake=state.snake if state is not None else self.active.last_snake
        self.blocked_player=snake[0] if snake and (exhausted or unacknowledged or parked_stop) else None
        if self.blocked_player!=self.reissue_cell:
            self._reset_reissue(self.blocked_player)
        self.blocked_board=(self._board_key(state) if state is not None else
                            (getattr(self.active,'last_grid',None),getattr(self.active,'last_maze_walls',None)))
        self.require_motion=unacknowledged or reason.startswith(('Board stopped moving','Player parked while enemies move'))
        self.stopped_scene=self._scene(state) if state is not None else (snake,())

    @staticmethod
    def _board_key(state):
        # Same cell-space identity as Controller._geometry_key (v8 core contract).
        return ((state.width,state.height,getattr(state,'wrap',False),getattr(state,'geometry_epoch',None)),
                getattr(state,'walls',None))

    @staticmethod
    def _same_grid(a,b):
        if len(a)!=len(b):          # a controller recorded only (width, height)
            return tuple(a[:2])==tuple(b[:2])
        return tuple(a)==tuple(b)

    @staticmethod
    def _scene(state):
        return (state.snake,getattr(state,'enemies',()))

    def _new_board(self,state):
        grid,walls=self._board_key(state)
        if self.blocked_board is None:
            return False
        old_grid,old_walls=self.blocked_board
        if old_grid is None and old_walls is None:
            # nothing was known before this recovery (Start / new round): the first board is new.
            return True
        if old_grid is not None and not self._same_grid(grid,old_grid):
            return True
        # Match Controller's level-change tolerance: a few occluded wall tiles
        # must not reset an exhausted input budget.
        return old_walls is not None and walls is not None and len(walls ^ old_walls)>5

    def _fresh_controller(self):
        fresh=self.factory()
        # Preserve the recognizer's proven body order, but clear decision and
        # pending-command history. Existing map fingerprints still detect levels.
        fresh.tracker=self.active.tracker
        for name in ('last_grid','last_maze_walls','maze_planner','flow_planner'):
            if hasattr(self.active,name): setattr(fresh,name,getattr(self.active,name))
        if fresh.timing and self.active.timing:
            if hasattr(self.active.timing,'reset_tracking'):
                fresh.timing=deepcopy(self.active.timing)
                fresh.timing.reset_tracking()
            else:
                fresh.timing.initial_delay_ms=self.active.timing.delay_ms
        return fresh

    def invalidate_view(self,reason,now=None):
        now=time.monotonic() if now is None else now
        self.suspend(reason,now)
        self.reason=reason
        self.probe=None
        self.valid_frames=0
        self.probe_grid=None
        self.ready_after=max(self.ready_after,now+.1)

    def new_round(self,now=None):
        """Discard old body/map/retry history after an acknowledged restart.

        Preserve the latency seed, while learning the new level's speed afresh.
        """
        delay=self.timing.delay_ms if self.timing is not None else None
        flush=getattr(self.timing,'flush',None)     # Snake v2: persist the learned timing of the round
        if flush is not None:
            try:
                flush()
            except Exception:
                pass
        self.active=self.factory()
        if delay is not None and self.active.timing is not None:
            self.active.timing.initial_delay_ms=delay
        self.recovering=False;self.probe=None
        self.blocked_player=None;self.blocked_board=None
        self.require_motion=False;self.stopped_scene=None
        self._reset_reissue()
        self.suspend('Starting next round',now=now)

    def request_fresh_plan(self):
        """Plan again from the next recognized frame, without a reset or settle wait.

        Use after a dialog withheld this controller's decisions while the
        board was already acquired: a parked Maze player may never produce
        another decision on its own. Tracker, timing and history are kept.
        """
        self.fresh_plan_requested=True

    def _waiting(self):
        return Decision(None,'Waiting to resume · '+self.reason)

    # v8 REQ-CORE-1: an IQOS-like Maze player STOPS at a wall without a key, so
    # after a dropped key at a wall stop "wait for player movement" waited
    # forever (reproduced by the reviewer: 284 frames without a key, then caught).
    # When the blocked player is visibly stopped against a wall (known heading,
    # next cell a wall: no motion is possible without input), recovery may
    # re-issue ONE fresh, fully re-planned key per settle period, at most
    # MAX_WALL_REISSUES per blocked cell (no inner retry). A moving or
    # unknown-heading player keeps the block (no key spam), a still board still
    # waits for visible motion (pause/overlay), and every re-issue passes the
    # normal planner/forecast/threat gates of a fresh decision.
    #
    # v8 REQ-CORE-3: the per-cell budget is REFILLED once the player is seen off
    # the stopped cell on REISSUE_RESET_FRAMES consecutive recognized frames
    # outside recovery (only a key that acted can move a wall-stopped player;
    # frames without a state never count). An EXHAUSTED episode (every
    # re-issue dropped) is not a silent forever wait: while still wall-stopped
    # and the board moves, a slow backoff re-issue continues (4 s, 8 s, then
    # every 16 s: <= 1 key / 16 s), each still a fresh fully gated decision,
    # and the waiting reason / ``input_blocked`` say explicitly that input may
    # not be reaching the game.
    MAX_WALL_REISSUES=2
    REISSUE_RESET_FRAMES=2
    REISSUE_BACKOFF_S=4.0
    REISSUE_BACKOFF_MAX_S=16.0

    def _reissue_wait(self,now):
        """Seconds until the next re-issue is allowed at the blocked cell (0 = now)."""
        if self.reissues<self.MAX_WALL_REISSUES:
            return 0.0
        k=self.reissues-self.MAX_WALL_REISSUES
        gap=min(self.REISSUE_BACKOFF_MAX_S,self.REISSUE_BACKOFF_S*2**k)
        last=self.reissue_last if self.reissue_last is not None else now
        return max(0.0,last+gap-now)

    def _note_motion(self):
        """Refill the wall-stop budget after observed motion off the stopped cell."""
        st=self.active.state
        if self.reissue_cell is None or st is None or not getattr(st,'snake',None):
            if st is None:
                self.off_frames=0      # perception gap: never counts as motion
            return
        if st.snake[0]==self.reissue_cell:
            self.off_frames=0
            return
        self.off_frames+=1
        if self.off_frames>=self.REISSUE_RESET_FRAMES:
            self._reset_reissue()

    def _reset_reissue(self,cell=None):
        self.reissue_cell,self.reissues,self.reissue_last,self.off_frames=cell,0,None,0
        self.input_blocked=False

    def _wall_stopped(self,state):
        if getattr(self.probe,'kind','flow')!='maze' or not hasattr(state,'passable'):
            return False
        heading=getattr(state,'direction',None)
        if heading is None:
            return False
        return not state.passable(state.neighbor(state.player,heading))

    # fresh-v8 FRESH-REQ-1: during a freeze every flame is a static edible
    # (blue) sprite and a wall-stopped player cannot move without input, so the
    # whole scene is legitimately still: "wait for visible movement" deadlocked
    # the wall-stop re-issue above until the freeze (the blue-hunt window)
    # expired. Only for an ALREADY-DECIDED wall-stop re-issue (same blocked
    # cell, known heading into a wall, unchanged per-cell budget and slow
    # backoff, fresh fully gated plan after stable frames) is a still scene
    # accepted, and only when no moving (normal) flame is visible: all flames
    # frozen/edible, or none left at all (ROOT 22:55: after every blue flame
    # was eaten, with no respawn evidence, the old guard parked the player
    # forever at a wall stop). A paused or still board with normal flames,
    # an obscured/overlaid frame (no recognized state), an unknown heading or a
    # moving player keep waiting exactly as before. Unknown icons are reported
    # in BOTH enemies and hazards by the recognizer (static sprites: the one
    # saved real freeze shows a bust icon from f733), so hazards are not
    # counted as moving flames; any real motion changes the scene anyway.
    @staticmethod
    def _frozen_board(state):
        frozen=frozenset(getattr(state,'frozen_enemies',None) or ())
        edible=frozenset(getattr(state,'edible_enemies',None) or ())
        hazards=frozenset(getattr(state,'hazards',None) or ())
        moving=frozenset(getattr(state,'enemies',None) or ())-frozen-edible-hazards
        return not moving

    def process(self,frame,now=None):
        now=time.monotonic() if now is None else now
        if not self.recovering:
            result=self.active.process(frame,now=now)
            # Consume a pending request only on a recognized captured frame.
            # replan_current reuses that frame's state: no second observation.
            if self.fresh_plan_requested and not result.stop and self.active.state is not None:
                self.fresh_plan_requested=False
                if result.plan is None and hasattr(self.active,'replan_current'):
                    result=self.active.replan_current(now=now)
                    if not result.stop:
                        result=replace(result,reason='Fresh round plan · '+result.reason)
            self._note_motion()
            if not result.stop:
                return result
            self.suspend(result.reason,now)
            return self._waiting()
        if now<self.ready_after:
            return self._waiting()
        if self.probe is None:
            self.probe=self._fresh_controller()
        result=self.probe.process(frame,now=now)
        state=self.probe.state
        if result.stop or state is None or state.confidence<.8:
            self.reason=result.reason
            self.valid_frames=0
            self.probe_grid=None
            # A temporal error needs a clean controller baseline, not a stale plan.
            if result.reason.startswith(('Missed a movement','Turn was not acknowledged','Board stopped moving')):
                self.probe=None
            pre=self._prekey(frame,now) if state is None else None
            return pre if pre is not None else self._waiting()
        fresh_board=self._new_board(state)
        if fresh_board:
            self.blocked_player=None
            self.require_motion=False
            self._reset_reissue()
        reissue=False
        if self.blocked_player is not None and state.snake[0]==self.blocked_player:
            if not self._wall_stopped(state):
                self.reason='Waiting for player movement before sending another turn'
                self.valid_frames=0
                return self._waiting()
            wait=self._reissue_wait(now)
            if wait>0:
                self.input_blocked=True
                self.reason=(f'Input may not be reaching the game: {self.reissues} wall-stop re-issues '
                             f'unacknowledged at {self.blocked_player}; next slow re-issue in {wait:.0f} s')
                self.valid_frames=0
                return self._waiting()
            reissue=True
        if (self.require_motion and self._scene(state)==self.stopped_scene
                and not (reissue and self._frozen_board(state))):
            self.reason='Board is still; waiting for visible movement'
            self.valid_frames=0
            return self._waiting()
        grid=(state.width,state.height)
        self.valid_frames=self.valid_frames+1 if grid==self.probe_grid else 1
        self.probe_grid=grid
        # a NEW board (level start / first board of a round) is adopted on its first recognised frame:
        # the player stands idle until its first key while the flames already run (live: first key 0.11-0.21 s
        # after the first clear frame, waiting for a second frame that came 166 ms later in the median).
        need=(1 if (fresh_board and self.FAST_NEW_BOARD and not reissue
                    and getattr(self.probe,'kind','flow')=='maze') else self.stable_frames)
        if self.valid_frames<need:
            return self._waiting()
        if need==1 and self.valid_frames==1:
            if result.plan is None:
                return self._waiting()      # next frame: the ordinary replan path below (no double observe)
            # This frame's own decision (the probe has just planned it from this very frame): send it now.
            self.fast_adoptions+=1
            self.active=self.probe
            self.probe=None
            self.recovering=False
            self._prekey_reset()
            return replace(result,reason='Resumed (new board) · '+result.reason)
        # Replan from this exact frame; never replay the first probe's old plan.
        if hasattr(self.probe,'replan_current'):
            result=self.probe.replan_current(now=now)
        else:
            self.probe.last_snake=None
            self.probe.last_change=None
            result=self.probe.process(frame,now=now)
        if result.stop or result.plan is None:
            self.reason=result.reason
            if not (not result.stop and getattr(self.probe,'kind','flow')=='flow'
                    and getattr(self.probe,'FLOW_ADOPT_V197',False)):
                self.valid_frames=0
            return self._waiting()
        self.active=self.probe
        self.probe=None
        self.recovering=False
        self._prekey_reset()
        if reissue:
            self.reissues+=1
            self.wall_reissues+=1
            self.reissue_last=now
            self.off_frames=0
            if hasattr(self.active,'retry_budget'):
                self.active.retry_budget=0      # one key per re-issue; movement refills it
            kind='re-issue' if self.reissues<=self.MAX_WALL_REISSUES else 'slow re-issue'
            return replace(result,reason=f'Resumed · {kind} {self.reissues}/{self.MAX_WALL_REISSUES} '
                                         f'at wall stop · '+result.reason)
        return replace(result,reason='Resumed · '+result.reason)

    def command_sent(self,direction,now=None):
        if not self.recovering:
            return self.active.command_sent(direction,now=now)
        helper=self._prekey_helper
        if helper is not None:
            helper.sent(direction,time.monotonic() if now is None else now)


    FAST_NEW_BOARD=True

    # level-start countdown pre-key (arena_bot/countdown.py). While a level's "Incepe in 3/2/1 / Go!"
    # countdown dims the board, the normal recogniser finds no player; the helper reads the dimmed board at cell
    # level, plans with its own planner instance and returns the first move, repeated every REPEAT_S, as a decision
    # that is sent but never tracked (recovering: command_sent does not reach the controller). Live, a key
    # pressed during the respawn freeze is applied when the freeze ends (20261209T065423707Z t=72.92 -> move at
    # 73.81); if the countdown behaves the same, the player starts with the flames instead of ~0.95 s later.
    PREKEY=True

    def _prekey(self,frame,now):
        if not self.PREKEY or frame is None or getattr(self.active,'kind','flow')!='maze':
            return None
        helper=self._prekey_helper
        if helper is None:
            try:
                from .countdown import CountdownPrekey
                helper=self._prekey_helper=CountdownPrekey()
            except Exception:
                self.PREKEY=False
                return None
        try:
            blocked=self.blocked_board if self.blocked_board is not None else (None,None)
            dec=helper.offer(frame,now,blocked_walls=blocked[1])
        except Exception:
            helper.errors+=1
            return None
        if dec is not None:
            self.prekeys+=1
        return dec

    def _prekey_reset(self):
        helper=self._prekey_helper
        if helper is not None:
            helper.reset()
