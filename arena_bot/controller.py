"""Closed-loop decisions: one command per observed board movement.

Maze recovery (kind == "maze" only; Flow behaves exactly as before)
-------------------------------------------------------------------
* A parked player (same cell) is re-planned from the FRESH recognised frame
  when enemies or pellets change, throttled to one evaluation per
  ``MAZE_REEVAL_S`` and never on an identical scene. A direction already
  issued at this cell is not issued again, no plan is returned while a turn
  is pending, and nothing is returned for an unrecognised frame.
* A pending turn that times out while the player is parked gets at most
  ``MAZE_RETRIES`` fresh retries per cell (budget refilled on real movement or
  a new layout). The retry is re-planned from the current state and must be
  open and outside one-step enemy reach from the observed cell; otherwise the
  controller stops with a "Retry refused" reason. A timeout while the player
  is still moving (e.g. a buffered turn that never became legal) stops as
  before. Without input timing, a key reported through ``command_sent`` that
  is not followed by movement within ``MAZE_ACK_TIMEOUT_S`` is treated the
  same way.
* "Board stopped moving" means neither the player nor any enemy changed for
  ``stale_timeout``. Enemies moving around a parked player keep the loop
  alive for at most ``MAZE_MAX_PARK_FACTOR * stale_timeout``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from .model import Direction, Plan
from .planner import choose_move
from .vision import VisionTracker

@dataclass
class Decision:
    plan: Plan | None
    reason: str
    changed: bool = False
    stop: bool = False
    retry: bool = False
    prekey: bool = False   # countdown pre-key (runtime recovery, no recognised state): send, never track

class Controller:
    MAZE_REEVAL_S = 0.06        # min interval between parked re-evaluations
    MAZE_RETRIES = 1            # fresh retries per parked cell
    MAZE_ACK_TIMEOUT_S = 0.8    # untimed: key without movement counts as lost
    MAZE_MIN_PARK_S = 0.25      # parked = same cell for max(this, 2 * period)
    MAZE_MAX_PARK_FACTOR = 4.0  # parked with moving enemies: stop after factor*stale_timeout

    def __init__(self, config, stale_timeout=1.5, kind="flow", tracker=None, input_delay_ms=None, transient_grace_ms=0, max_missed_steps=1, motion_tracking=False):
        self.kind = kind
        if tracker is not None:
            self.tracker=tracker
        elif kind == "maze":
            from .maze import MazeVision
            self.tracker = MazeVision(config)
        else:
            self.tracker = VisionTracker(config)
        if kind=='maze' and motion_tracking:
            from .maze_motion import MotionTracker
            self.tracker=MotionTracker(self.tracker)
        self.stale_timeout = stale_timeout
        self.last_snake = None
        self.last_change = None
        self.last_command = None
        self.period = None
        self.moves = 0
        self.state = None
        self.transient_grace=transient_grace_ms/1000
        self.uncertain_since=None
        self.max_missed_steps=max_missed_steps
        self.last_grid=None
        self.last_maze_walls=None
        self.timing = None
        self.last_sent = None
        self.maze_planner = None
        self.retries = 0
        self.escapes = 0            # plans issued from escape_forecasts (worst case blocked)
        self.holds = 0              # turns withheld: follow-up turn not reachable in time
        self.early_retries = 0      # pending keys proven impossible at a parked cell
        self.commit_replans = 0     # decisions re-planned because a committed segment was raced
        self.missed_turns = 0       # pending keys proven to have missed their planned turn (v7 F2)
        self.cancels = 0            # heading keys sent to cancel a stale buffered turn (v7 F2)
        self.pipelined = 0          # keys planned while a turn was still in flight (v7)
        self._now = None
        self._reset_recovery()
        # Snake planner (Flow). 'v1' = arena_bot.flow_planner.FlowPlanner (BFS + virtual-snake check,
        # tail chase, Hamiltonian cycle with shortcuts); 'legacy' = planner.choose_move. The instance is
        # kept across recovery probes (runtime._fresh_controller) so one round = one planner object.
        self.flow_planner=None
        if kind=="flow" and self.FLOW_PLANNER=='v1':
            try:
                from .flow_planner import FlowPlanner
                self.flow_planner=FlowPlanner()
            except Exception:
                self.flow_planner=None
        if input_delay_ms is not None:
            if kind=="flow" and self.FLOW_TIMING=='v2':
                from .flow_timing import FlowTiming
                self.timing=FlowTiming(initial_delay_ms=input_delay_ms)
            elif kind=="flow":
                from .timing import InputTiming
                self.timing=InputTiming(initial_delay_ms=input_delay_ms)
            else:
                from .maze_timing import MazeInputTiming
                self.timing=MazeInputTiming(initial_delay_ms=input_delay_ms)

    # ------------------------------------------------------------ recovery state

    def _reset_recovery(self):
        """Forget per-layout Maze recovery bookkeeping."""
        self._intent=None           # (direction, planned landing cell) of the pending key
        self._stale_watch=None      # re-adopted missed key awaiting a safe override
        self._last_rev=None         # (time, food left) of the last issued reversal (F4 damping)
        self.retry_budget=self.MAZE_RETRIES
        self.player_since=None     # time the player entered its current cell
        self.alive_key=None        # (player, enemies) of the last frame
        self.alive_time=None       # last time player or an enemy changed
        self.eval_scene=None       # (enemies, pellets) of the last evaluation
        self.eval_time=None
        self.issued_here=None      # direction last returned at the current cell
        self._sent_dir=None        # key reported by command_sent, cleared by movement
        self._sent_time=None
        self._sent_cell=None
        self._retry_planned=False
        self._bend=None             # v8 bend bracket in flight: dict(dir, corner, cells, sent, last, dups)
        self._bend_plan=None        # bracket info of the decision just returned (armed by command_sent)
        self._presend=None          # pre-sent buffered turn in flight (armed by command_sent)
        self._presend_plan=None     # pre-send info of the decision just returned
        self._chain_plan=None       # bend chain info of the decision just returned
        self._presend_snap=None     # _presend before this frame's decision (command_deferred restores it)
        self._ignore_pending=False  # forecast as if no key were in flight (pre-send review only)

    def _player_moved(self,state,now):
        self.retry_budget=self.MAZE_RETRIES
        self._watchdog_cell=None
        self.player_since=now
        self.eval_scene=self._maze_scene(state)
        self.eval_time=now
        self.issued_here=None
        self._sent_dir=self._sent_time=self._sent_cell=None

    def command_sent(self,direction,now=None):
        now=time.monotonic() if now is None else now
        self._defer_stale=None
        if self.kind=='maze' and self.state is not None:
            if self._retry_planned:
                self.retry_budget-=1
                self._retry_planned=False
            self.last_sent=direction
            self._sent_dir,self._sent_time,self._sent_cell=direction,now,self.state.player
        b=self._bend
        t=self.timing
        rep,self._presend_repeat=getattr(self,'_presend_repeat',False),False
        ps=getattr(self,'_presend',None)
        if (rep and ps is not None and t is not None and direction is ps['dir']
                and getattr(t,'pending_direction',None) is direction):
            # just-in-time repeat of the pre-sent key: never a new tracked key.
            ps['repeated']=True
            note=getattr(t,'note_duplicate',None)
            if note is not None:
                note(direction,now)
            self.presend_repeats=getattr(self,'presend_repeats',0)+1
            return
        if (b is not None and b.get('sent') is not None and direction is b['dir'] and t is not None
                and getattr(t,'pending',False) and getattr(t,'pending_direction',None) is direction):
            # v8 bend bracket repeat of the pending key: never a new tracked key.
            note=getattr(t,'note_duplicate',None)
            if note is not None:
                try:
                    note(direction,now)
                except TypeError:       # timing doubles without ``now``
                    note(direction)
            b['last']=now
            return
        self._bend=None             # any other key ends a bracket (keys stay ordered)
        plan_b,self._bend_plan=self._bend_plan,None
        plan_ps,self._presend_plan=self._presend_plan,None
        plan_ch,self._chain_plan=getattr(self,'_chain_plan',None),None
        if self._flow_v2() and self.state is not None:
            ch,self._flow_chain=getattr(self,'_flow_chain',None),None
            planned,self._flow_planned=getattr(self,'_flow_planned',None),None
            if ch is not None and ch[0] is direction and self.timing.pending:
                self.timing.chain_sent(direction,now,planned=ch[1])
            else:
                self.timing.command_sent(direction,self.state,now,planned=planned)
            return
        if self.timing is not None and self.state is not None:
            if (plan_ch is not None and plan_ch['dir'] is direction and getattr(self.timing,'pending',False)
                    and getattr(self.timing,'chain_sent',None)):
                tracked=self.timing.chain_sent(direction,self.state,now)
            else:
                tracked=self.timing.command_sent(direction,self.state,now)
            if self.kind=='maze':
                nk=getattr(self.timing,'pipelined_key',None)
                if tracked and plan_ps is not None and plan_ps['dir'] is direction and nk is None:
                    self._presend=dict(plan_ps,sent=now)
                    self.presends=getattr(self,'presends',0)+1
                    self._ps_count('SENT')
                elif not (tracked and nk is not None and nk[0] is direction):
                    self._presend=None      # any other non-pipelined key replaces the pre-sent turn
            if self.kind=='maze' and tracked and plan_b is not None and plan_b['dir'] is direction:
                self._bend=dict(plan_b,sent=now,last=now,dups=0,uncertain=self._latency_uncertain())
            if self.kind=='maze' and tracked:
                self._stale_watch=None
            if self.kind=='maze' and tracked and not getattr(self.timing,'pending_pipelined',True):
                # Cell where this key was planned to act (forecast landing).
                self._intent=(direction,getattr(self,'_plan_landing',None) or self.state.player)

    def _snap_decision(self):
        """Issue bookkeeping as it was before this frame's decision (for command_deferred)."""
        b=self._bend
        self._decision_snap=(self.issued_here,self.last_command,self.moves,self.pipelined,self._retry_planned,
                             self._last_rev,self._bend_plan,b,b['dups'] if b is not None else None)
        self._presend_snap=self._presend
        self._defer_stale=None      # stale pending record removed by THIS frame's override (review C-1)

    def command_deferred(self,direction,now=None):
        """The returned ``direction`` was NOT sent (dispatch cadence gate, client
        70/100 ms throttle). Undo the issue bookkeeping that decision made and
        force a fresh plan on the next frame (eval_scene/eval_time cleared).
        Nothing is recorded as sent: no timing call, no pending key, no retry
        budget consumed. True if a rollback happened (Maze only)."""
        snap=getattr(self,'_decision_snap',None)
        self._decision_snap=None
        if self.kind!='maze' or snap is None:
            return False
        (self.issued_here,self.last_command,self.moves,self.pipelined,self._retry_planned,
         self._last_rev,self._bend_plan,b,dups)=snap
        if b is not None and b is self._bend:
            b['dups']=dups
        stale,self._defer_stale=getattr(self,'_defer_stale',None),None
        self._presend_plan=None
        self._chain_plan=None
        self._presend_repeat=False
        ps=getattr(self,'_presend_snap',None)
        if stale is not None and self.timing is not None:
            # The unsent override/cancel leaves the stale key in flight: re-adopt and watch it so
            # the watch branch of _missed_turn overrides it again on a compliant frame.
            self.timing.restore_pending(stale)
            if ps is not None and ps['dir'] is stale[0]:
                # an unsent override of a pre-sent turn -> the pre-sent turn is still in
                # flight and keeps being reviewed (no stale watch: it has not missed anything).
                self._presend=ps
            else:
                self._stale_watch=stale
        self.eval_scene=self.eval_time=None
        self.deferred_keys=getattr(self,'deferred_keys',0)+1
        return True

    @staticmethod
    def _geometry_key(state):
        """Board identity in CELL space (v8 core contract): dims, wrap and the
        recognizer's optional ``geometry_epoch``. Pixel pitch/origin and the
        bot window size never enter it."""
        return (state.width,state.height,getattr(state,'wrap',False),getattr(state,'geometry_epoch',None))

    @staticmethod
    def _maze_scene(state):
        # Freeze/thaw and pickups can change a safe plan without player motion.
        # edible_enemies: a blue -> dangerous transition must re-plan at once.
        return (state.enemies,state.pellets,state.bonuses,state.powerups,
                state.frozen_enemies,state.hazards,state.enemy_predictions,
                getattr(state,'tracked_enemies',frozenset()),
                frozenset(getattr(state,'edible_enemies',None) or ()))

    # PLANNER-REUSE: 'mcts' = vendored
    # montecarlo_pacman (MIT) near threats/blue, legacy MazePlanner tour otherwise
    # (arena_bot/mcts_planner.py); 'legacy' = MazePlanner only.
    # v11: 'junction' = deterministic belief + tactic + junction-path planner (arena_bot/junction_planner.py),
    # MCTS off. 'mcts' (v10b) and 'legacy' stay selectable.
    # v14: 'v14' = time-indexed safe-path search (arena_bot/v14_planner.py) on the v11 belief facade; default ON
    # in this tree. 'junction' (v11/v12) stays selectable.
    MAZE_PLANNER='v14'

    def _ensure_maze_planner(self):
        if self.maze_planner is None:
            if self.MAZE_PLANNER=='v14':
                from .v14_planner import V14MazePlanner
                self.maze_planner=V14MazePlanner()
            elif self.MAZE_PLANNER=='junction':
                from .junction_planner import JunctionMazePlanner
                self.maze_planner=JunctionMazePlanner()
            elif self.MAZE_PLANNER=='mcts':
                from .mcts_planner import MctsMazePlanner
                self.maze_planner=MctsMazePlanner()
            else:
                from .maze import MazePlanner
                self.maze_planner=MazePlanner()
        return self.maze_planner

    # ------------------------------------------------------------ runtime fixes

    # a remembered power-up icon that BLINKS before it expires is read in its dim phase as an
    # unknown static sprite -> enemies + hazards ('H') while the icon leaves ``powerups``. Live 20261209T070126493Z
    # t=52.9-55.5: the goldRush diamond at (1,3) alternated diamond / 'H' every ~0.16 s; the planner chased it on
    # icon frames and fled it ("flee ... right") on hazard frames until it expired (diamond missed; 8 such reversal
    # keys in 3 v16.4 games, 23 in the v16.2 clean set). The tracker's own blink hold covers only cyan icons. A
    # hazard cell that held an icon within ICON_BLINK_S and has no identified flame (enemies that are not hazards)
    # within one cell is put back as that icon. Only real sightings refresh the memory, so a sprite that stays
    # longer than ICON_BLINK_S is a hazard again.
    ICON_BLINK_RESTORE=True
    ICON_BLINK_S=0.45

    def _icon_blink_restore(self,state,now):
        if not self.ICON_BLINK_RESTORE:
            return state
        mem=getattr(self,'_icon_mem',None)
        if mem is None or getattr(self,'_icon_mem_geo',None)!=(state.width,state.height):
            mem=self._icon_mem={}
            self._icon_mem_geo=(state.width,state.height)
        kinds=dict(getattr(state,'powerup_kinds',None) or ())
        for c in state.powerups:
            mem[c]=(now,kinds.get(c))
        for c in [c for c,(t,_k) in mem.items() if now-t>self.ICON_BLINK_S or c==state.player]:
            del mem[c]
        hz=frozenset(getattr(state,'hazards',None) or ())
        if not hz or not mem:
            return state
        flames=frozenset(state.enemies)-hz
        back=set()
        for c in hz:
            if c not in mem or c in state.powerups or c==state.player:
                continue
            if c in flames or any(state.neighbor(c,d) in flames for d in Direction):
                continue
            back.add(c)
        if not back:
            return state
        try:
            extra={}
            if hasattr(state,'powerup_kinds'):
                pk=dict(getattr(state,'powerup_kinds',None) or ())
                pk.update({c:mem[c][1] for c in back if mem[c][1] is not None})
                extra['powerup_kinds']=frozenset(pk.items())
            out=replace(state,enemies=frozenset(state.enemies)-back,hazards=hz-back,
                        powerups=frozenset(state.powerups)|back,
                        enemy_predictions=frozenset(getattr(state,'enemy_predictions',()) or ())-back,**extra)
        except (TypeError,ValueError):
            return state
        self.icon_blink_restores=getattr(self,'icon_blink_restores',0)+1
        return out

    # prior cell time (ms) per board size, from 207k live ticks (v16.2 clean set + v16.4); the
    # session's own last measured tick for that size wins. See MazeInputTiming.seed_tick.
    TICK_SEED=True
    TICK_SEED_MS={(21,15):163.0,(23,15):148.0,(23,17):138.0,(25,17):128.0}

    def _seed_tick(self,state):
        t=self.timing
        if not self.TICK_SEED or t is None or getattr(t,'tick_ms',None) is not None:
            return
        fn=getattr(t,'seed_tick',None)
        if fn is None:
            return
        key=(state.width,state.height)
        ms=(getattr(t,'tick_memory',None) or {}).get(key) or self.TICK_SEED_MS.get(key)
        if ms is not None and fn(ms):
            self.tick_seeds=getattr(self,'tick_seeds',0)+1

    def _learn_tick(self,state):
        t=self.timing
        if t is None or getattr(t,'tick_seeded',True):
            return
        tick=getattr(t,'tick_ms',None)
        f=float(getattr(t,'speed_factor',1.0) or 1.0)
        mem=getattr(t,'tick_memory',None)
        if mem is not None and tick and abs(f-1.0)<1e-6 and len(getattr(t,'_tick_samples',()))>=3:
            mem[(state.width,state.height)]=float(tick)

    # "Missed a movement frame" stops (runtime recovery, no keys ~0.45 s) on jumps the player CAN have
    # made while not visible: (a) through a wrap tunnel -- the tunnel mouth cells are drawn off the board, so a
    # pass shows as a 3-cell jump in one frame (live v16.4 065423 t=27.46 (1,6)->(20,7), t=77.31 (2,7)->(20,7):
    # 5 of 12 v16.4 stops, 32 in the v16.2 clean set); (b) after frames without a recognised player (under an
    # effect pill / score toast at the top or bottom centre: 80 3-4 cell jumps such as (9,1)->(13,1) in v16.2),
    # when the time since the player was last seen covers the extra cells at the measured cell time.
    # A jump is accepted only along an open path that avoids enemies/hazards, at most JUMP_MAX_CELLS cells.
    UNSEEN_JUMPS=True
    JUMP_MAX_CELLS=4
    JUMP_WRAP_EXTRA=2

    def _unseen_jump_ok(self,state,now):
        if not self.UNSEEN_JUMPS or not self.last_snake:
            return False
        old,new=self.last_snake[0],state.snake[0]
        dist=self._jump_distance(state,old,new,self.JUMP_MAX_CELLS)
        if dist is None:
            return False
        n,wrapped=dist
        extra=n-self.max_missed_steps
        if extra<=0:
            return True
        if wrapped and extra<=self.JUMP_WRAP_EXTRA:
            self.wrap_jumps=getattr(self,'wrap_jumps',0)+1
            return True
        t=self.timing
        tick=(getattr(t,'tick_ms',None) or 0.0)/1000.0 if t is not None else 0.0
        if tick<=0 and self.period:
            tick=self.period
        seen=getattr(self,'_player_seen_prev',None)
        # cells walkable while unseen: one per tick, plus up to 1.5 for the step phase at both ends
        if tick>0 and seen is not None and now-seen>=(n-1.5)*tick:
            self.unseen_jumps=getattr(self,'unseen_jumps',0)+1
            return True
        return False

    @staticmethod
    def _jump_distance(state,old,new,limit):
        """(cells, crosses a wrap edge) of the shortest open path old -> new avoiding enemies/hazards, or None."""
        from collections import deque
        if old==new:
            return (0,False)
        W,H=state.width,state.height
        seen={old:(0,False)}
        q=deque([old])
        while q:
            c=q.popleft()
            n,w=seen[c]
            if n>=limit:
                continue
            for d in Direction:
                pos=state.neighbor(c,d)
                if (pos is None or pos in seen or pos in state.walls or pos in state.enemies
                        or pos in getattr(state,'hazards',())):
                    continue
                crossed=w or abs(pos[0]-c[0])>1 or abs(pos[1]-c[1])>1
                seen[pos]=(n+1,crossed)
                if pos==new:
                    return seen[pos]
                q.append(pos)
        return None

    def _damp_mode_ok(self,plan):
        """the F4 food damper is for ordinary dot collection only. Its 'food' test looked at the END of
        the (truncated) plan path, so diamond / power-up / blue-flame / flee plans whose first 14 cells end on a
        dot were damped: 354 damp holds in the v16.2 clean set, 135 of them in planner modes power/hunt/survive
        (live 20261209T070126493Z t=54.15-55.35: 'left would reverse again ... nothing eaten' held the turn back
        to the expiring diamond 3 times)."""
        mode=getattr(self.maze_planner,'last_mode',None)
        if mode is not None and mode!='collect':
            return False
        reason=(getattr(plan,'reason','') or '').lower()
        if reason.startswith(self.FEAR_PREFIXES) or reason.startswith(('diamond','power','eat','hunt')):
            return False
        return True

    def _speed_sync(self,now):
        """speed hunt: follow the speed power-up. The belief (updated by this frame's sanitize) records the
        pickup and ends it after the measured duration; while it runs the player moves maze_belief.SPEED_FACTOR
        times faster. The tick window is rescaled at once (MazeInputTiming.set_speed_factor), so the landing
        forecast, horizon, pre-send lead and step-time prediction are in the NEW cell time from the next decision
        (the turn key goes out earlier in time, the same number of cells ahead), and the planner gets the factor
        (flames are relatively slower per player cell). Live before (rec 20261207T122700077Z): the tick needed
        1.1-1.6 s (13-19 cells) to adapt, keys were sent one cell before the turn and the player stalled at the
        wall 200-290 ms per turn: 12.5 wall stalls / 100 cells at speed vs 4.1 at normal speed."""
        pl=self.maze_planner
        belief=getattr(pl,'belief',None) if pl is not None else None
        factor=1.0
        if belief is not None:
            try:
                from .maze_belief import SPEED_EFFECT_S,SPEED_FACTOR
                for e in belief.active_effects(now):
                    if e.kind=='speed' and now-e.onset<SPEED_EFFECT_S:
                        factor=SPEED_FACTOR
            except Exception:
                factor=1.0
        self.speed_factor=factor
        t=self.timing
        fn=getattr(t,'set_speed_factor',None) if t is not None else None
        if fn is not None and fn(factor):
            self.speed_rescales=getattr(self,'speed_rescales',0)+1
        if pl is not None:
            try:
                pl.speed_factor=factor
            except Exception:
                pass

    def _planner_tick_sync(self):
        """speed hunt: WHILE the speed effect runs the planner converts seconds (edible windows, effects,
        flame lag) with the controller's rescaled tick: its own median of cell periods drops every period
        < 60 ms (one-frame cells at speed) and switched 1.6-3.5 s late live. Outside the effect the planner keeps
        its own tick (using the controller tick always changed fixture behaviour: test_maze_execution_v7
        test_one_flame_seeds_survive seed 2)."""
        pl=self.maze_planner
        t=self.timing
        if pl is None or t is None:
            return
        tick=getattr(t,'tick_ms',None)
        fast=float(getattr(self,'speed_factor',1.0) or 1.0)>1.0
        try:
            pl.ext_tick_s=(tick/1000.0) if (tick and fast) else None
        except Exception:
            pass
        self._planner_latency_sync(pl,t)

    # Host hints for the v14 planner (None = off), set from the profile (``maze_l45_safety`` / ``maze_direct_hunt``)
    # or the platform default (on for the Windows backend): L4/L5 safety before the key latency is measured, and
    # the direct hunt of blue flames.
    MAZE_L45_HINT=None
    MAZE_DIRECT_HUNT_HINT=None

    def _planner_latency_sync(self,pl,t):
        """Give the planner the MEASURED key latency (``delay_hint_ms``, None until a clean acknowledgement), the
        L4/L5 fallback (``l45_hint``) and the direct hunt switch (``direct_hunt_hint``), like the HUD's lives_hint:
        the v14 L4/L5 safety levers apply only at high latency (Windows ~0.4 s), they cost score at the ~0.29 s
        measured on macOS."""
        if not hasattr(pl,'delay_hint_ms'):
            return
        measured=None
        try:
            if getattr(t,'delay_samples',None):
                measured=float(t.delay_ms)
        except Exception:
            measured=None
        try:
            pl.delay_hint_ms=measured
            pl.l45_hint=self.MAZE_L45_HINT
            pl.direct_hunt_hint=self.MAZE_DIRECT_HUNT_HINT
        except Exception:
            pass

    def _choose_maze(self,state):
        if self.maze_planner is None:
            self._ensure_maze_planner()
        return self.maze_planner.choose(state)

    # ------------------------------------------------------------------ process

    def process(self, frame, now=None):
        now = time.monotonic() if now is None else now
        observation = self.tracker.observe(frame, timestamp=now)
        return self._process_observation(observation,now,frame=frame)

    def replan_current(self,now=None):
        """Plan from the current recognized frame without observing it twice.

        Temporal sprite confirmation must see each captured timestamp once.
        """
        from .vision import Observation
        now=time.monotonic() if now is None else now
        self.last_snake=None
        self.last_change=None
        return self._process_observation(Observation(self.state,'confirmed frame'),now)

    def _process_observation(self,observation,now,frame=None):
        self._now=now
        if self.kind=='flow':
            self._flow_frame=frame
        self._bend_plan=None        # bracket info is valid only for this frame's decision
        self._presend_plan=None
        self._chain_plan=None
        self._presend_repeat=False
        self._decision_snap=None
        state = observation.state
        self.state = state
        if state is None:
            if self.kind=='flow' and self.FLOW_BLIND and self._flow_v2():
                blind=self._flow_blind(observation,now)
                if blind is not None:
                    return blind
            transient=observation.reason.startswith(('orphan_body_ring','snake_snap','length_drop','temporal_jump','player not found','ambiguous player'))
            if self.transient_grace and self.last_snake and transient:
                if self.uncertain_since is None:
                    self.uncertain_since=now
                if now-self.uncertain_since<=self.transient_grace:
                    return Decision(None,'Waiting for sprite transition; no input sent')
            return Decision(None,observation.reason,stop=True)
        self.uncertain_since=None
        if self.kind=='flow' and self.FLOW_INTRO_GUARD and self._flow_intro(state,now):
            self.flow_intro_frames=getattr(self,'flow_intro_frames',0)+1
            return Decision(None,'Intro animation (no game HUD); no input sent')
        maze=self.kind=='maze'
        if maze:
            grid=self._geometry_key(state)
            walls=state.walls
            changed_grid=self.last_grid is not None and grid!=self.last_grid
            changed_map=self.last_maze_walls is not None and len(walls ^ self.last_maze_walls)>5
            if changed_grid or changed_map:
                if frame is None:
                    return Decision(None,'New Maze layout needs a captured frame',stop=True)
                # Discard the prior level's occluded pellets, walls and motion.
                self.tracker.reset()
                fresh=self.tracker.observe(frame,timestamp=now)
                if fresh.state is None:
                    return Decision(None,'New Maze layout needs a clear frame: '+fresh.reason,stop=True)
                state=fresh.state
                self.state=state
                self.last_snake=None
                self.last_change=None
                self.period=None
                self._reset_recovery()
                if self.maze_planner is not None:
                    self.maze_planner.reset()
                if self.timing is not None:
                    # v8: keep the measured input latency (pipeline, not board);
                    # drop pending keys, pose and the stage's tick estimate.
                    reset_geometry=getattr(self.timing,'reset_geometry',None)
                    (reset_geometry or self.timing.reset)()
                self.geometry_resets=getattr(self,'geometry_resets',0)+1
                grid=self._geometry_key(state);walls=state.walls
            self.last_grid,self.last_maze_walls=grid,walls
        if state.confidence < 0.8:
            return Decision(None,"Recognition confidence below 80%",stop=True)
        if maze:
            state=self._icon_blink_restore(state,now)
            self.state=state
            self._seed_tick(state)
        if maze:
            # Positively identified edible (blue) flames are targets, never
            # contact/threat for any execution check (forecast, commitment,
            # hold, parked reach, missed-frame proof). ``edible_enemies`` is
            # kept for the planner. Re-read every frame: no duration assumed.
            # v11: the planner's belief (once per observed frame) first turns edible fires that cannot be
            # reached inside their flicker-derived lower bound into lethal enemies -> every execution check
            # (forecast, hold, commitment) sees them as threats too.
            sanitize=getattr(self._ensure_maze_planner(),'sanitize',None)
            if sanitize is not None:
                try:
                    state=sanitize(state,now)
                except Exception:
                    pass
            from .maze_motion import without_edible
            state=without_edible(state)
            self.state=state
            prev_obs=getattr(self,'_last_obs',None)
            self._last_obs=(state.player,now)
            self._player_seen_prev=getattr(self,'_player_seen_at',None)
            self._player_seen_at=now
            self._plan_landing=None
        if maze:
            self._speed_sync(now)
        flow_v2=self._flow_v2()
        if flow_v2:
            self.timing.set_board(state.width,state.height,self._flow_level())
            self.timing.observe(state,now,progress=self._flow_progress())
        elif self.timing is not None:
            self.timing.observe(state,now)
        if maze:
            self._learn_tick(state)
            self._planner_tick_sync()
            self._presend_resolve(state)
        changed = state.snake != self.last_snake
        if maze:
            key=(state.player,state.enemies)
            if key!=self.alive_key:
                self.alive_key,self.alive_time=key,now
            self._snap_decision()
            recovery=self._maze_timeout(state,now,changed)
            if recovery is not None:
                return recovery
        elif flow_v2 and self.timing.timed_out(now):
            # The snake keeps moving: stopping input here is what drove it into walls in v1.
            self.timing.note_lost()
            self.flow_lost_turns=getattr(self,'flow_lost_turns',0)+1
        elif self.timing is not None and self.timing.timed_out(now):
            return Decision(None,"Turn was not acknowledged; input stopped",stop=True)
        if flow_v2:
            return self._flow_v2_decide(state,now,changed)
        if not changed:
            if maze:
                return self._maze_parked(state,now)
            if self.last_change is not None and now-self.last_change > self.stale_timeout:
                return Decision(None,"Board stopped moving; input stopped",stop=True)
            return Decision(None,"Waiting for observed movement")
        if self.last_change is not None:
            elapsed = now-self.last_change
            self.period = elapsed if self.period is None else self.period*.75+elapsed*.25
            # A skipped cell invalidates the plan: do not guess the intervening turns.
            if self.last_snake and state.snake[0] != self.last_snake[0]:
                possible = {state.neighbor(self.last_snake[0],d) for d in Direction}
                if state.snake[0] not in possible:
                    # A tweened corner may temporarily hide a segment. Accept a
                    # short gap only when the new observed body proves the path.
                    proven=self.last_snake[0] in state.snake[1:self.max_missed_steps+1]
                    if self.kind=='maze' and self.max_missed_steps>1 and not proven:
                        proven=self._unseen_jump_ok(state,now)
                    if self.kind=='maze' and self.max_missed_steps>1 and not proven:
                        # any open path of <= max_missed_steps cells proves the jump, not only a straight
                        # one. Live: 8/26 stops were DIAGONAL 2-cell corner jumps
                        # (mostly one 50 ms frame: corner tween) -> runtime recovery, no keys >= 0.75 s and a fresh
                        # controller (g2 L2 t=250.83 -> death 251.9). Teleports (>4 cells, 3 cells in ~50 ms) stay
                        # stops.
                        old=self.last_snake[0];new=state.snake[0]
                        frontier={old};seen={old}
                        for _ in range(self.max_missed_steps):
                            nxt=set()
                            for c in frontier:
                                for direction in Direction:
                                    pos=state.neighbor(c,direction)
                                    if (pos is None or pos in seen or pos in state.walls or pos in state.enemies
                                            or pos in state.hazards):
                                        continue
                                    seen.add(pos);nxt.add(pos)
                            if new in nxt:
                                proven=True
                                break
                            frontier=nxt
                    if not proven:
                        return Decision(None,"Missed a movement frame; recalibrate speed",stop=True)
        self.last_snake, self.last_change = state.snake, now
        if maze:
            self._player_moved(state,now)
            self._snap_decision()   # after the move resets: a deferral must not restore the old cell's issued_here
        note=''
        if self.timing is not None:
            if self.timing.pending and maze:
                missed=self._missed_turn(state,prev_obs,now)
                if missed is not None:
                    return missed
            if self.timing.pending and maze and self._presend is not None:
                review=self._presend_review(state,now)
                if review is not None:
                    return review
            if self.timing.pending:
                waiting=None
                if maze:
                    chain=self._bend_chain(state,now)
                    if chain is not None:
                        return chain
                if maze and getattr(self.timing,'can_pipeline',None) and self.timing.can_pipeline(now):
                    waiting=self._pipelined(state)
                    if waiting.plan is not None:
                        return waiting      # a follow-up key beats a bend repeat
                if maze:
                    dup=self._bend_repeat(state,now)
                    if dup is not None:
                        return dup
                    if waiting is None:
                        self._maze_idle_think()
                return waiting or Decision(None,"Waiting for visual turn acknowledgement",True)
            if maze:
                plan,note,target=self._timed_maze_plan(state)
                if plan is None:
                    if self.LAST_DITCH:
                        return self._last_ditch(state,"No safe position inside estimated input-delay horizon")
                    return Decision(None,"No safe position inside estimated input-delay horizon",True,True)
                if plan.direction is None and self.LAST_DITCH:
                    return self._last_ditch(state,plan.reason or 'planner stopped')
                hold=(self._hold_reason(target,plan) or self._damp_reversal(target,plan,note)
                      or self._flee_flipflop(plan,note))
                if hold:
                    self.holds+=1
                    return Decision(None,f"Holding heading; no input sent: {hold}",True)
                plan,bend_note=self._bend_mark(state,target,plan)
                note=bend_note+note
                if self._bend_plan is None:
                    plan,ps_note=self._presend_mark(state,target,plan)
                    note=ps_note+note
                self._note_reversal(plan,now,state)
            else:
                forecast=self.timing.forecast(state)
                if forecast is None:
                    return Decision(None,"No safe position inside estimated input-delay horizon",True,True)
                self.flow_forecast=forecast
                plan=self._choose_flow(forecast)
        elif self.kind == "maze":
            plan = self._choose_maze(state)
        else:
            self.flow_forecast=state
            plan = self._choose_flow(state)
        if plan.direction is None:
            return Decision(plan,plan.reason,True,True)
        return self._issue(plan,note+plan.reason,True)

    FLOW_PLANNER='v1'
    # Snake timing: 'v2' = arena_bot.flow_timing.FlowTiming (learned tick/latency, phase-based lead,
    # turn chaining, no input stop on a lost turn); 'v1' = timing.InputTiming as in Snake v1.
    FLOW_TIMING='v2'
    FLOW_CHAIN=True

    FLOW_ITEMS=True          # v3: item recognition feeds the planner (targets, wrap, speed/freeze timing)
    FLOW_WALL_MARGIN=True    # v3: send turns earlier when going straight past the turn cell is fatal

    def _flow_items_update(self,state,now):
        """Items seen this frame (cell -> kind); pickups feed the timing model. {} when disabled."""
        if not self.FLOW_ITEMS:
            return {}
        det=getattr(self.tracker,'last_detection',None)
        items={tuple(c):k for c,k in (getattr(det,'items',()) or ())}
        from .flow_items import ItemTracker,EFFECT_S,SPEED_FACTOR
        it=getattr(self,'flow_item_tracker',None)
        if it is None:
            it=self.flow_item_tracker=ItemTracker()
        frame=getattr(self,'_flow_frame',None)
        if frame is not None:
            from .flow_items import ShieldBorder
            if it.border is None:
                it.border=ShieldBorder()
            it.border.update(frame,now)
        picked=it.update(state,items,now)
        self._flow_picked=tuple(picked)
        self._flow_len_picked=tuple(picked)     # the score update consumes _flow_picked; the length estimate reads this
        for kind in picked:
            if kind=='speed':
                self.timing.expect_speed(SPEED_FACTOR,now,EFFECT_S['speed'])
            elif kind=='freeze':
                self.timing.expect_freeze(now,EFFECT_S['freeze'])
        from .flow_items import planning_items
        items=planning_items(state,items,it,now)
        self.flow_items_seen=items
        return items

    def _flow_plan_state(self,state,items,now):
        if not self.FLOW_ITEMS:
            return state
        from .flow_items import planning_state
        return planning_state(state,items,getattr(self,'flow_item_tracker',None),now,wrap_ok=self.FLOW_HELMET_WRAP)

    FLOW_HELMET_WRAP=True

    def _flow_v2(self):
        return self.kind=='flow' and self.timing is not None and hasattr(self.timing,'prepare')

    def _flow_progress(self):
        det=getattr(self.tracker,'last_detection',None)
        try:
            return float(det.progress) if det is not None else None
        except Exception:
            return None

    def _flow_level(self):
        hint=getattr(self,'flow_hud_hint',None) or {}
        lv=hint.get('level') if isinstance(hint,dict) else None
        return lv if isinstance(lv,int) and 0<lv<100 else None

    # v4: dead reckoning while the board is briefly not recognised (item spawn after a meal, broken body
    # chain). Live v3 lost the board 23 % of the time and 23 of 58 deaths had a blind last second; v3 sent
    # nothing then (a 90 ms grace, then a stop and a fresh controller with an unknown tick phase).
    FLOW_BLIND=True
    FLOW_BLIND_MAX_S=1.0
    FLOW_BLIND_REASONS=('length_drop','unexplained_sprite','snake_ambiguous','snake_snap','orphan_body_ring',
                        'temporal_jump','unknown_cyan_blob','food_conflict','food_off_grid','too_many_food')

    def _flow_blind(self,observation,now):
        """Decision from the last recognised state and the learned tick phase, or None (old behaviour).

        The timing model counts the cells a key sent now still needs from the last seen head, so the
        normal plan works from the last state. A turn still pending whose landing tick is over is taken
        as landed at its planned cell."""
        last=getattr(self,'_flow_last_good',None)
        reason=(getattr(observation,'reason','') or '')
        if last is None or not reason.startswith(self.FLOW_BLIND_REASONS):
            return None
        st,seen=last
        t=self.timing
        if now-seen>self.FLOW_BLIND_MAX_S or not getattr(t,'phase_known',False) or t.frozen(now):
            return None
        if t.pending:
            st0=st
            st=self._flow_assume_landed(st,now)
            if st is None:
                self.state=last[0]
                return Decision(None,'Blind; waiting for the pending turn',False)
            if self.FLOW_BLIND_UNION:
                st=self._flow_conservative(st0,st)
        self.state=st
        self.flow_blind_frames=getattr(self,'flow_blind_frames',0)+1
        dec=self._flow_v2_decide(st,now,False,blind=True)
        if dec.stop:
            return Decision(None,'Blind · '+dec.reason,False)
        return replace(dec,reason='Blind · '+dec.reason)

    # v6: blind plans keep every cell of the last seen body occupied (a meal during the gap grows the snake,
    # so the tail cells the forecast drops may still be body).
    FLOW_BLIND_UNION=True

    def _flow_conservative(self,state,forecast):
        from dataclasses import replace as _replace
        extra=set(state.snake)-set(forecast.snake)
        if not extra:
            return forecast
        return _replace(forecast,obstacles=frozenset(forecast.obstacles)|extra,
                        food=frozenset(forecast.food)-extra)

    # v7: an item the forecast head passes over grows the snake like food (all but scissors), so the tail
    # stays where it is (live v5 202835: the plan counted on the tail cell the +10 kept occupied).
    FLOW_ITEM_GROWTH=True

    def _flow_forecast(self,fn,state,items):
        from dataclasses import replace as _replace
        grow=frozenset(c for c,k in (items or {}).items() if k!='shrink' and c not in state.snake) \
            if self.FLOW_ITEM_GROWTH and self.FLOW_ITEMS else frozenset()
        if not grow:
            return fn(state)
        fc=fn(_replace(state,food=frozenset(state.food)|grow))
        if fc is None:
            return None
        return _replace(fc,food=frozenset(c for c in fc.food if c in state.food))

    def _flow_assume_landed(self,st,now):
        """State after the pending turn, assumed landed at its planned cell, once its landing tick is over."""
        t=self.timing
        planned=getattr(t,'_planned',None);d=t.pending_direction;a0=getattr(t,'_arrival',None)
        if planned is None or d is None or a0 is None or getattr(t,'_chain',None) is not None:
            return None
        T=(t.tick_ms or 190.0)/1000.0
        head=st.snake[0];heading=st.direction
        k=None;c=head
        for i in range(0,12):
            if c==planned:
                k=i;break
            c=st.neighbor(c,heading)
            if c is None:
                break
        if k is None:
            return None
        # the snapshot after the turn cell arrives at a0+(k+1)T; wait one more tick for a late landing
        if now<a0+(k+2)*T:
            return None
        from .planner import advance as _adv
        cur=st;pending=0
        for _ in range(k):
            res=_adv(cur,heading,growth=1,pending=pending)
            if res is None:
                return None
            body,pending,ate=res
            cur=replace(cur,snake=body,food=cur.food-{body[0]} if ate else cur.food)
        t.clear_pending()
        t._planned=t._planned_k=None
        t._arrival=a0+k*T          # the visible head is now the turn cell
        cur=replace(cur,direction=d)
        self._flow_last_good=(cur,now)
        self.flow_blind_assumed=getattr(self,'flow_blind_assumed',0)+1
        return cur

    def _flow_v2_decide(self,state,now,changed,blind=False):
        """Snake v2: plan on every frame from the cell where a key sent now lands, time the send."""
        if not changed and self.last_change is not None and now-self.last_change>self.stale_timeout:
            return Decision(None,"Board stopped moving; input stopped",stop=True)
        if changed:
            if self.last_change is not None:
                elapsed=now-self.last_change
                self.period=elapsed if self.period is None else self.period*.75+elapsed*.25
            self.last_snake,self.last_change=state.snake,now
        t=self.timing
        if blind:
            items=getattr(self,'flow_items_seen',None) or {}
        else:
            self._flow_last_good=(state,now)
            items=self._flow_items_update(state,now)
            self._flow_score_update(state)
            if self.FLOW_LENGTH_EST:
                self.flow_length_gap=self._flow_length_update(state,now)
        if t.frozen(now):
            fh=getattr(self,'_flow_freeze_head',None)
            if fh is None:
                self._flow_freeze_head=fh=state.snake[0]
            if self.FLOW_FREEZE_MOVE and state.snake[0]!=fh:
                # v11: the snake moves again before the assumed 5 s: the freeze is over; plan again at once
                t.end_freeze(now)
                self.flow_freeze_early_end=getattr(self,'flow_freeze_early_end',0)+1
            else:
                self.last_change=now       # a frozen snake is not a stopped board
                return Decision(None,'Frozen (snowflake); waiting',changed)
        self._flow_freeze_head=None
        state=self._flow_plan_state(state,items,now)
        if t.pending:
            if self.FLOW_CHAIN and t.chain_ready(now):
                fc=self._flow_forecast(t.chain_forecast,state,items)
                if fc is not None and blind and self.FLOW_BLIND_UNION:
                    fc=self._flow_conservative(state,fc)
                if fc is not None:
                    plan=self._choose_flow(fc)
                    d1=t.pending_direction
                    # A chained key equal to the heading still drawn on screen (an S) is sent only with FLOW_CHAIN_S
                    # (as a retry key: the dispatch rule drops a key equal to the drawn heading); otherwise the turn
                    # is planned again after the first one is acknowledged.
                    ok,s_turn=self._flow_chain_key(plan.direction,d1,state.direction)
                    if ok and s_turn and not self._flow_chain_late_ok(fc,d1):
                        ok=False
                        self.flow_chain_s_vetoes=getattr(self,'flow_chain_s_vetoes',0)+1
                    if ok:
                        self.flow_forecast=fc
                        self._flow_chain=(plan.direction,fc.snake[0])
                        if s_turn:
                            self.flow_chain_s=getattr(self,'flow_chain_s',0)+1
                        return self._issue(plan,'Chained turn (queued by the game after the first) · '+plan.reason,
                                           changed,retry=s_turn)
            return Decision(None,"Waiting for visual turn acknowledgement",changed)
        h=t.prepare(now)
        forecast=self._flow_forecast(t.forecast,state,items)
        if forecast is None and h>0 and self.FLOW_WALL_MARGIN:
            # The next cell is fatal straight ahead: a late key is still the only chance; plan the turn
            # where a key sent now most likely lands rather than sending nothing.
            t.last_horizon=h-1
            forecast=self._flow_forecast(t.forecast,state,items)
        if forecast is None:
            return Decision(None,"No safe position inside estimated input-delay horizon",changed,True)
        if blind and self.FLOW_BLIND_UNION:
            forecast=self._flow_conservative(state,forecast)
        self.flow_forecast=forecast
        plan=self._choose_flow(forecast)
        if plan.direction is None:
            return Decision(plan,plan.reason,changed,True)
        heading=forecast.direction
        if plan.direction==heading or plan.direction==state.direction:
            return Decision(None,'Straight · '+plan.reason,changed)
        wall=False
        if self.FLOW_WALL_MARGIN:
            ahead=forecast.neighbor(forecast.snake[0],heading)
            wall=ahead is None or ahead in forecast.obstacles or ahead in forecast.snake[:-1]
        early=self.FLOW_EARLY_MARGIN and self._flow_early_fatal(forecast,heading,plan.direction)
        if early:
            self.flow_early_margin=getattr(self,'flow_early_margin',0)+1
        if t.should_wait(now,wall_ahead=wall,early_fatal=early) if early else t.should_wait(now,wall_ahead=wall):
            self.flow_timed_waits=getattr(self,'flow_timed_waits',0)+1
            sl=t.last_slack_ms
            return Decision(None,f'Turn timed for {forecast.snake[0]} '+(f'(slack {sl:.0f} ms)' if sl is not None
                                                                         else '(waiting for the tick phase)'),changed)
        self._flow_planned=forecast.snake[0]
        return self._issue(plan,plan.reason,changed)
    # v9: a turn that lands one cell early (the cell before the planned one) into a barrier, wall or the body
    # kills; aim the key later then. Sim, level 2: all traced barrier deaths were turns landing one cell early.
    # Off by default: the live v8 rounds had no barrier death and early landings are ~1 % of turns (late ones
    # ~7-13 %), so the evidence is the simulator's only.
    FLOW_EARLY_MARGIN=False

    @staticmethod
    def _flow_early_fatal(forecast,heading,turn):
        if turn is None or not forecast.snake:
            return False
        head=forecast.snake[0]
        prev=forecast.snake[1] if len(forecast.snake)>1 else None
        if prev is None or forecast.neighbor(prev,heading)!=head:
            return False
        bad=set(forecast.obstacles)|set(forecast.snake[2:-1])
        cell=forecast.neighbor(prev,turn)
        if cell is None or cell in bad:
            return True
        # one more cell: the correcting turn after an early landing cannot land before it
        nxt=forecast.neighbor(cell,turn)
        return nxt is None or nxt in bad
    flow_forecast=None          # the (forecast) state the last Flow plan was made from (recorder)
    flow_planner_errors=0

    def _choose_flow(self,state):
        """Snake move: the v1 planner when available, the legacy planner as a fallback.

        A planner exception never stops the bot: the legacy planner decides that tick instead."""
        fp=self.flow_planner
        if fp is not None:
            try:
                fp.hidden_tail=self._flow_hidden() if self.FLOW_HIDDEN else 0
                if self.FLOW_LENGTH_EST:
                    fp.hidden_tail=max(fp.hidden_tail,getattr(self,'flow_length_gap',0))
                self.flow_hidden_tail=fp.hidden_tail
                fp.safety=bool(self.FLOW_SAFETY and self._flow_safety(state))
                items=getattr(self,'flow_items_seen',None) if self.FLOW_ITEMS else None
                if items:
                    plan=self._choose_flow_item(fp,state,items)
                    if plan is not None:
                        return plan
                return fp.choose(state)
            except Exception:
                self.flow_planner_errors+=1
            finally:
                fp.hidden_tail=0
                fp.safety=False
        return choose_move(state)

    # v10: the Snake page's intro animation is a recognisable board (a 9-long snake ending at (13,5)); v8/v9 played
    # it and logged fake rounds. A long snake while the working HUD reader shows no score, timer or level (and
    # showed none in the last FLOW_INTRO_HUD_S) is the animation: send nothing. A real round starts at length 1.
    FLOW_INTRO_GUARD=True
    FLOW_INTRO_LEN=6
    FLOW_INTRO_HUD_S=10.0

    def _flow_intro(self,state,now):
        hint=getattr(self,'flow_hud_hint',None) or {}
        if not isinstance(hint,dict):
            return False
        if any(hint.get(k) is not None for k in ('score','time_left','level')):
            self._flow_hud_t=now
            return False
        if not hint.get('hud_live'):
            return False            # no working HUD reader: never block on its silence
        if now-getattr(self,'_flow_hud_t',-1e9)<=self.FLOW_INTRO_HUD_S:
            return False
        return len(state.snake)>=self.FLOW_INTRO_LEN

    # v12: a chained second key equal to the heading still drawn (an S: left, down, left - entering an edge row, or
    # leaving a pocket beside the body) was never queued; it waited for the first turn to show, one tick too late at
    # 160-180 ms. The game client queues it against the turn in flight (it drops only a key equal to or opposite the
    # last queued direction), so it is sent as a chained key now. Live: 064043 (131k) died needing exactly this key.
    # Off by default: in the simulator it costs survival (L1 32.6 -> 28.3 s, long-snake L2 24.3 -> 17.3 s, more wall
    # deaths), even with the late-landing check below and the S-aware acknowledgement in FlowTiming. A queued key
    # fires on the game's confirmation of the first turn; when that round trip exceeds a tick it lands a cell late,
    # and the bot, waiting for the acknowledgement, cannot correct it. The unchained key is timed on the landing seen.
    FLOW_CHAIN_S=False

    def _flow_chain_key(self,d,d1,drawn):
        """(send it, it is an S key) for a chained key ``d`` after the pending turn ``d1``, heading ``drawn`` on screen."""
        if d is None or d in (d1,d1.opposite):
            return False,False
        if d!=drawn:
            return True,False
        return (True,True) if self.FLOW_CHAIN_S else (False,False)

    @staticmethod
    def _flow_chain_late_ok(fc,d1):
        """A chained key that lands one tick late leaves the head one more cell along ``d1``: that cell must be free."""
        ahead=fc.neighbor(fc.snake[0],d1)
        return ahead is not None and ahead not in fc.obstacles and ahead not in fc.snake[:-1]

    # v12: tracked length lags the real one (a false shrink, then +5/+6 in one frame when the body is found again: 68
    # jumps of 3+ in 36 v8-v11 rounds, 3 of 7 trapped deaths). Keep a length estimate (+1 per food reached, halved by
    # the shrink item, raised to any longer body seen) and plan with the missing segments as hidden tail.
    FLOW_LENGTH_EST=True
    FLOW_LENGTH_DECAY_S=3.0     # a deficit that lasts this long is believed (the estimate drops to what is seen)

    def _flow_length_update(self,state,now):
        if not self.FLOW_LENGTH_EST:
            self._flow_len_est=None
            return 0
        snake=state.snake
        n=len(snake)
        head=snake[0] if snake else None
        est=getattr(self,'_flow_len_est',None)
        picked,self._flow_len_picked=getattr(self,'_flow_len_picked',()) or (),()
        level=self._flow_level()
        last_t=getattr(self,'_flow_len_t',None)
        self._flow_len_t=now
        prev_level=getattr(self,'_flow_len_level',None)
        if (est is None or n<=1 or (level is not None and prev_level is not None and level!=prev_level)
                or (last_t is not None and now-last_t>self.FLOW_LENGTH_DECAY_S)):
            # first frame, a fresh snake (a round or level starts at length 1), a new level, or a long gap: start over
            est=n
            self._flow_len_short_since=None
            self._flow_len_head=None
            self._flow_len_food=frozenset()
        if level is not None:
            self._flow_len_level=level
        ate=(head is not None and head!=getattr(self,'_flow_len_head',None)
             and head in getattr(self,'_flow_len_food',frozenset()))
        est+=1 if ate else 0
        if 'shrink' in picked:
            est=max(1,est//2)
        if n>=est:
            est=n
            self._flow_len_short_since=None
        else:
            since=getattr(self,'_flow_len_short_since',None)
            if since is None:
                self._flow_len_short_since=since=now
            if now-since>self.FLOW_LENGTH_DECAY_S:
                est=n
                self._flow_len_short_since=None
        self._flow_len_est=est
        self._flow_len_head=head
        self._flow_len_food=frozenset(state.food)
        return est-n

    # v11: the freeze window is a fixed 5 s guess. Live v9 071927: the snake moved again while the bot still waited
    # ("Frozen (snowflake); waiting") and ran into the wall at length 21 in L2. End the freeze when the head moves.
    FLOW_FREEZE_MOVE=True

    # v11: an item detour is planned with the item as the only food, so the virtual snake did not grow when the path
    # crossed the real food: one cell too short. Live v8 061855 (L2, length 17): the shield detour ate the food on the
    # way, then turned into a pocket that the one-shorter body could have left. Replay the path with the real food.
    FLOW_ITEM_GROWTH=True

    def _flow_item_path_safe(self,fp,state,cell,plan):
        from .planner import _grid_of,_replay,_is_safe
        path=tuple(plan.path or ())
        if not path:
            return True
        grid=_grid_of(state)
        food=frozenset(state.food)|{cell}
        sim=_replay(grid,tuple(state.snake),getattr(fp,'_p0',0),food,path,getattr(fp,'growth',1))
        return sim is not None and _is_safe(grid,*sim,getattr(fp,'growth',1))

    # v10 safety mode: from level SAFETY_LEVEL on, or with a body of SAFETY_LEN or more, a meal must leave room
    # (FlowPlanner.SAFE_AREA_K x length reachable after it); otherwise follow the tail. Live v8: 4 of 17 deaths
    # were "no legal moves" at length 17-22 in L2-L4, including the 131k round; L3/L4 is where triples compound.
    # Off by default: in the simulator it never changed a decision (L1 and L3, 100 seeds each), so nothing backs it.
    FLOW_SAFETY=False
    FLOW_SAFETY_LEVEL=3
    FLOW_SAFETY_LEN=16

    def _flow_safety(self,state):
        lv=self._flow_level() or 1
        return lv>=self.FLOW_SAFETY_LEVEL or len(state.snake)>=self.FLOW_SAFETY_LEN

    # v9: rings next to the tracked body that are not part of it are segments of a longer body (a coil the
    # tracker could not order). Count them; the planner keeps the tracked tail occupied that many ticks longer.
    FLOW_HIDDEN=True

    def _flow_hidden(self):
        det=getattr(self.tracker,'last_detection',None)
        st=self.state
        rings=getattr(det,'rings',None) if det is not None else None
        if not rings or st is None or not st.snake:
            return 0
        body=set(st.snake)
        food=set(st.food)
        cells=set()
        for rg in rings:
            try:
                c=(int(round(rg.u)),int(round(rg.v)))
            except Exception:
                continue
            if c not in body and c not in food and 0<=c[0]<st.width and 0<=c[1]<st.height:
                cells.add(c)
        # rings connected to the body through other rings (4-neighbourhood)
        near=set();frontier=list(body)
        while frontier:
            x,y=frontier.pop()
            for c in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                if c in cells and c not in near:
                    near.add(c);frontier.append(c)
        return len(near)

    def _choose_flow_item(self,fp,state,items):
        """Detour to a bonus item when its points per move beat the food and the path is tail-safe."""
        from dataclasses import replace as _replace
        from .flow_items import choose_target
        dist=_bfs_dist(state)
        tick=(self.timing.tick_ms or 190.0)/1000.0 if self.timing is not None else 0.19
        tgt=choose_target(state,items,getattr(self,'flow_item_tracker',None),self._now or 0.0,tick,dist.get,
                          score=self._flow_score())
        if tgt is None:
            return None
        cell,kind,value,moves=tgt
        item_plan=getattr(fp,'choose_item',None)
        if item_plan is not None:
            plan=item_plan(state,cell)
        else:
            plan=fp.choose(_replace(state,food=frozenset([cell]),obstacles=frozenset(state.obstacles)-{cell}))
        if plan.direction is None or getattr(fp,'last_mode',None) not in ('food','ham','ham_shortcut'):
            return None
        if self.FLOW_ITEM_GROWTH and not self._flow_item_path_safe(fp,state,cell,plan):
            self.flow_item_unsafe=getattr(self,'flow_item_unsafe',0)+1
            return None
        from . import flow_items as _fi
        must=kind=='triple' and _fi.TRIPLE_MUST_TAKE
        if self.FLOW_ITEM_ROUTE_BACK and not must and not self._flow_route_back(fp,state,cell,plan):
            return None
        self.flow_item_target=(cell,kind)
        return _replace(plan,reason=f'item {kind} at {cell} ({moves} moves, value {value:g}) · '+plan.reason)

    def _flow_score_update(self,state):
        """Running score estimate (used when the HUD has no reading): +1 per food, item values, x3 triple."""
        prev=getattr(self,'_flow_prev_food',None)
        est=getattr(self,'flow_score_est',0) or 0
        if prev and state.snake and state.snake[0] in prev:
            est+=1
        for kind in getattr(self,'_flow_picked',()) or ():
            est=est*3 if kind=='triple' else est+{'extra10':10,'extra50':50}.get(kind,1)
        self._flow_picked=()
        self.flow_score_est=est
        self._flow_prev_food=frozenset(state.food)

    FLOW_ITEM_ROUTE_BACK=True   # v4: an item detour must leave a tail-safe path to the food after the item

    def _flow_score(self):
        """Current score: the HUD reading when there is one, else the running estimate."""
        hint=getattr(self,'flow_hud_hint',None) or {}
        sc=hint.get('score') if isinstance(hint,dict) else None
        if isinstance(sc,int) and sc>=0:
            return sc
        return getattr(self,'flow_score_est',None)

    def _flow_route_back(self,fp,state,cell,plan):
        """After walking the planned path to the item, a tail-safe plan to the real food must exist."""
        from dataclasses import replace as _replace
        from .planner import advance as _adv
        food=frozenset(state.food)
        if not food or not plan.path or plan.path[-1]!=cell:
            return True
        cur=state;pending=0
        for c in plan.path:
            d=None
            for dd in Direction:
                if cur.neighbor(cur.snake[0],dd)==c:
                    d=dd;break
            if d is None:
                return True             # wrap or an odd path: keep the v3 check only
            res=_adv(_replace(cur,food=frozenset([cell])),d,growth=1,pending=pending)
            if res is None:
                return False
            body,pending,ate=res
            cur=_replace(cur,snake=body,direction=d)
        after=_replace(cur,food=food-set(cur.snake),obstacles=frozenset(state.obstacles)-{cell})
        if not after.food:
            return True
        mode0=getattr(fp,'last_mode',None);detail0=getattr(fp,'last_detail','');cands0=list(getattr(fp,'last_candidates',[]) or [])
        try:
            back=fp.choose(after)
            ok=back.direction is not None and getattr(fp,'last_mode',None) in ('food','ham','ham_shortcut')
        finally:
            fp.last_mode,fp.last_detail,fp.last_candidates=mode0,detail0,cands0
        return ok

    def _missed_turn(self,state,prev_obs,now):
        """Decision after the pending key provably missed its planned turn, else None.

        v7 QA F2. The key was planned to act at the landing cell ``I``. If the
        player was observed at ``I`` after the send and then stepped on along
        its heading although the turn was legal at ``I``, the key had not
        arrived (latency underestimated, e.g. 330 ms vs the 230 ms prior). In a
        game that buffers the last key it would otherwise act at the NEXT cell
        where it is legal -- an unplanned turn (reproduced: detour_d1 at 330 ms,
        DOWN meant for (6,1) fired at (11,1)); in an unbuffered game it is
        simply lost. Either way waiting for its acknowledgement until the
        timeout (then stop/recover) is wrong. Timing records the proven latency
        floor. If the stale key could still act before a key sent now arrives,
        it is re-adopted as the pending turn (fighting it risks a double turn).
        Otherwise the planner is asked again from the forecast: a new turn key
        overrides the stale one; if the plan is to keep the heading (or a held
        turn), the current heading is sent as an explicit cancel key (``retry``
        so dispatch does not drop it as a no-op); with no safe replan the
        stale key is kept."""
        t=self.timing
        if getattr(t,'note_missed_turn',None) is None:
            return None
        watch=getattr(self,'_stale_watch',None)
        if watch is not None:
            # A re-adopted stale key: override it as soon as timing can show a
            # key sent now arrives before the stale one could act.
            d=watch[0]
            if t.pending_direction is not d:
                self._stale_watch=None
            elif not t.stale_key_may_act(state,d,now):
                t.clear_pending()
                self._stale_watch=None
                return self._override_stale(state,d,f"Stale {d.value} key still pending",watch)
            return None
        intent=getattr(self,'_intent',None)
        if intent is None or prev_obs is None:
            return None
        d,cell=intent
        if t.pending_direction is not d or t.pending_pipelined:
            return None
        prev_cell,prev_time=prev_obs
        sent=t.pending_since
        if prev_cell!=cell or state.player==cell or sent is None or prev_time<=sent:
            return None
        if state.neighbor(cell,d)==state.player or not state.passable(state.neighbor(cell,d)):
            return None
        heading=t.heading
        if heading is None or state.neighbor(cell,heading)!=state.player:
            return None
        ps=self._presend
        pre=ps is not None and ps['dir'] is d and ps['turn']==cell
        # a pre-sent key was sent cells before its turn, so (step time - send) is no latency
        # floor (it would inflate every later forecast); the miss itself is still counted.
        stale=t.note_missed_turn(None if pre else prev_time)
        self._intent=None
        if pre:
            self._presend=None
            self.presend_missed=getattr(self,'presend_missed',0)+1
        if stale is None:
            return None
        self.missed_turns=getattr(self,'missed_turns',0)+1
        floor=t.latency_floor_ms or 0.0
        why=f"Missed {d.value} turn at {cell} (latency > {floor:.0f} ms)"
        if t.stale_key_may_act(state,d,now):
            t.restore_pending(stale)
            self._stale_watch=stale
            return Decision(None,f"{why}; stale key may still act first, waiting",True)
        return self._override_stale(state,d,why,stale)

    def _override_stale(self,state,d,why,stale):
        """Plan from the forecast with the stale key dropped; send the new turn
        (overrides a buffered stale key) or the current heading as a cancel.

        A cancel is sent only when the replan endorses the heading (planner
        keeps it, or a held turn whose straight run passed ``_straight_safe``).
        With no safe replan the stale key is re-adopted untouched (pre-fix
        behaviour): forcing straight there removed the only turn left
        (reproduced: random_f3_s2 @330 ms, cancel at (8,1) then caught)."""
        t=self.timing
        heading=t.heading
        plan,note,target=self._timed_maze_plan(state)
        if plan is None or plan.direction is None:
            t.restore_pending(stale)
            self._stale_watch=None
            return Decision(None,f"{why}; no safe replan ({note or 'planner stopped'}); stale key kept",True)
        if plan.direction!=heading:
            hold=self._hold_reason(target,plan)
            if not hold:
                self._defer_stale=stale     # a cadence deferral re-adopts it (command_deferred)
                return self._issue(plan,f"{why}; replanned: {note}{plan.reason}",True)
        nxt=state.neighbor(state.player,heading)
        cancel=Plan(heading,(nxt,) if nxt is not None else ())
        self.cancels=getattr(self,'cancels',0)+1
        self._defer_stale=stale
        return self._issue(cancel,f"{why}; cancel stale key: keep {heading.value}",True,retry=True)

    def _pipelined(self,state):
        """Second key while the pending turn is still in flight (v7).

        ``MazeInputTiming.can_pipeline`` guarantees (under its constant-latency
        window) that a key sent now arrives after the pending key has acted,
        and the forecast lands where THIS key would act after the pending turn.
        A key equal to the landing heading is not needed. A fail-closed
        worst-case forecast falls back to ``escape_forecasts`` exactly like a
        normal decision: the pending turn was often sent because its route
        needs this follow-up, and staying silent keeps the player running
        straight (reproduced: seed 3 / 3 flames, reverse-then-side-step).
        The plan may equal the OBSERVED direction (e.g. turn back after a
        one-cell side step), which ``dispatch.should_send`` would drop as a
        no-op, so such a decision is marked ``retry`` (dispatch-only flag; it
        does not consume the parked retry budget)."""
        plan,note,target=self._timed_maze_plan(state)
        if plan is None:
            return Decision(None,"Waiting for visual turn acknowledgement (no safe pipelined key)",True)
        landing=self.timing.last_landing_heading
        if plan.direction is None or plan.direction==landing:
            return Decision(None,"Waiting for visual turn acknowledgement",True)
        pending=self.timing.pending_direction
        before=getattr(self.timing,'pending_heading',None)
        if (pending is not None and before is not None and pending is before.opposite
                and plan.direction is pending.opposite):
            # v7 review R-3 (jitter flailing): the in-flight key is itself a
            # reversal; reversing it again one tick later is refused only
            # when continuing along it physically survives from the landing.
            h,_,_=self._landing_info()
            if self._keep_going_survives(start=target.player,heading=landing or pending,t0=max(h,0),commit=max(h,1)):
                self.flee_holds=getattr(self,'flee_holds',0)+1
                return Decision(None,"Waiting for visual turn acknowledgement; pipelined double reversal refused "
                                "(continuing survives)",True)
        if pending is not None and plan.direction is pending.opposite and landing is pending:
            # Undoing the in-flight turn one cell later is only progress when
            # that cell holds something to eat; otherwise it is indecision
            # (observed RIGHT/LEFT flip-flops while fleeing). Wait for the
            # acknowledgement and re-plan from the real position instead --
            # but only while continuing along the pending turn is itself not
            # raced by a threat (correcting a bad turn away from a flame is
            # allowed: reproduced seed 3 / 3 flames).
            h,_,_=self._landing_info()
            if (target.player not in (state.pellets|state.bonuses|state.powerups)
                    and target.passable(target.neighbor(target.player,landing))
                    and self._committed_threat(target,landing,max(1,h)) is None):
                return Decision(None,"Waiting for visual turn acknowledgement; pipelined reversal refused",True)
        hold=self._hold_reason(target,plan)
        if hold:
            self.holds+=1
            return Decision(None,f"Waiting for visual turn acknowledgement; holding: {hold}",True)
        risk=getattr(self.timing,'pipeline_overwrite_risk',None)
        if risk is not None and risk(plan.direction,self._now):
            # fresh-v8 FRESH-REQ-4: never risk replacing the pending turn with
            # a key that is illegal where that turn acts (buffered last key wins).
            self.overwrite_holds=getattr(self,'overwrite_holds',0)+1
            return Decision(None,"Waiting for visual turn acknowledgement; pipelined key could overwrite "
                                 "the pending turn",True)
        self.pipelined+=1
        if plan.direction is not None and pending is not None and plan.direction is pending.opposite:
            self._last_rev=(self._now,self._food(state))
        self.last_command=plan.direction
        self.moves+=1
        self.issued_here=plan.direction
        self._retry_planned=False
        return Decision(plan,"Pipelined: "+note+plan.reason,True,retry=plan.direction==state.direction)

    def _timed_maze_plan(self,state):
        """(plan, note, target) from the input-delay forecast; (None, why, None) to stop.

        When the worst-case forecast fails closed, staying silent does not
        avoid the threat (the player keeps its heading), so plan from the SAME
        landing cell against progressively weaker threat models
        (``MazeInputTiming.escape_forecasts``); only the first planner result
        with a direction is used. Stops only when no model leaves a move."""
        target=self._forecast(state)
        if target is not None:
            plan,note=self._commit_checked(target)
            self._plan_landing=target.player
            return plan,note,target
        why=self.timing.last_forecast_reason
        escape=getattr(self.timing,'escape_forecasts',None)
        if escape is None:
            return None,why,None
        for radius,candidate in self._escapes(escape,state):
            plan,note=self._commit_checked(candidate)
            if plan.direction is not None:
                self.escapes+=1
                self._plan_landing=candidate.player
                return plan,f"Escape ({why}; threat radius {radius}): {note}",candidate
        return None,why,None

    def _forecast(self,state):
        if self._ignore_pending:
            return self._with_lag(self.timing.forecast(state,now=self._now,ignore_pending=True))
        try:
            target=self.timing.forecast(state,now=self._now)
        except TypeError:             # timing objects without the v7 ``now`` argument
            target=self.timing.forecast(state)
        return self._with_lag(target)

    # Publishing MazeState.control_lag_ticks (> 1 at 330 ms) to the current
    # planner exit rule killed blue_respawn@330, blue_moving@330 and
    # random_f3_s2@230 in the delayed fixtures (maze-fixes-v7-report, S3).
    # Held OFF (planner default 1) until strategy validates the rule; set True
    # to publish max(1, landing cells).
    PUBLISH_CONTROL_LAG=False

    def _with_lag(self,target):
        """Planner state with ``control_lag_ticks`` (corridors contract; see
        ``MazeInputTiming.control_lag_ticks`` and maze-fixes-v7-contract.txt).
        Untouched when the state class has no such field or the timing cannot
        estimate it (tick unknown) -> the planner default (1) applies."""
        if target is None:
            return None
        if not getattr(self,'PUBLISH_CONTROL_LAG',False):
            return target
        lag_fn=getattr(self.timing,'control_lag_ticks',None)
        if lag_fn is None or not hasattr(target,'control_lag_ticks'):
            return target
        lag=lag_fn()
        if lag is None or lag==target.control_lag_ticks:
            return target
        import dataclasses
        try:
            return dataclasses.replace(target,control_lag_ticks=int(lag))
        except (TypeError,ValueError):
            return target

    def _escapes(self,escape,state):
        return [(r,self._with_lag(c)) for r,c in self._escapes_raw(escape,state)]

    def _escapes_raw(self,escape,state):
        if self._ignore_pending:
            return escape(state,now=self._now,ignore_pending=True)
        try:
            return escape(state,now=self._now)
        except TypeError:
            return escape(state)

    def _landing_info(self):
        """(cells before a key sent now acts, landing heading, next-turn gap).

        The gap is the first route index at which a FOLLOW-UP turn can act
        after a turn at the landing cell: 0 when the timing can pipeline a
        second key one tick later (calibrated, consistent latency), else the
        landing horizon (next key only on the acknowledgement frame)."""
        t=self.timing
        h=getattr(t,'last_horizon',None)
        if h is None:
            h=getattr(t,'horizon',0)
        heading=getattr(t,'last_landing_heading',None) or getattr(t,'heading',None)
        ready=(getattr(t,'latency_window_ms',None) is not None
               and len(getattr(t,'delay_samples',()))>=getattr(t,'PIPELINE_MIN_SAMPLES',10**9))
        return h,heading,(0 if ready else h)

    MAZE_COMMIT_REPLANS = 3     # max extra planner calls per decision for committed-segment safety

    def _commit_checked(self,target):
        """(plan, note): planner result whose committed segment is not raced.

        A turn key is acknowledged only when the player has moved into the
        turn's first cell; the next key is then planned for ``horizon`` cells
        further on. So after a turn at the landing cell the player is
        committed to ``horizon + 1`` cells straight along the new direction
        (fewer if a wall stops it). The planner's own safety rule is a race
        (the player must arrive strictly before any threat flood), but it
        assumes a free choice at every later cell. This applies that race to
        the committed segment: player tick ``1 + j`` (from the landing cell)
        must be < the threat distance (``maze_motion.threat_seeds`` of the
        target, untracked movers at 0, predictions at 1). A failing turn's
        first cell is added to ``enemy_predictions`` (only ADDS threat; the
        planner never steps onto a predicted cell) and the planner is asked
        again, at most ``MAZE_COMMIT_REPLANS`` times. If every alternative
        fails, the planner's first plan is kept (a key is still better than a
        guaranteed straight run)."""
        plan=first=self._choose_maze(target)
        h,heading,gap=self._landing_info()
        if h<1:
            return plan,''
        # Cells committed straight after the turn: until a follow-up key can act.
        h=gap
        cur=target
        rejected=[]
        for _ in range(self.MAZE_COMMIT_REPLANS):
            d=plan.direction
            if d is None or d==heading:
                break
            bad=self._committed_threat(cur,d,h)
            if bad is None:
                break
            rejected.append(f"{d.value} (committed cell {bad})")
            first_cell=cur.neighbor(cur.player,d)
            cur=replace(cur,enemy_predictions=cur.enemy_predictions|{first_cell})
            plan=self._choose_maze(cur)
        else:
            d=plan.direction
            if d is not None and d!=heading and self._committed_threat(cur,d,h) is not None:
                plan=first
                rejected=[]
        if plan.direction is None:
            return first,''
        if not rejected:
            return plan,''
        self.commit_replans+=1
        return plan,f"rejected {', '.join(rejected)}: "

    @staticmethod
    def _committed_threat(target,d,h):
        """First cell of the committed straight segment after turning ``d`` at
        the landing cell that a threat can reach no later than the player, else None.

        Threat arrival uses ``maze_motion.threat_distances``: worst case for
        untracked flames, heading-aware (no U-turn except at dead ends) for
        verified tracks, so following a flame that is visibly running away is
        not rejected (v7 QA F1). Contact cells always fail."""
        from .maze_motion import threat_distances
        seg=[];cur=target.player
        for _ in range(h+1):
            nxt=target.neighbor(cur,d)
            if not target.passable(nxt):
                break
            seg.append(nxt);cur=nxt
        if not seg:
            return None
        contact=target.enemies|target.frozen_enemies|target.hazards
        dist=threat_distances(target,h+2)
        for j,cell in enumerate(seg):
            if cell in contact or dist.get(cell,10**9)<=1+j:
                return cell
        return None

    def _hold_reason(self,target,plan):
        """Why a planned turn should NOT be sent now ('' = send it).

        After a key lands at the forecast cell, the next key can only be
        planned from the acknowledgement frame and lands ``horizon`` cells
        later. A route that needs its next turn sooner, at a cell the player
        would run past (the turn direction stays open there), cannot be
        followed in time: sending it produces an overshoot and, typically, a
        reversal ping-pong in a corridor. Hold the heading instead, but only
        when the straight cell from the landing cell is open, not a contact,
        hazard or predicted cell, and outside one-step reach of a moving
        enemy (same rule as a parked re-plan). Otherwise the plan is sent."""
        h,heading,gap=self._landing_info()
        d=plan.direction
        if heading is None or h<1 or d is None or d==heading or not plan.path:
            return ''
        route=plan.path
        if target.neighbor(target.player,d)!=route[0]:
            return ''
        turn=None
        for j in range(min(gap,len(route)-1)):
            if target.neighbor(route[j],d)!=route[j+1]:
                turn=j
                break
        if turn is None or not target.passable(target.neighbor(route[turn],d)):
            return ''
        if not self._straight_safe(target,heading,h):
            return ''
        return (f"{d.value} at {target.player} needs another turn at {route[turn]} "
                f"inside the {h}-cell input delay")

    def _straight_safe(self,target,heading,h):
        """Holding ``heading`` from the landing is safe: the straight cell is
        open, not a contact/hazard/predicted cell, outside one-step reach of a
        moving enemy, and the committed straight run of the next input delay
        has no predicted collision (``_committed_threat``)."""
        straight=target.neighbor(target.player,heading)
        from .maze_motion import tracked_sources
        if (not target.passable(straight) or straight in target.enemies or straight in target.frozen_enemies
                or straight in target.hazards or straight in target.enemy_predictions):
            return False
        moving=target.enemies-target.frozen_enemies-tracked_sources(target)
        if any(target.neighbor(straight,k) in moving for k in Direction):
            return False
        # Holding also commits us to straight motion during the next input
        # delay. A clear first cell alone is insufficient in a long corridor.
        return self._committed_threat(target,heading,h) is None

    REV_DAMP_S=2.0

    def _food(self,state):
        return len(state.pellets)+len(state.bonuses)+len(state.powerups)

    FEAR_PREFIXES=('flee','cornered','trapped')

    def _note_reversal(self,plan,now,state):
        """Remember an issued reversal (vs observed or landing heading)."""
        t=self.timing
        d=plan.direction
        if d is None:
            return
        if any(h is not None and d is h.opposite for h in (t.heading,getattr(t,'last_landing_heading',None))):
            self._last_rev=(now,self._food(state))

    def _keep_going_survives(self,start=None,heading=None,t0=0,commit=None,reversals=0):
        """Physical continuation check (maze_motion.continuation_survives):
        from the observed position keep the heading through the committed
        input delay (h cells), then any non-reversing route that never enters
        a dead-end pocket must stay ahead of every flame for a horizon of
        max(8, 2h+4) ticks."""
        from .maze_motion import continuation_survives
        t=self.timing
        st=self.state
        heading=heading or t.heading
        if st is None or heading is None:
            return False
        h=max(1,int(getattr(t,'last_horizon',0) or t.horizon or 0))
        horizon=max(8,2*h+4)
        # Holding sends NOTHING now: the earliest deviation is a key sent at
        # the next decision (>= 1 tick later) that acts h cells after that,
        # so the straight commitment is h + 1 cells (reproduced: h cells let a
        # head-on hold through, blue_respawn@230).
        return continuation_survives(st,start or st.player,heading,t0,h+1 if commit is None else commit,horizon,
                                     reversals=reversals)

    # v8 (F4): with 0 reversals a small ring + omnidirectional worst-case flame
    # never "survives" 8+ ticks, so the food damper could never hold and the
    # guarded-pellet ping-pong ran on (unsafe_guarded@330: 25 reversals, the
    # planner flipping between two pellets on either side of a patrol). A food
    # hold only POSTPONES the planner's reversal by one decision, so when the
    # strict rule fails the hold may instead pass continuation_survives'
    # documented damper mode (keep going, at most one reversal after the
    # straight commitment, still the full horizon) -- but only if holding spends
    # NO safety margin: every committed straight cell c_i (tick i) stays out of
    # every flame's reach for a full horizon beyond its arrival
    # (threat_distances(c_i) >= i + horizon), so the postponed reversal can be
    # issued at any later decision. R-5 unchanged: a flame closing the corridor
    # ahead (test_never_damps_into_a_corridor_a_flame_closes: margin 6 < 8) is
    # never damped, nor a pocket/pincer (exit_timing_ok), nor an 'exit' reason.
    # R-3 flee holds always use 0 reversals.
    DAMP_REVERSALS=1

    def _damp_hold_ok(self):
        if self._keep_exit_ok():
            return True
        if not self.DAMP_REVERSALS:
            return False
        from .maze_motion import threat_distances
        st=self.state
        heading=self.timing.heading
        if st is None or heading is None:
            return False
        t=self.timing
        hh=max(1,int(getattr(t,'last_horizon',0) or t.horizon or 0))
        commit,horizon=hh+1,max(8,2*hh+4)        # as _keep_going_survives
        dist=threat_distances(st,commit+horizon+2)
        inf=10**9
        cur=st.player
        for i in range(1,commit+1):
            nxt=st.neighbor(cur,heading)
            if st.passable(nxt):
                cur=nxt
            if dist.get(cur,inf)<i+horizon:
                return False
        return self._keep_exit_ok(reversals=self.DAMP_REVERSALS)

    def _keep_exit_ok(self,reversals=0):
        """R-5: keeping the heading passes BOTH
        * the planner's exit-timing rule (maze_motion.exit_timing_ok: straight
          commitment h + 1 cells, never into a dead-end pocket, no corridor /
          junction pincer, slack 1 + h >= the planner's 1 + control_lag_ticks), and
        * the physical race (``_keep_going_survives``: committed delay plus a
          non-reversing escape over max(8, 2h+4) ticks ahead of every flame),
          which covers the single-flame head-on/behind case the planner leaves
          to its capped race -- never just "the next 1-2 cells are free"."""
        from .maze_motion import exit_timing_ok
        t=self.timing
        st=self.state
        if st is None or t.heading is None:
            return False
        h=max(1,int(getattr(t,'last_horizon',0) or t.horizon or 0))
        return exit_timing_ok(st,st.player,t.heading,h+1,1+h) and self._keep_going_survives(reversals=reversals)

    def _flee_flipflop(self,plan,note):
        """v7 review R-3: '' or why a FLEE/ESCAPE reversal is held.

        Reproduced (review comb_loop / tunnel_pincer): alternating
        LEFT/RIGHT 'flee' keys on a loop, each acting one input delay late,
        let a slower flame catch a player that could simply keep running
        away. A threat-driven reversal issued within REV_DAMP_S of the
        previous reversal is held ONLY when keeping the heading physically
        survives (``_keep_going_survives``: committed delay + non-reversing
        escape over a horizon, no pocket entry, heading-aware/worst-case
        flame reach). Otherwise -- head-on flame, pincer, dead end -- the
        planner's reversal is sent unchanged. The first reversal of an
        escape is never held."""
        last=getattr(self,'_last_rev',None)
        heading=self.timing.heading
        d=plan.direction
        if last is None or heading is None or d is None or d is not heading.opposite:
            return ''
        if self._now-last[0]>self.REV_DAMP_S:
            return ''
        if not (note.startswith('Escape') or plan.reason.startswith(self.FEAR_PREFIXES)):
            return ''
        if not self._keep_going_survives():
            return ''
        self.flee_holds=getattr(self,'flee_holds',0)+1
        return f"{d.value} would flip a flee direction again; keeping {heading.value} physically outruns the flames"

    def _damp_reversal(self,target,plan,note):
        """v7 QA F4: '' or why a food-seeking reversal is held.

        Reproduced (unsafe_guarded @330 ms): a flame patrolling next to the
        remaining pellets made the planner reverse every 3 ticks for 70+
        ticks (approach while it recedes, retreat while it approaches); with
        the input delay each reversal only wastes the delay, nothing is ever
        reached. After an issued reversal, a second reversal within
        ``REV_DAMP_S`` with nothing eaten meanwhile is held when its target
        is ordinary food (pellet/bonus, not a power-up or a blue flame), the
        plan is not an escape plan, and keeping the heading is safe by the
        same checks as ``_hold_reason`` (no predicted collision). Threat
        driven reversals (escape forecasts, unsafe straight) are never held."""
        last=getattr(self,'_last_rev',None)
        h,heading,_=self._landing_info()
        d=plan.direction
        if last is None or heading is None or d is None or d is not heading.opposite or note:
            return ''
        t0,food=last
        if self._now-t0>self.REV_DAMP_S or self._food(self.state)<food:
            return ''
        if not self._damp_mode_ok(plan):
            return ''
        dest=plan.path[-1] if plan.path else None
        edible=getattr(self.state,'edible_enemies',None) or ()
        if dest is None or dest in target.powerups or dest in edible:
            return ''
        if any(c in target.powerups or c in edible for c in plan.path):
            return ''                   # a route through a power-up / blue flame is not 'ordinary food'
        if dest not in target.pellets and dest not in target.bonuses:
            return ''
        if not self._straight_safe(target,heading,max(h,1)):
            return ''
        # v7 review R-5: never hold straight into a dead-end pocket or a
        # corridor the flames can close before it is left (the planner's exit
        # timing may be why it reverses); an explicit exit-timing reason from
        # the planner is never damped either (corridors/fixes contract).
        if 'exit' in plan.reason.lower() or not self._damp_hold_ok():
            return ''
        self.damped=getattr(self,'damped',0)+1
        return f"{d.value} would reverse again within {self.REV_DAMP_S:.0f} s of the last reversal with nothing eaten"

    # ------------------------------------------------------- v8 bend bracket

    # One repeat, one tick after the first bend key: it covers a first key that
    # arrived one step early (unbuffered game drops it). A later repeat only
    # stalls latency calibration (its ack bounds L from below by ~0; measured
    # on the own stair-loop family at once 330 ms: perpetual stalls).
    BEND_REPEATS=1
    # Early bend keys (one cell before the landing) measured worse: the pending
    # early key blocks a reversal decision for a tick (stair family buffered
    # 310 ms 18->16 alive, comb_fast_k0 once 330 died). Kept for experiments.
    BEND_EARLY=False

    # ------------------------------------------------------- speed bend chain
    #
    # Live v16.2-v16.5 recordings (123 speed episodes): at speed (x1.9, ~75 ms/cell) the turn key
    # for the SECOND of two close bends (a pure bend 1-3 cells after the bend being taken) was decided only after
    # the visual ack of the first turn (cell change ~0.4 cell + one frame after the turn), and reached the game
    # with a median lead of 63-67 ms before the player entered the bend: 63% of those bends stalled at the wall
    # (2.26 ticks dwell vs 1.0). Stall rate by key lead at speed: <50 ms 100%, 50-75 ms 59%, >=75 ms 12-19%.
    # While the first key (K1 = d1) is still pending and the player is AT that bend cell T1, the next bend T2
    # and its exit d2 are fixed by the board: the corridor T1 -> T2 has no other exit and d2 is illegal on every
    # cell before T2, so d2 sent now can only act at T2 (buffered game: applied at the first legal cell). It
    # cannot override K1 when T1 is a pure bend (d2 illegal at T1) or when K1's turn is already visible
    # (state.direction == d1); K1 is >= CHAIN_MIN_GAP_S old (client change throttle is 70 ms). Offline replay of
    # the rule on the recorded speed bends: fires on 124 of 587, lead p50 65 -> 112 ms, est. stall rate there
    # 0.63 -> 0.22 (all speed bends 0.41 -> 0.32; est. mean dwell 1.76 -> 1.56 ticks). Speed effect only (belief
    # factor > 1 AND tick <= CHAIN_MAX_TICK_MS): the unbuffered 'once' fixtures and normal speed are unchanged.
    BEND_CHAIN=True             # kill switch
    CHAIN_REQUIRE_ACK=True      # kill switch: no chain key before K1 can have acted (unless K1 visibly acted)
    STUCK_WATCHDOG=True         # kill switch: parked + unacknowledged key -> resend, then next-best legal direction
    CHAIN_MAX_TICK_MS=110.0
    CHAIN_MIN_GAP_S=0.07
    CHAIN_MAX_CELLS=3
    CHAIN_THREAT_MARGIN=2       # path cell i must be > i + margin ticks from every dangerous flame

    def _bend_chain(self,state,now):
        """Decision sending the next forced bend key behind the pending one, else None."""
        t=self.timing
        if (not self.BEND_CHAIN or t is None or not getattr(t,'chain_sent',None) or not t.pending
                or t.pending_pipelined or getattr(t,'pipelined_key',None) is not None):
            return None
        if float(getattr(self,'speed_factor',1.0) or 1.0)<=1.01:
            return None
        tick=t.tick_ms
        since=t.pending_since
        if not tick or tick>self.CHAIN_MAX_TICK_MS or since is None or now-since<self.CHAIN_MIN_GAP_S:
            return None
        d1=t.pending_direction
        h=getattr(t,'pending_heading',None)
        if d1 is None or h is None or h is d1 or h is d1.opposite:
            return None
        T1=state.player
        flipped=getattr(state,'direction',None) is d1
        pure=self._forced_bend(state,T1,h) is d1
        if not pure and not (flipped and state.passable(state.neighbor(T1,d1))):
            return None
        path=[T1]
        c=T1
        T2=d2=None
        for _ in range(self.CHAIN_MAX_CELLS):
            c=state.neighbor(c,d1)
            if c is None or not state.passable(c) or c in path:
                return None
            path.append(c)
            exits=[k for k in Direction if k is not d1.opposite and state.passable(state.neighbor(c,k))]
            if exits==[d1]:
                continue
            if len(exits)==1 and exits[0] is not d1:
                T2,d2=c,exits[0]
            break
        if T2 is None:
            return None
        if state.passable(state.neighbor(T1,d2)) and not flipped:
            return None             # U-shape: d2 legal at T1 could replace K1 before it acted
        if (self.CHAIN_REQUIRE_ACK and not flipped
                and now-since<float(getattr(t,'delay_ms',None) or 230.0)/1000.0):
            # the client keeps ONE buffered direction. K2 sent before K1 can have acted (all 28 live chains: 66-253 ms
            # after K1 vs a 226-322 ms input delay) replaces a still-buffered K1; d2 is illegal at T1 (S-shape: d2 is the
            # blocked heading), so the player stops at T1's wall. Live v16.6-v16.10: 4/28 chains -> 1.25-1.39 s stuck
            # facing the wall, then 'not acknowledged ... board frozen' stop + runtime recovery. Wait for K1 to act.
            self.chain_ack_refused=getattr(self,'chain_ack_refused',0)+1
            return None
        nxt=state.neighbor(T2,d2)
        path.append(nxt)
        try:
            from .maze_motion import threat_distances
            contact=state.enemies|state.frozen_enemies|state.hazards
            dist=threat_distances(state,len(path)+self.CHAIN_THREAT_MARGIN+1)
        except Exception:
            return None
        inf=10**9
        for i,cell in enumerate(path):
            if cell in contact or dist.get(cell,inf)<=i+self.CHAIN_THREAT_MARGIN:
                self.chain_threat_veto=getattr(self,'chain_threat_veto',0)+1
                return None
        self._chain_plan=dict(dir=d2,t1=T1,t2=T2,k1=d1)
        self.chains=getattr(self,'chains',0)+1
        return Decision(Plan(d2,tuple(path[1:])),f"Bend chain: {d2.value} for the forced bend at {T2} "
                        f"behind pending {d1.value} at {T1} ({len(path)-2} cells, speed)",True,
                        retry=d2 is getattr(state,"direction",None))   # S-shape: d2 == the observed heading

    @staticmethod
    def _forced_bend(state,cell,heading):
        """The unique non-reversing exit at ``cell`` when the heading is blocked
        there (a pure bend: the player stops at the wall without a key), else None."""
        if heading is None or not state.passable(cell) or state.passable(state.neighbor(cell,heading)):
            return None
        exits=[k for k in Direction if k is not heading and k is not heading.opposite
               and state.passable(state.neighbor(cell,k))]
        return exits[0] if len(exits)==1 else None

    def _bend_mark(self,state,target,plan):
        """(plan, note) with v8 bend-bracket bookkeeping.

        Reproduced (review comb_fast_k22 jit200, comb_fast_k0 once330): at a
        pure bend the single turn key arrived one cell late (jitter: the player
        stopped at the wall for a tick) or one cell early (unbuffered game:
        the key acted where the turn was illegal and was dropped); a same-speed
        flame behind caught the stopped player. At a pure bend the turn is the
        only non-reversing move and the turn key is illegal on every straight
        cell before it, so the SAME key may be sent early and repeated:
        a buffered game keeps it until the bend; an unbuffered game uses
        whichever copy arrives on the bend step; after the turn a copy equals
        the heading (no-op). Keys stay ordered: any other key ends the bracket.
        * early: the plan keeps the heading to a pure bend one cell past the
          landing and turns there -> the bend key is sent now;
        * a planned turn at a pure bend (landing == bend) arms the bracket;
        * ``_bend_repeat`` sends up to BEND_REPEATS copies one tick apart
          while the key is unacknowledged and the player has not passed the bend."""
        self._bend_plan=None
        t=self.timing
        if t is None or not getattr(t,'tick_ms',None):
            return plan,''
        h,heading,_=self._landing_info()
        if heading is None or plan.direction is None or getattr(t,'heading',None) is None:
            return plan,''
        cur=self.state.player if self.state is not None else None
        L=target.player
        straight=self._cells_to(state,cur,L,t.heading)
        if straight is None:
            return plan,''
        d=plan.direction
        if d is not heading and d is not heading.opposite:
            if self._forced_bend(target,L,heading) is d:
                self._bend_plan=dict(dir=d,corner=L,cells=frozenset(straight),origin=cur)
            return plan,''
        if d is not heading or not plan.path or not self.BEND_EARLY:
            return plan,''
        C=target.neighbor(L,heading)
        bend=self._forced_bend(target,C,heading)
        if (bend is None or plan.path[0]!=C or len(plan.path)<2 or plan.path[1]!=target.neighbor(C,bend)
                or any(target.passable(target.neighbor(c,bend)) for c in straight)):
            # The early key must be illegal on every straight cell before the
            # bend (a buffered game would otherwise turn there).
            return plan,''
        self._bend_plan=dict(dir=bend,corner=C,cells=frozenset(straight)|{C},origin=cur)
        self.bend_early=getattr(self,'bend_early',0)+1
        return Plan(bend,plan.path,plan.reason),f"Bend key early ({bend.value} at {C}): "

    @staticmethod
    def _cells_to(state,start,end,heading):
        """Cells from ``start`` straight along ``heading`` up to ``end`` (incl.), or None."""
        if start is None or heading is None:
            return None
        cells=[start];cur=start
        for _ in range(16):
            if cur==end:
                return cells
            cur=state.neighbor(cur,heading)
            if cur is None or not state.passable(cur):
                return None
            cells.append(cur)
        return None

    def _latency_uncertain(self):
        """The landing estimate may put a key one step EARLY: latency not yet
        calibrated by the physical model (< 2 clean samples), or the estimate
        was raised by a proven missed-turn floor (reproduced comb_fast_k0
        once 330 ms: floor 280 ms -> estimate ~360 ms, bend key arrived a step
        early and an unbuffered game dropped it). A calibrated window keeps its
        clean samples (a repeat loosens the sample's lower bound by a tick and
        measurably stalled calibration on the stair family at once 330 ms)."""
        t=self.timing
        fn=getattr(t,'_latency_ms',None)
        if fn is None:
            return True
        return fn() is None or getattr(t,'latency_floor_ms',None) is not None

    def _bend_repeat(self,state,now):
        """Decision repeating the pending bend key (v8 bracket), else None."""
        b=self._bend
        t=self.timing
        if b is None or t is None:
            return None
        if (not t.pending or t.pending_direction is not b['dir'] or t.pending_pipelined
                or state.player not in b['cells']):
            self._bend=None
            return None
        # A key sent AT the bend cannot arrive early there (it is legal on
        # every later step); a lost key is the retry path's job (v6 rules).
        if b.get('origin')==b['corner']:
            return None
        tick=t.tick_ms
        if not tick or b['dups']>=self.BEND_REPEATS or now<b['last']+0.9*tick/1000.0:
            return None
        if not b.get('uncertain',True):
            return None
        nxt=state.neighbor(b['corner'],b['dir'])
        from .maze_motion import tracked_sources
        moving=state.enemies-state.frozen_enemies-tracked_sources(state)
        if (not state.passable(nxt) or nxt in state.enemies or nxt in state.frozen_enemies
                or nxt in state.hazards or nxt in state.enemy_predictions
                or any(state.neighbor(nxt,k) in moving for k in Direction)):
            # Never re-enable a turn that now runs into a flame (an unbuffered
            # game would only act on a copy); the in-flight key is unchanged.
            self._bend=None
            return None
        b['dups']+=1
        self.bend_repeats=getattr(self,'bend_repeats',0)+1
        return Decision(Plan(b['dir'],(nxt,)),f"Bend key repeat {b['dups']}/{self.BEND_REPEATS}: "
                        f"{b['dir'].value} at {b['corner']} (unacknowledged)",True,retry=True)

    # ------------------------------------------------- pre-sent buffered turn
    #
    # LIVE evidence (QUALITY q_live_buffer, 314 bot taps): the IQOS server keeps a direction that is
    # not legal yet and applies it at the FIRST cell where it is legal (106 of 107 such taps turned 2-3 cells
    # later without a newer tap), while the visible response of an immediately legal tap spreads p10/p50/p90
    # 90/154/304 ms -- wider than one cell (134-166 ms). A turn key aimed at the forecast landing cell is
    # therefore late about half the time (10-11 missed turns per game; death D1 g1c L4: DOWN arrived ~16 ms
    # after the player left the turn cell). When the planned route keeps the heading 1..PRESEND_LEAD cells
    # past the landing and then turns ``d`` at T, and ``d`` is blocked on EVERY cell from the observed cell
    # up to T (corridor proof), ``d`` sent NOW can only act at T however early it arrives, and it gains
    # 1..PRESEND_LEAD steps of margin against arriving late. Reversals are never pre-sent (always legal).
    # While it is in flight the controller keeps re-planning from the projection WITHOUT the key (exact up
    # to T); a threat-driven or safety-failing disagreement overrides it (new turn key, or the heading as a
    # cancel while the landing is still before T); food-only disagreements keep it (no dithering).
    PRESEND=True
    PRESEND_LEAD=2
    PRESEND_REPEAT=True     # unbuffered-key robustness ('once' fixtures): repeat at the just-in-time landing
    PRESEND_ROUTE=True      # also pre-send a turn of the planner's published survival continuation (last_route)
    PRESEND_KEEP_FOOD=True  # keep the pre-sent turn against a safe non-threat replan (QUALITY Q3 churn; measuring)
    PRESEND_TOUR=True       # dense dots: continue the 1-cell collect path along the legacy coverage tour
    PRESEND_SURVIVE=True   # threat near: pre-send only into a branch that lives the planner's full horizon
    PRESEND_OVERRIDE_MODES=frozenset({'survive','legacy-flee','hunt','legacy-hunt','wait'})

    def _ps_count(self,reason):
        """Count why a pre-send candidate was rejected, and 'SENT' pre-sends (decision recorder diagnostics);
        returns None."""
        c=getattr(self,'presend_reject',None)
        if c is None:
            c=self.presend_reject={}
        c[reason]=c.get(reason,0)+1
        return None

    def _presend_candidate(self,state,target,plan):
        """Pre-send dict(dir, turn, lead, heading, order, cells, origin) for ``plan`` or None."""
        t=self.timing
        if (not self.PRESEND or t is None or target is None or plan is None or plan.direction is None
                or not plan.path or not getattr(t,'tick_ms',None)):
            return self._ps_count('no plan/timing')
        h=getattr(t,'heading',None)
        hl=getattr(t,'last_landing_heading',None) or h
        if h is None or hl is not h or plan.direction is not h:
            return self._ps_count('turn at landing' if (h is not None and plan.direction is not h) else 'heading')
        route=tuple(plan.path)
        lr=getattr(self.maze_planner,'last_route',None) if self.PRESEND_ROUTE else None
        if (lr and lr[0]==target.player and lr[1] is plan.direction and len(lr[2])>len(route)
                and tuple(lr[2][:len(route)])==route):
            route=tuple(lr[2])      # plan path + the planner's survival continuation (threat near)
        if self.PRESEND_TOUR and len(route)<self.PRESEND_LEAD+2:
            # Dense dots: the collect path ends at the next dot (1 cell) and hides the corner behind it.
            # The legacy coverage tour (route + tail, computed from this very target) shows it.
            lp=getattr(self.maze_planner,'legacy',None) or self.maze_planner
            tour=tuple(getattr(lp,'tour',()) or ())
            if (len(tour)>len(route) and getattr(lp,'_tour_from',None)==target.player
                    and tour[:len(route)]==route):
                route=tour[:self.PRESEND_LEAD+2]
        prev=target.player
        turn=None
        for j,c in enumerate(route[:self.PRESEND_LEAD+1]):
            if c==target.neighbor(prev,h):
                prev=c
                continue
            d=next((k for k in Direction if target.neighbor(prev,k)==c),None)
            if d is None or d is h or d is h.opposite or j==0:
                return self._ps_count('route not straight-then-turn')
            turn=(j,prev,d)
            break
        if turn is None:
            return self._ps_count('no turn within lead')
        j,T,d=turn
        corridor=[state.player]
        for c in tuple(getattr(t,'last_landing_path',()) or ())+tuple(route[:j]):
            if c!=state.neighbor(corridor[-1],h):
                return self._ps_count('corridor not straight')         # wall stop / not one straight run
            corridor.append(c)
        if corridor[-1]!=T or len(set(corridor))!=len(corridor):
            return self._ps_count('corridor mismatch')
        if any(state.passable(state.neighbor(c,d)) for c in corridor[:-1]):
            return self._ps_count('turn legal earlier')             # legal earlier: a buffered key would turn there
        if not state.passable(state.neighbor(T,d)):
            return self._ps_count('turn blocked')
        if not state.passable(state.neighbor(T,h)):
            # Pure bend / wall stop: a late key only stalls a tick there (never a missed turn) and the v8 bend
            # bracket owns it (incl. unbuffered 'once' repeats: test_full_speed_chase_survives_delays failed
            # with bend pre-sends). Pre-send only where going straight past T is possible (D1 class).
            return self._ps_count('pure bend')
        if not self._presend_safe(target,route[:j],T,d,j):
            return self._ps_count('unsafe')
        if self.PRESEND_SURVIVE and not self._presend_survives(target,route,j,d):
            self.presend_survive_veto=getattr(self,'presend_survive_veto',0)+1
            return self._ps_count('survive veto')             # threat near and the branch after the turn fails the worst-case horizon
        try:
            at_t=replace(target,player=T)
        except (TypeError,ValueError):
            return None
        if self._hold_reason(at_t,Plan(d,tuple(route[j:]),plan.reason)):
            return self._ps_count('hold after turn')             # the route needs another turn inside the input delay after T
        return dict(dir=d,turn=T,lead=j,heading=h,order=tuple(corridor),cells=frozenset(corridor),
                    origin=state.player)

    LAST_DITCH=True     # planner/forecast give no move: longest worst-case survival move instead of a recovery stop

    def _last_ditch(self,state,why):
        """No forecast/planner move (every model catches the player). v11 returned a STOP here -> runtime recovery:
        no keys for >= 0.75 s and a fresh controller (live v11_g3 t=144.18 'No safe position' -> death 145.04).
        The worst case is often pessimistic (QUALITY PNR witnesses survive later than the bot gives up), so take the
        move with the longest lag-robust worst-case survival (JunctionPlanner rating, observed cell); keep the
        heading (no key, no stop) when it rates best or nothing can be rated."""
        self.last_ditch=getattr(self,'last_ditch',0)+1
        h=getattr(state,'direction',None) or getattr(self.timing,'heading',None)
        best=None
        try:
            from .junction_planner import _Ctx,_DIRS
            cfg=getattr(self._ensure_maze_planner(),'cfg',None)
            if cfg is not None and h is not None:
                rated=state if getattr(state,'direction',None) is h else replace(state,direction=h)
                ctx=_Ctx(rated,cfg)
                if ctx.ok:
                    res={k:ctx.move_survival(k,cfg.horizon) for k in range(4) if ctx.m.pnb[ctx.p][k]>=0}
                    if res:
                        k=max(res,key=lambda k:(res[k][0],res[k][1],k==ctx.ph,-k))
                        best=(_DIRS[k],res[k][0],res.get(ctx.ph,(None,))[0],cfg.horizon)
        except Exception as exc:     # rating failure: hold the heading (never a stop)
            self.last_ditch_errors=getattr(self,'last_ditch_errors',0)+1
            return Decision(None,f"Last-ditch: keep heading (rating failed: {type(exc).__name__}; {why})",True)
        if best is None or best[0] is h or best[1]<=(best[2] or 0):
            return Decision(None,f"Last-ditch: keep heading ({why})",True)
        d,t_best,t_head,H=best
        nxt=state.neighbor(state.player,d)
        return self._issue(Plan(d,(nxt,) if nxt is not None else ()),
                           f"Last-ditch {d.value}: worst-case {t_best}/{H} vs heading {t_head} ({why})",True)

    def _presend_survives(self,target,route,j,d):
        """Threat near (planner survival radius) -> the turn is pre-sent only when the branch after it lives the
        planner's whole worst-case horizon (same flood/DFS as JunctionPlanner._survive). A pre-send commits the
        turn ~lead ticks earlier than the just-in-time key; fixture traces (choke_patrol/unsafe_guarded) showed
        it committing into a patrolled lane the survival layer rated 1/14 a tick later."""
        # Every 'cannot rate' path fails CLOSED (no pre-send = v11 just-in-time key); no threat_near test: the lead
        # puts the turn beyond the planner's radius.
        cfg=getattr(self.maze_planner,'cfg',None)
        if cfg is None or not hasattr(cfg,'horizon') or len(route)<=j:
            self.presend_survive_unrated=getattr(self,'presend_survive_unrated',0)+1
            return False
        try:
            from .junction_planner import _Ctx,_DIDX
            ctx=_Ctx(target,cfg)
            v=ctx.m.index.get(route[j]) if ctx.ok else None
            if v is None:
                self.presend_survive_unrated=getattr(self,'presend_survive_unrated',0)+1
                return False
            H=int(cfg.horizon)
            if ctx.A[v]<=j+1:
                return False
            if getattr(cfg,'lag_robust',False):
                # the escape key after the turn also lands with the lag: keep d for settle_cells, then free DFS
                ticks,_=ctx._settle(v,_DIDX[d],j+1,ctx.A[v]-(j+1),H)
                return ticks>=H
            ticks,_=ctx._dfs(v,_DIDX[d],j+1,max(1,H-(j+1)))
            return ticks>=max(1,H-(j+1))
        except Exception as exc:
            # FAIL CLOSED (QUALITY csnap1 review): no proof -> no pre-send (v11 just-in-time behaviour).
            self.presend_survive_errors=getattr(self,'presend_survive_errors',0)+1
            self.presend_survive_last_error=type(exc).__name__
            return False

    def _presend_safe(self,target,straight,T,d,j):
        """The pre-sent route is not raced: straight cells (ticks 1..j after the landing) and the
        committed segment after turning ``d`` at T (ticks j+1..) stay strictly ahead of every
        threat (``threat_distances``; same race as ``_committed_threat``)."""
        from .maze_motion import threat_distances
        _,_,gap=self._landing_info()
        seg=max(int(gap or 0),1)+1
        contact=target.enemies|target.frozen_enemies|target.hazards
        dist=threat_distances(target,j+seg+3)
        inf=10**9
        for i,c in enumerate(straight):
            if c in contact or dist.get(c,inf)<=i+1:
                return False
        if T in contact or dist.get(T,inf)<=j:
            return False
        cur=T
        for i in range(seg):
            nxt=target.neighbor(cur,d)
            if not target.passable(nxt):
                break
            if nxt in contact or dist.get(nxt,inf)<=j+1+i:
                return False
            cur=nxt
        return True

    def _presend_mark(self,state,target,plan):
        """(plan, note): the plan's upcoming turn key sent now when the corridor proof holds."""
        t=self.timing
        if t is None or getattr(t,'pending',False):
            return plan,''
        ps=self._presend_candidate(state,target,plan)
        if ps is None:
            return plan,''
        self._presend_plan=ps
        self._plan_landing=ps['turn']           # the cell where this key is planned to act (_intent)
        return (Plan(ps['dir'],plan.path,plan.reason),
                f"Pre-send {ps['dir'].value} for the turn at {ps['turn']} (lead {ps['lead']}): ")

    def _presend_resolve(self,state):
        """Forget a pre-sent turn that is no longer the pending key (acknowledged, replaced, cleared)."""
        ps=self._presend
        if ps is None:
            return
        t=self.timing
        if t is None or t.pending_direction is not ps['dir'] or t.pending_since!=ps['sent']:
            if state.player==state.neighbor(ps['turn'],ps['dir']):
                self.presend_acks=getattr(self,'presend_acks',0)+1
            self._presend=None
        elif state.player not in ps['cells']:
            self._presend=None      # left the proven corridor (skipped frames): normal pending rules

    def _presend_review(self,state,now):
        """Decision while a pre-sent turn is in flight, or None for the normal pending rules
        (landing already at/after the turn cell = committed, or not a pre-sent key)."""
        ps=self._presend
        t=self.timing
        if ps is None or t is None or not t.pending:
            return None
        d,T,h,order=ps['dir'],ps['turn'],ps['heading'],ps['order']
        if (t.pending_direction is not d or t.pending_pipelined or t.heading is not h
                or state.player not in ps['cells']):
            self._presend=None
            return None
        self._ignore_pending=True
        try:
            plan,note,target=self._timed_maze_plan(state)
        except RuntimeError:
            plan,note,target=None,'forecast error',None
        finally:
            self._ignore_pending=False
        seq=[state.player]+list(getattr(t,'last_landing_path',()) or ())
        iT=order.index(T)
        idx=[order.index(c) if c in ps['cells'] else None for c in seq]
        if None in idx or max(idx)>iT or any(b!=a+1 for a,b in zip(idx,idx[1:])):
            if not ps.get('committed'):
                ps['committed']=True
                self.presend_committed=getattr(self,'presend_committed',0)+1
            return None
        iL=idx[-1]
        tag=f"Pre-sent {d.value} turn at {T}"
        if plan is None or plan.direction is None:
            self.presend_keeps=getattr(self,'presend_keeps',0)+1
            return Decision(None,f"{tag} kept (no replan: {note or 'planner stopped'})",True)
        if target.player==T and plan.direction is d:
            agree=True
        else:
            cand=self._presend_candidate(state,target,plan)
            agree=cand is not None and cand['turn']==T and cand['dir'] is d
        if agree:
            self.presend_keeps=getattr(self,'presend_keeps',0)+1
            if iL>=iT and not ps.get('repeated') and self.PRESEND_REPEAT:
                # Just-in-time copy of the SAME key when the landing reaches T: a buffered server already
                # holds it (no-op), an unbuffered one dropped the early copy and uses this one (v11 timing).
                nxt=state.neighbor(T,d)
                self._presend_repeat=True
                return Decision(Plan(d,(nxt,) if nxt is not None else ()),
                                f"{tag} pending: plan agrees; just-in-time repeat",True,retry=True)
            return Decision(None,f"{tag} pending: plan agrees",True)
        mode=getattr(self.maze_planner,'last_mode','') or ''
        threat=(note.startswith('Escape') or plan.reason.startswith(self.FEAR_PREFIXES)
                or mode in self.PRESEND_OVERRIDE_MODES)
        safe=self._presend_safe(target,order[iL+1:iT+1],T,d,iT-iL)
        if safe and not threat and self.PRESEND_KEEP_FOOD:
            self.presend_keeps=getattr(self,'presend_keeps',0)+1
            return Decision(None,f"{tag} kept: {mode} replan not threat-driven ({plan.reason[:40]})",True)
        why=('unsafe now' if not safe else mode or 'threat')
        k=plan.direction
        newps=None
        if k is h:
            newps=self._presend_candidate(state,target,plan)
            if newps is not None:
                k=newps['dir']
        else:
            hold=self._hold_reason(target,plan) or self._flee_flipflop(plan,note)
            if hold:
                if safe:
                    self.presend_keeps=getattr(self,'presend_keeps',0)+1
                    return Decision(None,f"{tag} kept: replan held ({hold})",True)
                k=h
        if k is h and newps is not None and iL>iT-2:
            newps=None              # re-target needs 1 cell of latency-spread margin (p90 ~ +1 cell)
        if k is h and newps is None:
            # No heading 'cancel' key: whether the server drops a buffered turn on a heading tap is unproven
            # live, and a cancel landing after T stays buffered and turns the player at the next legal cell
            # (QUALITY Q2). Measured: disabling the cancel left fixture deaths identical (jitter_ab_5).
            self.presend_keeps=getattr(self,'presend_keeps',0)+1
            return Decision(None,f"{tag} kept: no cancel key ({why}; {plan.reason[:40]})",True)
        stale=(t.pending_direction,t.pending_since,getattr(t,'_pending_cell',None),t.pending_heading)
        t.clear_pending()
        self._defer_stale=stale     # a cadence deferral restores the pre-sent key (command_deferred)
        self._presend=None
        self._intent=None
        self.presend_overrides=getattr(self,'presend_overrides',0)+1
        out=Plan(k,plan.path,plan.reason)
        if newps is not None:
            self._presend_plan=newps
            self._plan_landing=newps['turn']
        else:
            self._plan_landing=target.player
        self._note_reversal(out,now,state)
        return self._issue(out,f"{tag} overridden ({why}): {note}{plan.reason}",True)

    def control_snapshot(self):
        """telemetry for loggers (read-only, cheap): ACTUAL forecast landing / timing / pending key /
        pre-send state of the last decision (not the observed lag)."""
        t=self.timing
        if t is None:
            return {}
        lat=getattr(t,'_latency_ms',None)
        ps=self._presend
        return dict(landing=getattr(self,'_plan_landing',None),horizon=getattr(t,'last_horizon',None),
                    landing_heading=getattr(getattr(t,'last_landing_heading',None),'value',None),
                    latency_ms=lat() if lat is not None else None,delay_ms=t.delay_ms,tick_ms=t.tick_ms,
                    pending=(t.pending_direction.value,round(t.pending_since,3)) if t.pending else None,
                    presend=(ps['dir'].value,ps['turn'],ps['lead'],bool(ps.get('committed'))) if ps else None,
                    counts=dict(presends=getattr(self,'presends',0),acks=getattr(self,'presend_acks',0),
                                keeps=getattr(self,'presend_keeps',0),overrides=getattr(self,'presend_overrides',0),
                                vetoes=getattr(self,'presend_survive_veto',0),
                                survive_errors=getattr(self,'presend_survive_errors',0),
                                survive_unrated=getattr(self,'presend_survive_unrated',0),
                                last_ditch=getattr(self,'last_ditch',0),missed=getattr(self,'presend_missed',0),
                                missed_turns=getattr(self,'missed_turns',0),
                                chains=getattr(self,'chains',0),chain_vetoes=getattr(self,'chain_threat_veto',0)))

    def _issue(self,plan,reason,changed,retry=False):
        self.last_command = plan.direction
        self.moves += 1
        if self.kind=='maze':
            self.issued_here=plan.direction
            self._retry_planned=retry
        return Decision(plan,reason,changed,retry=retry)

    # ------------------------------------------------------------- Maze recovery

    def _parked(self,now):
        need=max(self.MAZE_MIN_PARK_S,2*self.period if self.period else 0.0)
        return self.player_since is not None and now-self.player_since>=need

    def _pending(self,state):
        if self.timing is not None:
            return self.timing.pending
        return self._sent_dir is not None and state.player==self._sent_cell

    def _pending_impossible(self,state,now):
        """A pending key that provably cannot be acknowledged where the player is.

        The player is parked (same cell for max(MAZE_MIN_PARK_S, 2 periods)),
        is not able to move on by itself (heading unknown or blocked at this
        cell) and the pending direction is blocked at this cell too. A
        buffered key only takes effect at a cell where it is legal, so waiting
        for the full acknowledgement timeout would only leave the player
        standing still while flames move. Handled by the normal retry path
        (one retry per cell, consumed only by a delivered command)."""
        timing=self.timing
        d=timing.pending_direction
        if d is None or not self._parked(now):
            return False
        heading=timing.heading
        if heading is not None and state.passable(state.neighbor(state.player,heading)):
            return False
        return not state.passable(state.neighbor(state.player,d))

    def _pending_lost(self,state,now):
        """v7 R-3/once: the pending key was provably DROPPED.

        The player is stopped against a wall (heading blocked) on the cell
        where the pending direction IS legal, and more than the upper latency
        bound + one tick (+ capture margin) has passed since the send: a
        delivered key would have acted on the first step after arrival
        (buffered or not). Reproduced with unbuffered input (--key-model
        once): LEFT arrived one cell early, was dropped, and the player stood
        at the wall 'waiting for acknowledgement' until caught (review
        comb_fast_k0). Handled by the normal retry path (retry budget)."""
        t=self.timing
        d=t.pending_direction
        sent=t.pending_since
        tick=t.tick_ms
        follow=getattr(t,'pipelined_key',None)
        # A promoted pipelined key (no follow-up behind it) keeps the v7 rule.
        # fresh-v8 FRESH-REQ-2: a follow-up key queued BEHIND an overdue first
        # key no longer masks the loss when it is moot here (_moot_pipelined).
        if d is None or sent is None or not tick or (t.pending_pipelined and follow is None):
            return False
        heading=t.heading
        if heading is None or state.passable(state.neighbor(state.player,heading)):
            return False
        if not state.passable(state.neighbor(state.player,d)):
            return False
        if self.player_since is None or now-self.player_since<tick/1000.0:
            return False
        # Needs measured evidence: every clean sample s proves L <= s. Bound =
        # max(delay estimate, largest clean sample) + tick + 50 ms (a stale
        # sample can only make the bound larger here). Without any clean
        # sample a legal key waits for the normal timeout (v6 rule: it may
        # still be in flight).
        samples=t.delay_samples
        if not samples:
            return False
        hi=max(t.delay_ms,max(samples))
        bound=(hi+tick)/1000.0+0.05
        if now-sent<=bound:
            return False
        return follow is None or self._moot_pipelined(state,now,follow,bound)

    def _moot_pipelined(self,state,now,follow,bound):
        """fresh-v8 FRESH-REQ-2: the pipelined follow-up cannot rescue this stop.

        It was planned from a forecast cell the wall-stopped player never
        reached. It is moot when its direction is blocked HERE (a buffered key
        only acts where legal; an unbuffered one is gone) or when it is itself
        overdue by the same measured bound (dropped too). A legal follow-up
        still in flight may act on the next step: keep waiting for it.
        Reproduced (reviewer D cycle 1): dropped DOWN, pipelined UP illegal at
        the dead-end corner -> full ack timeout while a flame walked in."""
        nd,nsent,_=follow
        moot=not state.passable(state.neighbor(state.player,nd)) or now-nsent>bound
        if moot and getattr(self.timing,'note_order_violation',None) is not None:
            # FRESH-REQ-4 evidence: the first key never acted although legal
            # here (overwritten by the follow-up in a buffered game, or lost).
            self.timing.note_order_violation(nsent)
        return moot

    def _maze_timeout(self,state,now,changed):
        """Decision for an unacknowledged turn, or None to continue normally."""
        if self.timing is not None:
            impossible=not changed and (self._pending_impossible(state,now) or self._pending_lost(state,now))
            if not impossible and not self.timing.timed_out(now):
                return None
            if changed or not (self._parked(now) or self._pending_lost(state,now)):
                return Decision(None,"Turn was not acknowledged; input stopped",stop=True)
            lost=self.timing.pending_direction
            if impossible and not self.timing.timed_out(now):
                self.early_retries+=1
        else:
            if changed or not self._pending(state) or now-self._sent_time<=self.MAZE_ACK_TIMEOUT_S:
                return None
            if not self._parked(now):
                return None
            lost=self._sent_dir
        name=getattr(lost,'value',lost)
        if self.retry_budget<=0:
            alt=self._watchdog_alt(state,lost,now) if self.STUCK_WATCHDOG else None
            if alt is not None:
                return alt
            return Decision(None,f"Turn {name} not acknowledged after {self.MAZE_RETRIES} retry; input stopped",stop=True)
        frozen=self._sent_time is not None and self.alive_time is not None and self.alive_time<self._sent_time
        calm=not (frozenset(state.enemies)-frozenset(getattr(state,'frozen_enemies',None) or ()))
        if frozen and not (self.STUCK_WATCHDOG and calm and self._watchdog_legal(state,lost)):
            return Decision(None,f"Turn {name} not acknowledged and board frozen; input stopped",stop=True)
        if frozen:
            # watchdog: with no flame that could move (none visible, or all frozen by a freeze effect) a still board
            # is no proof that the game ignores keys (live 111859 t=33.64: no flames, key dropped -> 'board frozen' stop
            # and ~4 s without movement); a legal key is re-sent once instead of a stop + recovery. A visible flame that
            # stands still (game paused) still stops, as before.
            self.watchdog_resends=getattr(self,'watchdog_resends',0)+1
        if self.timing is not None:
            self.timing.clear_pending()
        self._sent_dir=self._sent_time=self._sent_cell=None
        plan,why,fatal=self._maze_plan(state,hold=False)
        if why:
            if fatal and self.LAST_DITCH:
                # runtime: a trapped retry must not STOP either (runtime recovery = no keys >= 0.75 s
                # while a flame closes in); take the longest-surviving move like the cell-entry path.
                return self._last_ditch(state,f"retry refused: {why}")
            return Decision(plan,f"Retry refused: {why}",True,True)
        # command_sent consumes the retry only after native delivery succeeds.
        self.eval_scene,self.eval_time=self._maze_scene(state),now
        self.retries+=1
        return self._issue(plan,f"Retry after unacknowledged {name} turn: {plan.reason}",True,retry=True)

    def _watchdog_legal(self,state,direction):
        try:
            return direction is not None and state.passable(state.neighbor(state.player,direction))
        except Exception:
            return False

    def _watchdog_alt(self,state,lost,now):
        """watchdog: the planner's key was sent and re-sent at this parked cell without any movement. Try the
        planner's next-best LEGAL direction once per cell (from its last candidate list), instead of a stop."""
        if getattr(self,'_watchdog_cell',None)==state.player:
            return None
        planner=getattr(self,'maze_planner',None)
        cands=list(getattr(planner,'last_candidates',None) or [])
        names={d.value:d for d in Direction}
        best=None
        top=0.0
        for row in cands:
            try:
                top=max(top,float(row[3]) if len(row)>3 else 1.0)
            except Exception:
                pass
        for row in cands:
            try:
                d=names.get(row[0]); score=float(row[1]); alive=float(row[3]) if len(row)>3 else 1.0
            except Exception:
                continue
            if d is None or d is lost or not self._watchdog_legal(state,d):
                continue
            if best is None or (alive,score)>(best[2],best[1]):
                best=(d,score,alive)
        if best is None or best[2]<top-0.05:
            return None                   # not as survivable as the planner's own choice: keep the old stop
        self._watchdog_cell=state.player
        self.watchdog_alts=getattr(self,'watchdog_alts',0)+1
        if self.timing is not None:
            self.timing.clear_pending()
        self._sent_dir=self._sent_time=self._sent_cell=None
        nxt=state.neighbor(state.player,best[0])
        name=getattr(lost,'value',lost)
        return self._issue(Plan(best[0],(nxt,) if nxt is not None else ()),
                           f"Watchdog: {name} not acknowledged twice at {state.player}; next-best legal {best[0].value} "
                           f"(alive {best[2]:.2f})",True,retry=True)

    def _maze_plan(self,state,hold=True):
        """(plan, refusal, fatal) from the fresh state; refusal is '' when safe.

        Fatal refusals (forecast fails closed, planner trapped) stop the loop
        exactly like a decision on movement does. ``hold`` applies the
        follow-up-turn feasibility rule (``_hold_reason``) as a non-fatal
        refusal; retries skip it (the player is stopped there).

        fresh-v8 FRESH-REQ-3: every frame without a cell change takes this
        parked path (4 of 5 frames of a MOVING player), so for a player in
        motion the same reversal holds as on a cell-entry frame apply: F4
        food damper and the R-3 flee flip-flop (held only while keeping the
        heading physically survives; a lethal hold still reverses).
        Reproduced (reviewer F cycle 1, drop 0): R-3 held 'up' at t123, the
        next frame's parked re-plan sent it into a wrap-tunnel mouth that a
        flame reached through the tunnel two ticks later."""
        if self.timing is not None:
            plan,note,target=self._timed_maze_plan(state)
            if plan is None:
                return None,"no safe position inside estimated input-delay horizon",True
            self._parked_target=target      # pre-send candidate source
            why=self._hold_reason(target,plan) if hold and plan.direction is not None else ''
            if not why and hold and plan.direction is not None and self._in_motion(state):
                why=self._damp_reversal(target,plan,note) or self._flee_flipflop(plan,note)
            if why:
                self.holds+=1
                return None,f"holding heading: {why}",False
        else:
            plan=self._choose_maze(state)
        if plan.direction is None:
            return plan,plan.reason,True
        nxt=state.neighbor(state.player,plan.direction)
        if not state.passable(nxt):
            return None,f"{plan.direction.value} is blocked at {state.player}",False
        if nxt in state.hazards or nxt in state.enemy_predictions:
            return None,f"{plan.direction.value} crosses a flame threat",False
        from .maze_motion import tracked_sources
        moving=state.enemies-state.frozen_enemies-tracked_sources(state)
        if nxt in state.enemies or any(state.neighbor(nxt,d) in moving for d in Direction):
            return None,f"{plan.direction.value} is within enemy reach",False
        return plan,'',False

    def _maze_idle_think(self):
        # NOW idle-think (reviewer C2/C3): a frame that returns WITHOUT planning lends its CPU to the
        # planner's pending fixed-budget slices of the last chosen scene. No Plan, no state, no key; the
        # legacy MazePlanner has no think() (behaviour unchanged).
        think=getattr(self.maze_planner,'think',None)
        if think is not None:
            think()

    def _maze_parked(self,state,now):
        if self.alive_time is not None and now-self.alive_time>self.stale_timeout:
            return Decision(None,"Board stopped moving; input stopped",stop=True)
        if self.player_since is not None and now-self.player_since>self.MAZE_MAX_PARK_FACTOR*self.stale_timeout:
            return Decision(None,"Player parked while enemies move; input stopped",stop=True)
        dup=self._bend_repeat(state,now)
        if dup is not None:
            return dup
        scene=self._maze_scene(state)
        if scene==self.eval_scene:
            self._maze_idle_think()
            return Decision(None,"Waiting for observed movement")
        if self.eval_time is not None and now-self.eval_time<self.MAZE_REEVAL_S:
            self._maze_idle_think()
            return Decision(None,"Board changed; re-evaluation throttled")
        if self._presend is not None and self.timing is not None and self.timing.pending:
            self.eval_scene,self.eval_time=scene,now
            review=self._presend_review(state,now)
            if review is not None:
                return review
        if self._pending(state):
            self._maze_idle_think()
            return Decision(None,"Waiting for visual turn acknowledgement")
        self.eval_scene,self.eval_time=scene,now
        self._parked_target=None
        plan,why,fatal=self._maze_plan(state)
        if fatal:
            if self.LAST_DITCH:
                # runtime (rec analysis 2c): "Parked: no safe position inside estimated input-delay horizon"
                # was a STOP -> runtime recovery (no keys >= 0.75 s, fresh controller) with a flame <= 3 steps
                # away; a death followed every time (6 live cases). The cell-entry path already falls back to
                # _last_ditch (longest worst-case survival move, or keep heading); the parked path does the same.
                return self._last_ditch(state,f"parked: {why}")
            return Decision(plan,f"Parked: {why}",True,True)
        if why:
            return Decision(None,f"Parked: {why}; no input sent")
        ps_note=''
        if self.timing is not None and self._parked_target is not None and self._in_motion(state):
            plan,ps_note=self._presend_mark(state,self._parked_target,plan)
        if plan.direction==self.issued_here:
            return Decision(None,"Parked: plan unchanged; no repeated input")
        if self.timing is not None and self._in_motion(state):
            self._note_reversal(plan,now,state)     # FRESH-REQ-3: R-3/F4 see parked reversals too
        return self._issue(plan,f"Parked re-plan: {ps_note}{plan.reason}",True)

    def _in_motion(self,state):
        """Known heading whose next cell is open: the player is moving between
        cell entries (not stopped at a wall, not unknown)."""
        heading=getattr(self.timing,'heading',None)
        return heading is not None and state.passable(state.neighbor(state.player,heading))

# v14r decision recorder (arena_bot/decision_rec.py): wraps Controller._process_observation/command_sent/
# command_deferred when enabled (product UI or ARENA_REC_DIR; ARENA_REC=0 disables); otherwise a no-op.
from . import decision_rec as _decision_rec
_decision_rec.install(Controller)


def _bfs_dist(state):
    """Moves from the head to every reachable cell (body cells block, the tail cell is free)."""
    from collections import deque
    blocked=set(state.obstacles)|set(state.snake[:-1])
    head=state.snake[0]
    dist={head:0}
    q=deque([head])
    while q:
        c=q.popleft()
        for d in Direction:
            n=state.neighbor(c,d)
            if n is None or n in dist or n in blocked:
                continue
            dist[n]=dist[c]+1
            q.append(n)
    return dist
