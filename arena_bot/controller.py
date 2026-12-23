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
import math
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
    post_at: float | None = None   # v18.7 (Snake PRECISE_POST): monotonic time to post the key at (None: at once)

# v18.4: the turn in flight acted one cell off its plan, into a bar, and
# the server holds that fatal move for its ~300 ms grace. When the turn in flight is fatal from the stopped head,
# straight on is free, the key is older than the learned latency and the head has not moved for
# PENDING_ESCAPE_STILL_FRAMES frames (or the display is marked frozen), the straight key goes out once per hold; when
# the head then moves on straight, the replaced turn is forgotten and the normal path plans again. Live v18.3 215105
# and 230217 both died in such a hold while the bot waited for the turn's acknowledgement.
PENDING_HOLD_ESCAPE_V18E=True
PENDING_ESCAPE_STILL_FRAMES=2
PENDING_ESCAPE_CELL_S=1.0       # no second escape at the same head cell within this time
PENDING_ESCAPE_BACK_S=1.5       # the fired escape is followed this long for the handback
# A turn planned to land PENDING_ESCAPE_AHEAD or more cells straight ahead of the stopped head has not acted yet: the
# stop is a server stall or a display stop, not the hold of a turn that landed early (keys land at most a cell early).
# Scored sim, clean (first v18e run): both escapes outside a real hold had the turn planned 2 cells ahead; one sent
# the snake past its wall turn (seed 120, L2 wall death).
PENDING_ESCAPE_AHEAD=2
# A held move shows the head at rest where the client's glide ends: every live hold escape of v18.2-v18.3 (12 frames)
# read progress -0.09 / -0.10, the sim's holds 0.0. A display freeze stops the picture anywhere in the glide while the
# server moves on (scored sim, freeze condition, second v18e run: 6 of 16 escapes outside a hold, one followed by a
# self death): no escape unless |progress| <= PENDING_ESCAPE_REST_PG.
PENDING_ESCAPE_REST_PG=0.15
# v18.6: the core's chained key pair went out checked only by
# _flow_core_chain_ok. When the first key landed one cell late (key -> ack spikes of 260-318 ms), the chained key, sent
# ~70 ms behind it, turned into the border: straight was a wall too, so the hold escape could not help (7 live v18.4
# deaths, all at L5). With this switch the core's chained key is held (and planned after the first key's
# acknowledgement) when "the first turn one cell late, then the chained turn" ends in a wall, obstacle or the body
# (_flow_pair_late_ok); the non-core chain guards (_flow_chain_allowed: early and late landing) apply to it too; and
# _flow_chain_late_safe no longer passes a chained key just because the cell beyond the turn is a wall.
FLOW_CORE_PAIR_LATE_V18H=True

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
        self._core_early_held={}
        if kind=="flow" and self.FLOW_PLANNER=='v1':
            try:
                from .flow_planner import FlowPlanner
                self.flow_planner=FlowPlanner()
            except Exception:
                self.flow_planner=None
            if self.flow_planner is not None and self.FLOW_CORE_V17:
                # v17: the decision core rides on the planner object, so it is kept across recovery probes and the
                # recorder's round identity (one planner object = one round) is unchanged.
                try:
                    from .flow_core import CoreParams, FlowCore
                    params=CoreParams(**(self.FLOW_CORE_PARAMS or {}))
                    # read through the class: a plain function set on the class would bind to self
                    make=type(self).FLOW_CORE_FACTORY
                    self.flow_planner.core17=make(params) if make is not None else FlowCore(params)
                except Exception:
                    self.flow_planner.core17=None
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
        self._fh_ghosts=[]          # v19b FLAME_HOLD_V19B: flames kept under the label / popup
        self._fh_prev=None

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
        if self.kind=='flow' and getattr(self,'_v198_pf',None) is not None:
            self._v198_pf_sent(direction,now)
        if self.kind=='flow':
            self._v199_timed=None       # v19.9 B1 (b): any key sent supersedes the stored in-freeze escape
        if self.kind=='flow' and self.OUTSIDE_INPUT_LOG_V196:
            try:
                self._v196_keys().append((now,{'up':'u','right':'r','down':'d','left':'l'}.get(
                    getattr(direction,'value',direction),getattr(direction,'value',None))))
            except Exception:
                pass
        if self.kind=='maze' and self.script_pilot is not None:
            self.last_sent=direction        # v22: the pilot tracks the key the server holds (MazeScriptSession)
            return
        if self.kind=='maze' and self.state is not None:
            if self._retry_planned:
                self.retry_budget-=1
                self._retry_planned=False
            self.last_sent=direction
            self._sent_dir,self._sent_time,self._sent_cell=direction,now,self.state.player
            self._motion_hint(direction,now)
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
            # v18.2 (3b, 3c): the turn-now / re-sent key really went out
            fc,self._flow_fatal_cand=getattr(self,'_flow_fatal_cand',None),None
            if fc is not None and fc[0] is direction:
                self._flow_fatal_last=(direction,fc[1],now)
            fr,self._flow_first_cand=getattr(self,'_flow_first_cand',None),None
            if fr is not None and fr[0] is direction:
                self._flow_first_resend=fr
            ch,self._flow_chain=getattr(self,'_flow_chain',None),None
            planned,self._flow_planned=getattr(self,'_flow_planned',None),None
            pp,self._flow_pair_plan=getattr(self,'_flow_pair_plan',None),None
            ep,self._flow_exit_plan=getattr(self,'_flow_exit_plan',None),None
            if ch is not None and ch[0] is direction and self.timing.pending:
                self.timing.chain_sent(direction,now,planned=ch[1])
                self._flow_pair=None
                self._flow_exit_pend=None
            else:
                self.timing.command_sent(direction,self.state,now,planned=planned)
                self._flow_pair=pp if pp is not None and pp[0] is direction else None
                self._flow_exit_pend=ep if ep is not None and ep[0] is direction else None     # v18.3 (item 4)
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

    # maze v22: Script mode's exact pilot (direct/maze_exact.ScriptPilot), set by MazeScriptSession; None = vision path
    script_pilot=None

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

    # direct-v1: the state source. 'vision' (default): process(frame) as before, every
    # path unchanged. 'script': the state comes from the page's own WebSocket messages (arena_bot/direct) and
    # process_direct() answers with the same Decision type. Script mode never enters process()/_process_observation, so
    # the tracker, FlowTiming (tick/phase/lead), HUD/OCR, length belief, freeze/jump handling and the acknowledgement
    # waits are bypassed as a whole; only flow_simple.plan and the round policy (COMBO50/T10/PLAY_ON switches above)
    # are shared. Flow only; Maze script mode builds maze.MazeState (direct/maze_state.py) but does not decide yet.
    STATE_SOURCE='vision'

    def direct_controller(self):
        d=getattr(self,'_direct',None)
        if d is None:
            from .direct.flow_bot import DirectFlowController
            d=self._direct=DirectFlowController(observes_outgoing=True)
        return d

    def process_direct(self,msg,now=None,outgoing=False):
        """Script mode: one WebSocket message (dict) received at monotonic ``now``. Returns a Decision after a server
        tick (plan.direction = the key to press now, None = no key) or None for messages that need no decision."""
        now=time.monotonic() if now is None else now
        d=self.direct_controller().on_message(msg,now,outgoing=outgoing)
        if d is None:
            return None
        st=self.direct_controller().state
        self.state=st.game_state(now)
        names={'u':Direction.UP,'d':Direction.DOWN,'l':Direction.LEFT,'r':Direction.RIGHT}
        path=tuple(d.plan.path) if d.plan is not None else ()
        return Decision(Plan(names.get(d.key),path,d.reason),'script: '+d.reason,changed=d.key is not None)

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
            if self.kind=='flow':
                self._v198_lost_t=now       # v19.8 FREEZE_KEYS_V198: no post-freeze key right after a board loss
            if (self.kind=='flow' and self.PF_GATE_V199 and getattr(self,'_v199_timed',None) is not None
                    and self._flow_v2()):
                tm=self._v199_timed_due(now,None)       # v19.9 B1 (b): a board loss does not cancel the timed escape
                if tm is not None:
                    return self._flow_no_reverse(self._v199_send_timed(tm,now,False,None),self.state)
            if self.kind=='flow' and self.FLOW_BLIND and self._flow_v2() and not self._v193_no_blind():
                blind=self._flow_blind(observation,now)
                if blind is not None:
                    return self._flow_no_reverse(blind,self.state)
            if self.kind=='flow' and self.V192_FREEZE_HOLD and self._flow_v2():
                # v19.2 (deaths.md class A): a board lost within V192_FREEZE_LOSS_S of a display freeze is the
                # freeze's catch-up (the game ran on), not a game over: no suspend for V192_FREEZE_HOLD_S, so the same
                # tracker re-reads the jumped snake by body continuity (iqos_flow.JUMP_PATH_V192); a fresh probe cannot
                # order a coiled body and needs the settle time first
                fz=getattr(self,'_v192_fz_t',None)
                if fz is not None and now-fz<=self.V192_FREEZE_LOSS_S:
                    l0=getattr(self,'_v192_loss_t',None)
                    if l0 is None:
                        l0=self._v192_loss_t=now
                    if now-l0<=self.V192_FREEZE_HOLD_S:
                        self.flow_v192_freeze_holds=getattr(self,'flow_v192_freeze_holds',0)+1
                        return Decision(None,'Board lost after a display freeze; holding for the tracker ('
                                        +observation.reason+')')
            transient=observation.reason.startswith(('orphan_body_ring','snake_snap','length_drop','temporal_jump','player not found','ambiguous player'))
            if self.transient_grace and self.last_snake and transient:
                if self.uncertain_since is None:
                    self.uncertain_since=now
                if now-self.uncertain_since<=self.transient_grace:
                    return Decision(None,'Waiting for sprite transition; no input sent')
            return Decision(None,observation.reason,stop=True)
        self.uncertain_since=None
        self._v192_loss_t=None
        self._blind_frame=bool(self.kind=='maze' and self.BLIND_V19B
                               and getattr(self.tracker,'last_player_estimated',False) is True)
        if self._blind_frame:
            self.blind_frames=getattr(self,'blind_frames',0)+1
        if (self.FLOW_GAME_BOARD is not None and self._flow_v2() and state.width and state.height
                and (state.width,state.height)!=self.FLOW_GAME_BOARD):
            # v17: the IQOS CLUB intro preview (21x13/15/17, its corner ornaments read as +50 items) and the
            # dialogs after the game (21x4, 21x8): every in-game frame of v14-v16 was 21x14 (grid check). Only the
            # IQOS Snake path (FlowTiming); the local lab boards keep their own sizes.
            self.flow_offboard_frames=getattr(self,'flow_offboard_frames',0)+1
            return Decision(None,f'Board {state.width}x{state.height} is not the game board; no input sent')
        if self.kind=='flow' and self.FLOW_INTRO_GUARD and self._flow_intro(state,now):
            self.flow_intro_frames=getattr(self,'flow_intro_frames',0)+1
            return Decision(None,'Intro animation (no game HUD); no input sent')
        cfs=getattr(self,'capture_frozen_s',0.0) or 0.0
        if self.kind=='flow' and self.FLOW_FROZEN_V18A and cfs>0 and self._flow_v2():
            # v18a (C4): the capture missed its deadline and the app passed the last frame again
            state=replace(state,display_frozen=True,frozen_s=max(getattr(state,'frozen_s',0.0) or 0.0,cfs))
            self.state=state
        if (self.kind=='flow' and self.FLOW_FROZEN_V18A and getattr(state,'display_frozen',False)
                and self._flow_v2()):
            self._flow_fz_ep_s=max(getattr(self,'_flow_fz_ep_s',0.0),getattr(state,'frozen_s',0.0) or 0.0)
            self._v192_fz_t=now         # v19.2 (V192_FREEZE_HOLD): the last frozen frame
            dec=self._flow_frozen(state,now)
            self._flow_was_frozen=True
            if dec is not None:
                return self._flow_no_reverse(dec,self.state)
        elif self.kind=='flow':
            # v18.2 (1d, 1b): the display moves: the next freeze may send its own key; the held plan is void
            self._flow_fz_key_t=None
            self._flow_fz_held=None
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
            if self.FLAME_HOLD_V19B:
                state=self._flame_hold(state,now)
            self.state=state
            prev_obs=getattr(self,'_last_obs',None)
            self._last_obs=(state.player,now)
            self._player_seen_prev=getattr(self,'_player_seen_at',None)
            self._player_seen_at=now
            self._plan_landing=None
        if maze:
            self._speed_sync(now)
            if self.script_pilot is not None:
                return self.script_pilot.decide(self,state)     # v22: exact Script-mode steering (direct/maze_exact.py)
        flow_v2=self._flow_v2()
        self._flow_pg_old=None
        if flow_v2:
            state=self._flow_short_heading(state)
            self.state=state
        if flow_v2 and getattr(state,'turn_seen',False):
            state=self._flow_turn_seen_gate(state)
            self.state=state
        if flow_v2 and self.FLOW_ACK_MEMORY_V18:
            state=self._flow_ack_memory_apply(state)
            self.state=state
        if flow_v2 and self.FLOW_BODY_REBUILD_V18D:
            state=self._flow_body_rebuild(state,now)
            self.state=state
        pend0=getattr(self.timing,'_pending_dir',None) if flow_v2 else None
        if flow_v2:
            self._flow_v18a_switches()
            if self.FLOW_JUMP_V18A:
                # v18a: the first frame after a display freeze: the old phase is void (batch-2 live: keys within 1 s
                # after a freeze 28 % late); this frame's move re-anchors it without a tick sample or a grade
                if getattr(self,'_flow_was_frozen',False):
                    t=self.timing
                    if self.POSTFREEZE_RESYNC_V194:
                        self._v194_begin(state,now)     # v19.4: before the old phase is dropped (it dates the backlog)
                    if self.FREEZE_ESCAPE_V195:
                        self._v195_resume(now)          # v19.5: an in-freeze escape is the key in flight from here
                    if self.FREEZE_KEYS_V198:
                        self._v198_pf_start(state,now)  # v19.8: the post-freeze key window
                    t._arrival=t._prev_arrival=None
                    t._arrival_parts=None
                    t._planned=t._planned_k=None
                    self.flow_freeze_reanchors=getattr(self,'flow_freeze_reanchors',0)+1
                    if self.FLOW_FZ_TICK_V18D and hasattr(t,'skip_tick_samples'):
                        t.skip_tick_samples(self.FZ_TICK_SKIP_MOVES)     # v18.3 (C5): the catch-up moves
                    if (self.FLOW_POST_FREEZE_V18C and state.snake
                            and getattr(self,'_flow_fz_ep_s',0.0)>=self.POST_FREEZE_MIN_S):
                        # v18.2 (timing #4a): this catch-up frame and the next move do not give a real anchor
                        self._flow_pf_moves=self.POST_FREEZE_MOVES
                        self._flow_dw_head,self._flow_dw_since=state.snake[0],now
                        self.flow_post_freeze=getattr(self,'flow_post_freeze',0)+1
                self._flow_fz_ep_s=0.0
                self._flow_was_frozen=False
            prov=getattr(self,'_flow_prov_a0',None)
            if prov is not None:
                # v18.3 (C6b): the blind provisional phase ends here: this frame re-anchors without a tick sample
                t=self.timing                   # (any anchor since then, e.g. an assumed landing, derives from it)
                t._arrival=t._prev_arrival=None
                t._arrival_parts=None
                self._flow_prov_a0=None
            try:
                self.timing.set_board(state.width,state.height,self._flow_level(),now=now)
            except TypeError:       # timing doubles without ``now``
                self.timing.set_board(state.width,state.height,self._flow_level())
            self.timing.observe(state,now,progress=self._flow_progress())
            if getattr(self,'_v194',None) is not None:
                self._v194_after_observe(state,now)
            if getattr(self,'_v198_pf',None) is not None:
                self._v198_pf_observe(state,now)
            self._flow_after_observe(state,pend0)
        elif self.timing is not None:
            blind=maze and getattr(self,'_blind_frame',False)
            if blind:
                self.timing.no_learn=True       # v19b BLIND_V19B: an estimated player teaches no tick / latency
            try:
                self.timing.observe(state,now)
            finally:
                if blind:
                    self.timing.no_learn=False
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
            if (self.FLOW_STILL_PENDING_V18I and self.last_snake is not None and state.snake
                    and tuple(state.snake)==tuple(self.last_snake) and self._flow_still_pending(state,now)):
                # v18.7: the head is still and the key in flight was sent before it stopped: not lost (a stall)
                self.flow_still_no_timeout=getattr(self,'flow_still_no_timeout',0)+1
            else:
                self._flow_ack_timeout(state)
        elif self.timing is not None and self.timing.timed_out(now):
            return Decision(None,"Turn was not acknowledged; input stopped",stop=True)
        if flow_v2:
            return self._flow_no_reverse(self._flow_v2_decide(state,now,changed),state)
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

    FLOW_SHRINK_EXPECT_V18=True     # v18: item_taken(shrink) sets tracker.expect_shrink_until (iqos_flow D2 guard)

    def _flow_items_update(self,state,now):
        """Items seen this frame (cell -> kind); pickups feed the timing model. {} when disabled."""
        if not self.FLOW_ITEMS:
            return {}
        det=getattr(self.tracker,'last_detection',None)
        items={tuple(c):k for c,k in (getattr(det,'items',()) or ())}
        from .flow_items import ItemTracker,EFFECT_S,speed_effect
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
        if self.COMBO50_V196 or self.T10_SURVIVE_V196 or self.OUTSIDE_INPUT_LOG_V196:
            self._v196_update(state,items,now,it)
        self._flow_picked=tuple(picked)
        self._flow_len_picked=tuple(picked)     # the score update consumes _flow_picked; the length estimate reads this
        if self.FLOW_SHRINK_EXPECT_V18 and 'shrink' in picked:
            # v18 (D2 link): a scissors pickup tells the recogniser that the coming length drop is real
            trk=self.tracker
            if hasattr(trk,'expect_shrink_until'):
                from .iqos_flow import SHRINK_PICKUP_S
                trk.expect_shrink_until=max(getattr(trk,'expect_shrink_until',-1e9),now+SHRINK_PICKUP_S)
        late=getattr(it,'late_pick_t',None) or {}
        for kind in picked:
            if kind=='speed':
                factor,dur=speed_effect()
                at=late.pop('speed',None)
                if at is not None:
                    # v18.7 (flow_items.LATE_TAKEN_V18I): confirmed when the lagging drawn head entered the cell;
                    # the boost runs from the vanish frame and the anchor is left as it is
                    self.flow_speed_late=getattr(self,'flow_speed_late',0)+1
                    self.timing.expect_speed(factor,now,dur,head_on_item=None,picked_at=at)
                    continue
                # v18.2 lightning: is the drawn head already in the item cell (the anchor is then the pickup's move)?
                cell=next((c for tt,k,c in reversed(getattr(it,'taken',()) or ()) if k=='speed'),None)
                on=(state.snake[0]==tuple(cell)) if (cell is not None and state.snake) else None
                self.timing.expect_speed(factor,now,dur,head_on_item=on)
            elif kind=='freeze':
                at=late.pop('freeze',None)      # v18.7: a late-confirmed freeze runs from its vanish frame
                self.timing.expect_freeze(now if at is None else at,EFFECT_S['freeze'])
        late.clear()
        from .flow_items import planning_items
        items=planning_items(state,items,it,now)
        self.flow_items_seen=items
        return items

    def _flow_plan_state(self,state,items,now,blind=False):
        if not self.FLOW_ITEMS:
            return state
        from .flow_items import planning_state
        t=self.timing
        tick=(t.tick_ms or 0.0)/1000.0 if t is not None and getattr(t,'tick_ms',None) else None
        st=planning_state(state,items,getattr(self,'flow_item_tracker',None),now,wrap_ok=self.FLOW_HELMET_WRAP,
                          tick_s=tick)
        if self.FLOW_PLAN_SPEED_V18C and items and self._flow_speed_any_level():
            # v18.2: the core routes into the lightning at every level: the forecast must not see it as a wall (it
            # returned None a few cells before the pickup and sent the fatal-cell turn early)
            cells=frozenset(c for c,k in items.items() if k=='speed')&frozenset(st.obstacles)
            if cells:
                st=replace(st,obstacles=frozenset(st.obstacles)-cells)
        if self.FLOW_TAIL_GHOST:
            st=self._flow_drop_tail_ghost(st,items,now)
        if self.FLOW_TAIL_GHOST_V16:
            st=self._flow_drop_ghosts_v16(st,items,now,blind)
        return st

    # v16: the v14 check above never fired live: the phantom is not a classified item. On 64-79 % of the v8-v15
    # planning frames the cell the tail had just left was an obstacle: the recogniser's body continuity keeps the
    # cells of the previous body that the rebuilt one left (continuity_union), and a fading tail sprite reads as an
    # unknown one. The planner then saw a wall behind the tail (live v15 121629 at 233.5 s: "no move keeps the tail
    # reachable", down into a dead end). An obstacle cell is dropped from the plan state when it is (a) one of the
    # tail cells the previous body vacated (as many as the head advanced, plus one; only when the body is not
    # shorter than before, so a truncated body keeps its lost cells), or (b) next to the tail end
    # and seen for less than TAIL_GHOST_S. Barrier cells of the level and classified items are never dropped.
    FLOW_TAIL_GHOST_V16=True
    GHOST_PREV_MAX_S=0.6            # the previous body is used only this long after it was seen
    BARRIER_MEMORY_S=90.0

    @staticmethod
    def _flow_ghosts(obstacles,snake,prev_snake,first_seen,now,protected,max_age=0.35):
        """Obstacle cells that are the tail's phantom (see FLOW_TAIL_GHOST_V16)."""
        if not snake or not obstacles:
            return set()
        body=set(snake)
        out=set()
        keep=set(protected)
        if prev_snake and len(snake)<len(prev_snake):
            keep|=set(prev_snake)-body
        if prev_snake and len(prev_snake)>=2 and len(snake)>=len(prev_snake):
            # a shorter body (truncated by the recogniser, or the scissors) keeps the cells it lost
            k=snake.index(prev_snake[0]) if prev_snake[0] in body else 1
            k=max(1,min(k,4))
            out|={c for c in prev_snake[-(k+1):] if c not in body}
        if len(snake)>=2:
            tx,ty=snake[-1]
            for c in obstacles:
                if abs(c[0]-tx)+abs(c[1]-ty)==1:
                    t0=first_seen.get(c) if first_seen is not None else None
                    if t0 is None or now-t0<max_age:
                        out.add(c)
        return (out&set(obstacles))-keep

    def _flow_ghost_protected(self,items,now):
        det=getattr(self.tracker,'last_detection',None)
        bars=getattr(self,'_flow_bar_seen',None)
        if bars is None:
            bars=self._flow_bar_seen={}
        for c in (getattr(det,'barriers',()) or ()):
            bars[tuple(c)]=now
        for c,k in (getattr(det,'items',()) or ()):
            if k=='barrier':
                bars[tuple(c)]=now
        prot={c for c,t in bars.items() if now-t<=self.BARRIER_MEMORY_S}
        prot|={tuple(c) for c,k in (getattr(det,'items',()) or ()) if k!='unknown'}
        prot|={c for c,k in (items or {}).items() if k!='unknown'}
        return prot

    def _flow_drop_ghosts_v16(self,st,items,now,blind=False):
        if not st.snake:
            return st
        if blind:
            ghosts=set(getattr(self,'_flow_ghost_cells',()) or ())&set(st.obstacles)
            ghosts-=set(st.snake)
        else:
            snake=tuple(st.snake)
            cur=getattr(self,'_flow_ghost_cur',None)
            if cur is None or cur[0]!=snake:
                self._flow_ghost_prev=cur
                self._flow_ghost_cur=(snake,now)
            prev=getattr(self,'_flow_ghost_prev',None)
            prev_snake=prev[0] if prev is not None and now-prev[1]<=self.GHOST_PREV_MAX_S else None
            fs=getattr(self,'_flow_obst_first',None)
            if fs is None:
                fs=self._flow_obst_first={}
            obst=set(st.obstacles)
            for c in list(fs):
                if c not in obst:
                    del fs[c]
            for c in obst:
                fs.setdefault(c,now)
            seen=dict(fs)
            tr=getattr(self,'flow_item_tracker',None)
            for c,v in (getattr(tr,'first_seen',None) or {}).items():
                if c in seen and isinstance(v,tuple) and len(v)>1 and v[1] is not None:
                    seen[c]=min(seen[c],v[1])       # the item tracker saw the sprite earlier
            ghosts=self._flow_ghosts(obst,snake,prev_snake,seen,now,self._flow_ghost_protected(items,now),
                                     self.TAIL_GHOST_S)
            self._flow_ghost_cells=frozenset(ghosts)
        if not ghosts:
            return st
        self.flow_ghosts_dropped=getattr(self,'flow_ghosts_dropped',0)+len(ghosts)
        from dataclasses import replace as _r
        return _r(st,obstacles=frozenset(st.obstacles)-ghosts)

    # v14: live v12: in 25 % of planner frames an "unknown" sprite sat on the cell the tail had just left (the tail
    # tween), and the planner treated it as an obstacle (145 of 420 tail-chase / max-space frames; 092231 at 175 s:
    # "no move keeps the tail reachable" on an open board). An unknown sprite next to the tail end, seen for less than
    # TAIL_GHOST_S, is not an obstacle.
    FLOW_TAIL_GHOST=True
    TAIL_GHOST_S=0.35

    def _flow_drop_tail_ghost(self,st,items,now):
        if not st.snake or len(st.snake)<2 or not items:
            return st
        tx,ty=st.snake[-1]
        tr=getattr(self,'flow_item_tracker',None)
        ghosts=set()
        for c,k in items.items():
            if k!='unknown' or c not in st.obstacles or abs(c[0]-tx)+abs(c[1]-ty)!=1:
                continue
            first=tr.first_seen.get(c) if tr is not None else None
            if first is None or now-first[1]<self.TAIL_GHOST_S:
                ghosts.add(c)
        if not ghosts:
            return st
        from dataclasses import replace as _r
        return _r(st,obstacles=frozenset(st.obstacles)-ghosts)

    FLOW_HELMET_WRAP=True

    def _flow_v2(self):
        return self.kind=='flow' and self.timing is not None and hasattr(self.timing,'prepare')

    def _flow_progress(self):
        det=getattr(self.tracker,'last_detection',None)
        try:
            if getattr(self,'_flow_pg_old',None) is not None:
                return self._flow_pg_old
            return float(det.progress) if det is not None else None
        except Exception:
            return None

    # v17: perception marks ``turn_seen`` when the head sprite has left its cell's line sideways (iqos_flow
    # TURN_SEEN_V17). Only our own keys turn the snake, so the mark is kept only when the outstanding key (or the
    # chained one) is that direction; otherwise (sprite jitter: 2.5 % of straight-run shots reach 0.2 cell) the
    # state goes back to the neck -> head heading and the progress along it.
    FLOW_TURN_SEEN=True
    FLOW_GAME_BOARD=(21,14)
    # v18 switches
    FLOW_TS_GATE_V18=True       # keep turn_seen in the corner cell after our own turn was acknowledged there
    FLOW_KEY_SANITY_V18=True    # no key equal to / opposite of the heading the head has really moved in
    FLOW_WALL_LAST_KEY_V18=True # facing a fatal straight cell with no safe plan: still send the best turn
    FLOW_SHORT_HEADING_V18=True # length <= 2: heading from the head's own movement, not neck -> head
    FLOW_ACK_MEMORY_V18=True    # A1: on every ack (turn seen, moved, timeout) keep its heading until the head leaves the cell
    FLOW_STALE_KEY_V18=True     # A2: no key equal to the on-screen heading / the key in flight; drop a reversed pending key
    FLOW_ACK_VISIBLE_V18=True   # A9: no ack timeout while the turn is visible on screen: it is the ack
    FLOW_LEVEL_START_V18=True   # A10: at length <= 2 no key until the head has been seen moving
    FLOW_CHAIN_SPEED_V18=True   # A8: chains allowed while lightning is active
    FLOW_FATAL_NO_WAIT_V18=True # B1/B2: straight fatal: no ack / still-head wait, no suspend; send the best free turn
    # v18a: FlowTiming switches set on the controller's timing object
    FLOW_LAT_BAYES_V18A=True    # latency = posterior of a censored landing model (the band learner tracked the aim)
    FLOW_LEAD_AIM_V18A=True     # A5: aim on the lead (157 ms open, T-10 fatal straight, 140 early-fatal)
    FLOW_LAT_FIRST_KEY_V18A=True  # A4: the latency learns from the first key of each turn only
    FLOW_LAND_PATH_V18A=True    # A6: grade only landings on the head path
    FLOW_TICK_STRAIGHT_V18A=True  # A7: tick from straight one-cell moves; phase reset on a stall
    FLOW_TICK_GUARD_V18A=True   # A7: no tick jump without a speed/level event; tick in [100, 205] ms
    FLOW_JUMP_V18A=True         # C2 consumer: a state.jumped frame re-anchors the phase, gives no sample or grade
    _V18A_TIMING={'FLOW_LAT_BAYES_V18A':'LAT_BAYES_V18','FLOW_LEAD_AIM_V18A':'LEAD_AIM_V18',
                  'FLOW_LAT_FIRST_KEY_V18A':'LAT_FIRST_KEY_V18','FLOW_LAND_PATH_V18A':'LAND_PATH_V18',
                  'FLOW_TICK_STRAIGHT_V18A':'TICK_STRAIGHT_V18','FLOW_JUMP_V18A':'JUMP_V18',
                  'FLOW_TICK_GUARD_V18A':'TICK_GUARD_V18',
                  # v18.1 timing follow-ups (flow_timing T1-T4)
                  'FLOW_TICK_LEARN_V18B':'TICK_LEARN_V18B','FLOW_TICK_SEED_V18B':'TICK_SEED_V18B',
                  'FLOW_BAYES_V18B':'BAYES_V18B','FLOW_LEAD_FIXED_V18B':'LEAD_FIXED_V18B',
                  'FLOW_START_SEED_V18B':'START_SEED_V18B',
                  # v18.2 (A) timing follow-ups
                  'FLOW_CHAIN_ACK_V18C':'CHAIN_ACK_V18C','FLOW_LEAD_MIN_V18C':'LEAD_MIN_V18C',
                  'FLOW_TICK_TABLE_V18C':'TICK_TABLE_V18C','FLOW_BAYES_PRIOR_V18C':'BAYES_PRIOR_V18C',
                  # v18.2 (A) lightning timing (flow_timing SPEED_*_V18C; follow-up after part B)
                  'FLOW_SPEED_ANCHOR_V18C':'SPEED_ANCHOR_V18C','FLOW_SPEED_GLIDE_V18C':'SPEED_GLIDE_V18C',
                  'FLOW_SPEED_EXPIRY_V18C':'SPEED_EXPIRY_V18C','FLOW_SPEED_LEAD_V18C':'SPEED_LEAD_V18C',
                  'FLOW_SPEED_GRADE_V18C':'SPEED_GRADE_V18C',
                  # v18.3 (A): C5 tick guards, the 30 ms-loop chain gap (flow_timing *_V18D)
                  'FLOW_FZ_TICK_V18D':'FZ_TICK_V18D','FLOW_CHAIN_MIN_GAP_V18D':'CHAIN_MIN_GAP_V18D','FLOW_TICK_FLOOR_V18D':'TICK_FLOOR_V18D',
                  # v18.3 integration: the measured per-cell jitter for flow_core's lightning gate (timing_dict)
                  'FLOW_CELL_JITTER_V18D':'CELL_JITTER_V18D',
                  # v18.7 landing precision
                  'FLOW_PHASE_FIT_V18I':'PHASE_FIT_V18I','FLOW_PRECISE_POST_V18I':'PRECISE_POST_V18I',
                  'FLOW_LEAD_LEVEL_V18I':'LEAD_LEVEL_V18I',
                  # v19.6 lightning end from the drawn cell interval (flow_timing SPEED_DETECT_V196)
                  'SPEED_END_DETECT_V196':'SPEED_DETECT_V196',
                  # v19.8 lightning end held while the drawn cells are still fast (flow_timing SPEED_HOLD_V198)
                  'SPEED_END_HOLD_V198':'SPEED_HOLD_V198'}
    # v19.6:
    # the boost ends when a drawn cell interval shows the level's slow tick again (from 4.3 s after the pickup), else
    # at flow_items.SPEED_EFFECT_V196_S (5.05 s; flow_items.SPEED_END_V196)
    SPEED_END_DETECT_V196=True
    # v19.8: at the timer's end the boost is held while the last two
    # drawn cell intervals are still fast (flow_timing.SPEED_HOLD_V198, at most 1.0 s past the timer)
    SPEED_END_HOLD_V198=False      # off: sim 100-149 40/50 on vs 45/50 off (early landings at the boost end 5 -> 92); 0.4 s cap 40/50
    # v18.2 lightning (x1.43 for 5.5 s): the move into the item cell still takes the old tick; the drawn glide follows
    # the client's lagging measuredInterval; the revert is timed from the pickup's arrival; keys keep their ms lead
    FLOW_SPEED_ANCHOR_V18C=True
    FLOW_SPEED_GLIDE_V18C=True
    FLOW_SPEED_EXPIRY_V18C=True
    # v18.3 (item 5): OFF. Truth harness: on,
    # boosted landings 0.5-1.5 s after a pickup were 5.1 % early (off 2.7 %), 1.5-5.5 s 1.5 % (off 0.8 %); deaths within
    # 5.5 s of a lightning 10 against 5, L2+ deaths 0.064 against 0.048/min. The higher lead_min sends keys whose lead
    # tops latency + T (the seed-131 suspicion).
    FLOW_SPEED_LEAD_V18C=False
    FLOW_SPEED_GRADE_V18C=True      # landings in the first 8 ticks after a pickup / expiry: not graded (glide distorted)
    FLOW_CHAIN_ACK_V18C=True        # timing #1: a promoted chained key waits L + 3 T for its ack (and for the overdue re-send)
    # timing #3: lead_min 145 ms (was 125). OFF: in the scored sim it raised deaths (noisy 18 -> 26 L2+ deaths, clean 19 -> 22)
    # and cost meals (18.9 -> 18.4/min) and triples; live timing.md section 4 expected late 6.0 -> 4.2 % (judge live first)
    FLOW_LEAD_MIN_V18C=False
    FLOW_TICK_TABLE_V18C=True       # timing #5: measured tick table, +-3 % seeds, only a steady-sample median saved
    FLOW_BAYES_PRIOR_V18C=True      # timing #6: latency prior mean fixed at 105 ms, the saved latency not loaded
    FLOW_START_SEED_V18B=True       # follow-up 7: level start keeps the seed tick (routing.md M3, live 195618)
    FLOW_TICK_LEARN_V18B=True       # T1: tick samples from every move, WINDOW 15 (timing.md section 5)
    FLOW_TICK_SEED_V18B=True        # T2: no lightning tick saved; level change = tick event; seeds sanitised
    FLOW_BAYES_V18B=True            # T3: Bayes scale 25 ms, cap 300 ms, lead_min >= L + 15 (timing.md section 6)
    FLOW_LEAD_FIXED_V18B=True       # T4: open aim a fixed 180 ms lead (timing.md section 4)

    def _flow_v18a_switches(self):
        t=self.timing
        for mine,theirs in self._V18A_TIMING.items():
            v=bool(getattr(self,mine))
            if hasattr(type(t),theirs) and t.__dict__.get(theirs)!=v:
                setattr(t,theirs,v)
        arr=getattr(t,'_arr_samples',None)
        if arr is not None and hasattr(type(t),'TICK_LEARN_V18B'):
            # v18.1 T1: the tick window follows the switch (the deque was made before the switch was set)
            from collections import deque
            from .flow_timing import WINDOW_V18B
            n=WINDOW_V18B if t.TICK_LEARN_V18B else t.WINDOW
            if arr.maxlen!=n:
                t._arr_samples=deque(arr,maxlen=n)

    def _flow_turn_seen_gate(self,state):
        self._flow_pg_old=None
        t=self.timing
        want={getattr(t,'_pending_dir',None)}
        ch=getattr(t,'_chain',None)
        if ch is not None:
            want.add(ch[0])
        if self.FLOW_TURN_SEEN and state.direction in want:
            self.flow_turn_seen=getattr(self,'flow_turn_seen',0)+1
            if state.snake:
                self._flow_ts_kept=(state.direction,state.snake[0])
            return state
        # v18: the frame after the acknowledgement still shows the sprite off the line in the same corner cell
        # (about 0.375 tick). The pending key is cleared by then, so the old rule restored the heading from before
        # the turn: the controller planned one turn stale and sent a key equal to (or the reverse of) the real
        # heading. Keep the mark while the head is still in the cell where our own turn was seen.
        kept=getattr(self,'_flow_ts_kept',None)
        if (self.FLOW_TURN_SEEN and self.FLOW_TS_GATE_V18 and kept is not None and state.snake
                and kept==(state.direction,state.snake[0])):
            self.flow_turn_seen_held=getattr(self,'flow_turn_seen_held',0)+1
            return state
        from .timing import _step_direction
        old=_step_direction(state,state.snake[1],state.snake[0]) if len(state.snake)>1 else None
        if old is None:
            return replace(state,turn_seen=False)
        det=getattr(self.tracker,'last_detection',None)
        try:
            hx,hy=state.snake[0]
            self._flow_pg_old=float((det.head.u-hx)*old.delta[0]+(det.head.v-hy)*old.delta[1])
        except Exception:
            self._flow_pg_old=None
        self.flow_turn_seen_dropped=getattr(self,'flow_turn_seen_dropped',0)+1
        return replace(state,turn_seen=False,direction=old)

    def _flow_ack_memory_apply(self,state):
        """v18 (A1): after an acknowledged turn, keep its heading while the head is still in the cell where the ack
        came (any frame, turn_seen or not). Live v17: 213 stale keys (duplicates / reversals of the real heading)
        came from frames in the turn cell whose heading fell back to the neck axis."""
        mem=getattr(self,'_flow_ack_mem',None)
        if mem is None or not state.snake:
            return state
        if state.snake[0]!=mem[1]:
            self._flow_ack_mem=None
            return state
        if state.direction==mem[0] or state.direction==mem[0].opposite:
            return state
        self.flow_ack_mem_held=getattr(self,'flow_ack_mem_held',0)+1
        self._flow_ts_kept=mem
        return replace(state,direction=mem[0])

    def _flow_after_observe(self,state,pend0):
        t=self.timing
        if not state.snake:
            return
        self._flow_pending_escape_back(state,getattr(self,'_now',None) or 0.0)     # v18.4
        pend=getattr(t,'_pending_dir',None)
        if self.FLOW_ACK_MEMORY_V18 and pend0 is not None and pend is None and state.direction==pend0:
            self._flow_ack_mem=(pend0,state.snake[0])
            self._flow_ts_kept=self._flow_ack_mem
        if (self.FLOW_STALE_KEY_V18 and pend is not None and state.direction is not None
                and pend==state.direction.opposite and len(state.snake)>1):
            # v18 (A2): a reversal can never act (the client drops it): forget it now instead of waiting for the ack
            self._flow_note_chain_flight()
            t.note_lost()
            self.flow_reverse_pending_dropped=getattr(self,'flow_reverse_pending_dropped',0)+1
        mv=getattr(self,'_flow_ls_head',None)
        if mv is not None and mv!=state.snake[0]:
            if abs(mv[0]-state.snake[0][0])+abs(mv[1]-state.snake[0][1])==1:
                self._flow_seen_move=True
            elif len(state.snake)<=2:
                self._flow_seen_move=False         # a jump at length <= 2: a new level / round
        if len(state.snake)<=2 and getattr(self,'_flow_ls_len',99)>2:
            self._flow_seen_move=False
        self._flow_ls_head=state.snake[0]
        self._flow_ls_len=len(state.snake)

    # v18a (B3): live v17 160944: the first key of a chained pair landed late, its ack timed out and note_lost forgot
    # the chained key, which the game still sent and which turned the snake; the off-route re-plan then sent the
    # reverse of it (dropped by the game) and waited for its ack into the wall. A chained key given up with its
    # first key (or a promoted chained key that times out) stays "in flight" for L + 2 ticks: no new key until the
    # snake shows it or the time is over (unless the straight cell is fatal), and never its reverse.
    FLOW_CHAIN_FLIGHT_V18A=True
    # v18 (integration, sim: 7 of 46 L2+ deaths of v18-final ended in "a chained key is still in flight" at a wall or
    # bar): when the chained turn in flight is fatal from the head's cell, send the straight key once per cell (the
    # game's hold takes it; the stale-key / key-sanity rules do not block it)
    FLOW_CHAIN_ESCAPE_V18=True
    _HOLD_ESCAPE='Hold escape · '

    def _flow_note_chain_flight(self):
        if not self.FLOW_CHAIN_FLIGHT_V18A:
            return
        t=self.timing
        now=getattr(self,'_now',None) or 0.0
        ch=getattr(t,'_chain',None)
        if ch is not None:
            self._flow_chain_flight=(ch[0],now)
        elif getattr(t,'_landing_chained',False) and getattr(t,'_pending_dir',None) is not None:
            self._flow_chain_flight=(t._pending_dir,now)

    def _flow_chain_in_flight(self,state,now):
        cf=getattr(self,'_flow_chain_flight',None)
        if cf is None or not self.FLOW_CHAIN_FLIGHT_V18A:
            return None
        t=self.timing
        T=(t.tick_ms or 190.0)/1000.0
        if state.direction==cf[0] or now-cf[1]>t.latency_ms/1000.0+2.0*T:
            self._flow_chain_flight=None
            return None
        return cf[0]

    def _flow_pending_escape(self,state,now,changed,frozen):
        """v18.4 (PENDING_HOLD_ESCAPE_V18E): the straight key while the server holds the fatal move of the turn in
        flight, or None. ``frozen``: the display is marked frozen (the head is already still on 2+ frames)."""
        if not PENDING_HOLD_ESCAPE_V18E:
            return None
        t=self.timing
        if (t is None or not getattr(t,'pending',False) or state is None or not state.snake
                or state.direction is None):
            self._flow_pe_still=None
            return None
        pd=t.pending_direction
        if pd is None or pd in (state.direction,state.direction.opposite):
            return None
        head=state.snake[0]
        ts=getattr(t,'_pending_time',None)
        pp=getattr(self,'_flow_pe_plan',None)
        if pp is None or pp[0]!=(pd,ts):
            # the key's planned landing cell, kept: the timing forgets it once it sees a stall (flow_timing
            # _stall_begin), which a held move also looks like
            pp=self._flow_pe_plan=((pd,ts),getattr(t,'_planned',None))
        pg=self._flow_progress()
        key=(head,pg)
        prev=getattr(self,'_flow_pe_still',None)
        n=prev[1]+1 if prev is not None and prev[0]==key else 1
        self._flow_pe_still=(key,n)
        if not frozen and n<PENDING_ESCAPE_STILL_FRAMES:
            return None
        if pg is None or abs(pg)>PENDING_ESCAPE_REST_PG:
            return None                 # stopped mid-glide: a display freeze, not a held move
        if hasattr(t,'frozen') and t.frozen(now):
            return None                 # a snowflake stops the snake, not a held move
        if self._flow_level_over(now):
            return None                 # the level clock ran out: the snake stops for the next level
        if self._flow_free_turn(state,pd) or self._flow_straight_fatal(state):
            return None
        if ts is None or now-ts<max(0.0,(t.latency_ms or 0.0)/1000.0):
            return None                 # the key may not have reached the server yet
        if self.FLOW_CHAIN_MIN_GAP_V18D:
            from .flow_timing import CHAIN_MIN_GAP_S
            ch=getattr(t,'_chain',None)
            last=max(ts,ch[1]) if ch is not None else ts
            if now-last<CHAIN_MIN_GAP_S:
                return None             # the last key's hold is not cut short (as chain_ready)
        pl=getattr(t,'_planned',None) or pp[1]
        if pl is not None:
            c=head
            for k in range(1,max(state.width,state.height)+1):
                c=state.neighbor(c,state.direction)
                if c is None:
                    break
                if c==pl:
                    if k>=PENDING_ESCAPE_AHEAD:
                        return None     # the turn is planned further on: it has not acted here
                    break
        mark=getattr(self,'_flow_pe_mark',None)
        if mark is not None and (mark[1]==(pd,ts) or (mark[0]==head and now-mark[2]<PENDING_ESCAPE_CELL_S)):
            return None                 # once per hold: one straight key per key in flight and per cell
        self._flow_pe_mark=(head,(pd,ts),now)
        self._flow_pe_fired=(pd,head,state.direction,now)
        self._flow_escape_hold(now)     # no chained key behind the replaced turn
        self.flow_pending_escapes=getattr(self,'flow_pending_escapes',0)+1
        why=self._HOLD_ESCAPE+'the turn in flight is fatal at the stopped head: keep straight'
        return self._issue(Plan(state.direction,(state.neighbor(head,state.direction),),why),why,changed,
                           retry=True)  # retry: dispatch sends a key equal to the drawn heading

    def _flow_pending_escape_back(self,state,now):
        """v18.4: after a pending-turn hold escape the head moved on straight: the server took the straight key in
        place of the turn, so the turn is no longer in flight (forgotten as lost) and the normal path plans again."""
        f=getattr(self,'_flow_pe_fired',None)
        if f is None or not state.snake:
            return
        pd,cell,hd,t0=f
        if state.snake[0]==cell:
            if now-t0>PENDING_ESCAPE_BACK_S:
                self._flow_pe_fired=None
            return
        self._flow_pe_fired=None
        t=self.timing
        c=cell;on_line=False
        for _ in range(3):
            c=state.neighbor(c,hd)
            if c is None:
                break
            if c==state.snake[0]:
                on_line=True
                break
        if on_line and state.direction==hd and getattr(t,'_pending_dir',None) is pd:
            t.note_lost()
            self._flow_chain_flight=None
            self.flow_pending_escape_backs=getattr(self,'flow_pending_escape_backs',0)+1

    def _flow_ack_timeout(self,state):
        if self.FLOW_ACK_VISIBLE_V18 and self._flow_turn_visible(state):
            # v18 (A9): the turn is on screen (live v17: 12 of 13 timeouts came after the turn was visible)
            pd=self.timing._pending_dir
            self.timing.clear_pending()
            self.timing.acknowledged+=1
            self.timing._planned=self.timing._planned_k=None
            self._flow_ack_mem=(pd,state.snake[0])
            self.flow_visible_acks=getattr(self,'flow_visible_acks',0)+1
        elif self.FLOW_UTURN_LOST_V18C and self._flow_pair_done(state):
            # v18.2 (5): the chained turn of the pair is the drawn heading: both turns landed (a U-turn's first key is
            # often never drawn), so this is no lost turn and no chained key is in flight
            t=self.timing
            t.clear_pending()
            t.acknowledged+=1
            t._chain=None
            if hasattr(t,'_chained_planned'):
                t._chained_planned=None
            t._planned=t._planned_k=None
            self._flow_ack_mem=(state.direction,state.snake[0])
            self.flow_pair_acks=getattr(self,'flow_pair_acks',0)+1
        else:
            # The snake keeps moving: stopping input here is what drove it into walls in v1.
            self._flow_note_chain_flight()
            self.timing.note_lost()
            self.flow_lost_turns=getattr(self,'flow_lost_turns',0)+1

    def _flow_pair_done(self,state):
        """v18.2 (5): the first key of a pair timed out while the drawn heading is the chained key's (a turn of its
        own, not the first key's direction nor its reverse)."""
        t=self.timing
        d1=getattr(t,'_pending_dir',None);ch=getattr(t,'_chain',None)
        d2=ch[0] if ch is not None else None
        return bool(d1 is not None and d2 is not None and state.snake and state.direction==d2
                    and d2 not in (d1,d1.opposite))

    def _flow_turn_visible(self,state):
        t=self.timing
        pd=getattr(t,'_pending_dir',None)
        if pd is None or not state.snake:
            return False
        if state.direction==pd and (getattr(state,'turn_seen',False) or len(state.snake)<2
                                    or state.neighbor(state.snake[1],pd)==state.snake[0]):
            return True
        det=getattr(self.tracker,'last_detection',None)
        return bool(det is not None and getattr(det,'direction',None)==pd and getattr(state,'turn_seen',False))

    # v18.1 (C1 3a): the fatal-cell tests read the planning view of the state: harmless items (+10/+50, triple,
    # helmet, scissors) are not walls, and walls wrap while the helmet is safe. Live v18 193508 and 202034: a +50 and a
    # scissors cell read as fatal sent a frozen-display escape into the top / left wall (5 of 20 escapes were items).
    FLOW_FATAL_PLAN_V18B=True

    def _flow_fatal_view(self,state):
        if not (self.FLOW_FATAL_PLAN_V18B and self.FLOW_ITEMS) or state is None:
            return state
        items=getattr(self,'flow_items_seen',None) or {}
        try:
            from .flow_items import planning_state
            t=self.timing
            tick=(t.tick_ms or 0.0)/1000.0 if t is not None and getattr(t,'tick_ms',None) else None
            view=planning_state(state,items,getattr(self,'flow_item_tracker',None),getattr(self,'_now',None) or 0.0,
                                wrap_ok=self.FLOW_HELMET_WRAP,tick_s=tick)
        except Exception:
            return state
        if self.FLOW_FATAL_ITEMS_V18C and items:
            # v18.2: the lightning does not kill (the game removes it on the pickup): for the fatal-cell tests it is free
            # also where the planner avoids it by policy (above level 2 in flow_items.harmless_kinds, while part B's core
            # takes it at every level: sim 174/106/197 turned one cell early, into a bar). The snowflake stays a wall.
            cells=frozenset(c for c,k in items.items() if k=='speed')&frozenset(view.obstacles)
            if cells:
                view=replace(view,obstacles=frozenset(view.obstacles)-cells)
        return view

    def _flow_speed_any_level(self):
        """v18.2: the core takes the lightning at every level (part B's flow_core.SPEED_ANY_LEVEL_V18C; absent: False)."""
        try:
            from . import flow_core as _fc
        except Exception:
            return False
        return bool(getattr(_fc,'SPEED_ANY_LEVEL_V18C',False))

    def _flow_straight_fatal(self,state,cells=1):
        """v18: one of the next ``cells`` cells straight ahead of the drawn head is a wall, bar or body cell."""
        if not state.snake or state.direction is None:
            return False
        state=self._flow_fatal_view(state)
        c=state.snake[0];body=set(state.snake[:-1])
        for _ in range(cells):
            c=state.neighbor(c,state.direction)
            if c is None or c in state.obstacles or c in body:
                return True
        return False

    def _flow_free_turn(self,state,d):
        if d is None or state.direction is None or d==state.direction.opposite:
            return False
        state=self._flow_fatal_view(state)
        c=state.neighbor(state.snake[0],d)
        return c is not None and c not in state.obstacles and c not in state.snake[:-1]

    FLOW_FATAL_SANITY_V18B=True     # v18.1 follow-up 4: stale-key check on the fatal no-wait key

    def _flow_fatal_turn(self,state,changed,why,allow_pending=False):
        """v18 (B1/B2): send the roomiest free turn now; None when there is none or it is already in flight
        (``allow_pending``, v18.1: the key in flight is overdue, so the same direction goes out again)."""
        last=self._flow_last_turn(state)
        t=self.timing
        if last is None or (last==getattr(t,'_pending_dir',None) and not allow_pending):
            return None
        if self.FLOW_FATAL_SANITY_V18B and state.snake:
            # v18.1 follow-up 4 (timing.md section 7): our own turn was seen in this cell, so the snake really heads
            # kept[0]; a key equal to it or its reverse is dropped by the client (7 of 22 live fatal keys). The
            # drawn straight cell is stale then: no key, the next frame plans from the real heading.
            kept=getattr(self,'_flow_ts_kept',None)
            if (kept is not None and kept[1]==state.snake[0] and kept[0]!=state.direction
                    and last in (kept[0],kept[0].opposite)):
                self.flow_fatal_sanity_blocked=getattr(self,'flow_fatal_sanity_blocked',0)+1
                return None
        held=self._flow_fatal_repeat(state,last,why,changed)
        if held is not None:
            return held
        self.flow_fatal_no_wait=getattr(self,'flow_fatal_no_wait',0)+1
        return self._issue(Plan(last,(state.neighbor(state.snake[0],last),),why),why,changed)

    def _flow_fatal_repeat(self,state,d,why,changed):
        """v18.2 (3c): a hold decision if the same turn-now key went out at this head cell less than L + 2 T ago, else
        None (and the key is recorded as sent)."""
        if not self.FLOW_FATAL_REPEAT_V18C or not state.snake:
            return None
        now=getattr(self,'_now',None) or 0.0
        lk=getattr(self,'_flow_fatal_last',None)
        if lk is not None and lk[0]==d and lk[1]==state.snake[0] and 0.0<=now-lk[2]<self._flow_l2t():
            self.flow_fatal_repeat_held=getattr(self,'flow_fatal_repeat_held',0)+1
            return Decision(None,f'{why} · repeat held (the same key went out {(now-lk[2])*1000:.0f} ms ago)',changed)
        self._flow_fatal_cand=(d,state.snake[0])       # recorded when it is really sent (command_sent)
        return None

    def _flow_short_heading(self,state):
        """v18: a two-cell snake whose neck is not behind the head's own last step takes the heading of that step. Live v17 151829: food
        spawned next to a length-1 head was read as the neck, the heading came out 'down' while the snake moved
        left, and the 'right' key sent for it was a reversal the game dropped (death in the wall)."""
        if not state.snake:
            return state
        head=state.snake[0]
        prev=getattr(self,'_flow_sh_head',None)
        mv=getattr(self,'_flow_sh_mv',None)
        if prev is not None and prev!=head:
            step=None
            for d in Direction:
                if state.neighbor(prev,d)==head:
                    step=d
            mv=step
        self._flow_sh_head,self._flow_sh_mv=head,mv
        if (not self.FLOW_SHORT_HEADING_V18 or mv is None or len(state.snake)>2
                or getattr(state,'turn_seen',False)):
            return state
        behind=state.neighbor(head,mv.opposite)
        if len(state.snake)==2 and state.snake[1]!=behind and behind is not None:
            self.flow_short_heading_fixes=getattr(self,'flow_short_heading_fixes',0)+1
            return replace(state,snake=(head,behind),direction=mv)
        return state

    def _flow_no_forecast(self,state,changed,blind=False):
        last=self._flow_last_turn(state) if self.FLOW_WALL_LAST_KEY_V18 else None
        if last is not None:
            # v18: the server holds a fatal straight move until a turn key arrives (up to ~0.3 s), so a key sent
            # now still turns the snake in this cell. Stopping input here killed live v17 151829.
            why='Fatal cell ahead: turn now (the game holds the move for a key)'
            held=self._flow_fatal_repeat(state,last,why,changed)
            if held is not None:
                return held
            self.flow_wall_last_keys=getattr(self,'flow_wall_last_keys',0)+1
            return self._issue(Plan(last,(state.neighbor(state.snake[0],last),),why),why,changed)
        if self.FLOW_NO_FORECAST_WALK_V18C and (not blind or (self.FLOW_BLIND_WALK_V18D and self._flow_blind_now)):
            # (frozen frames keep their own guarded last-free-cell escape, FLOW_FROZEN_FIX_V18B 3b; v18.3 C6d: a board
            # loss has none, so the walk turn, free at every walked cell from the last real head, goes there too)
            dec=self._flow_walk_turn(state,changed)
            if dec is not None:
                return dec
        if self.FLOW_NO_SUSPEND_V18D and not blind:
            # v18.3 (C1): no suspend; the next frame's turn-now (fatal cell one ahead) acts inside the grace hold
            self.flow_no_suspend=getattr(self,'flow_no_suspend',0)+1
            return Decision(None,"No safe position inside estimated input-delay horizon; no key yet (no suspend)",changed)
        return Decision(None,"No safe position inside estimated input-delay horizon",changed,True)

    # ---- v18.2 (A) survival switches
    # 1a: the turn-now helper ranks free turns by (room, free straight run after the turn capped at TURN_RUN_CAP, the
    #     core plans this turn at this cell); on an open board both turns reach the same component, and the room alone
    #     left the choice to the Direction order (UP first): live 222557 and 230946 escaped up into the top wall.
    FLOW_TURN_TIEBREAK_V18C=True
    TURN_RUN_CAP=8
    # 1b: a frozen-display escape takes the core's planned turn at that cell when it is free and roomy
    FLOW_FROZEN_PLAN_FIRST_V18C=True
    PLAN_FIRST_MAX_AGE_S=0.6
    # 1c: FLOW_FROZEN_ESCAPE_ONLY_V18B lets a planned turn through whose turn cell is the cell where the dead-reckoned
    #     head meets its fatal straight cell (the wall-timed turn is the escape; 222557 held its d at 484.176)
    FLOW_FROZEN_WALL_TURN_V18C=True
    # 1d: one dead-reckoned key per freeze: no second frozen key until the display moves or L + 2 T passed (230946: the
    #     second and third keys were planned on a virtual head 1-2 cells behind the server; 222557's second never landed)
    FLOW_FROZEN_ONE_KEY_V18C=True
    # 1e: the dead reckoning walks on the planning view (harmless items are no walls: 230946's walk stopped before the
    #     scissors at (18,2) and turned at (18,3) while the snake was at (18,1)), the scissors halve the snake and the
    #     growing items grow it
    FLOW_VH_ITEMS_V18C=True
    # timing #4b: the virtual head moves at this fraction of the tick clock (heads moved a median 0.52 of the predicted
    #     distance in the 80 live v18.1 freezes of 0.25 s or more); 1.0 = v18.1
    FLOW_VH_SPEED_V18C=0.5
    # 2: no forecast inside the horizon (the fatal cell is up to h + 1 cells ahead, the cell ahead free): walk to the
    #    last free cell and send the roomiest turn that is free there and at every cell before it, now; the server's
    #    grace hold takes a late key there (230502: "No safe position" suspend for the whole hold)
    FLOW_NO_FORECAST_WALK_V18C=True
    # 3a: phase unknown and the head on its cell for more than a tick (a display stall): plan one cell further and
    #     send at once (225451: the d for (3,1) went out a frame late at slack 64 after a 180 ms stall)
    FLOW_STALL_EXIT_V18C=True
    # timing #4a: the first POST_FREEZE_MOVES moves after a freeze of POST_FREEZE_MIN_S or more are phase-unknown: route
    #     turns are planned one cell further than the phase-unknown horizon and sent at once (14 of 25 first keys after
    #     held freezes landed late); turns before a fatal straight cell keep the normal path
    FLOW_POST_FREEZE_V18C=True
    POST_FREEZE_MOVES=2
    POST_FREEZE_MIN_S=0.1
    # 3b: the straight cell is fatal and the key in flight turns here but is not on screen although it reached the
    #     server (sent more than L ago): send it again now, once per cell (a dropped key is caught inside the grace
    #     hold; the overdue re-send came at L + 1.5 T, the still-head one after 2 ticks, both after the hold)
    FLOW_FATAL_FIRST_V18C=True
    # 3c: a fatal turn-now key equal to the last one, at the same head cell, within L + 2 T is not sent again (bursts of
    #     7-8 identical keys in 0.5 s: 224432 200.5 s, 225451 580.5 s)
    FLOW_FATAL_REPEAT_V18C=True
    # timing #2: a chained key whose lead a0 + (m + 2) T - now - delta is below lead_min is not chained; the turn is
    #     planned after the acknowledgement (chained keys under 90 ms of lead: 26 of 27 landed late)
    FLOW_CHAIN_LEAD_V18C=True
    # 5: an acknowledgement timeout of the first key of a pair whose chained turn is the drawn heading is a completed
    #    pair (a U-turn's first key is often never drawn), not a lost turn
    FLOW_UTURN_LOST_V18C=True
    # v18.2 (lightning follow-up): the core finds no legal move from the forecast state: the fix-2 walk turn (free at
    # every walked cell, at the last free cell) is sent instead of stopping (sim v18c-B: 8 of the first 14 deaths
    # after a lightning pickup were a stop with no key, "no legal move" / "No safe position")
    FLOW_NO_PLAN_WALK_V18C=True
    # v18.2 (lightning follow-up): the fatal-cell view (and the turn-now helper's straight test) treats the lightning
    # as free; the controller's plan state too when the core takes the lightning at every level (part B)
    # (v18.2 integration: flow_items.speed_target now follows flow_core.SPEED_ANY_LEVEL_V18C, so the plan state and the
    # fatal view already free the lightning; these two stay as backstops, no-ops while that flag is on.)
    FLOW_FATAL_ITEMS_V18C=True
    FLOW_PLAN_SPEED_V18C=True
    # v18.2 integration: the turn-now helper's turn options (_flow_turn_options: freeness, room, straight run) read the
    # fatal-cell view's obstacles (items the core may enter are free) with solid walls, as the core plans. Before, they
    # read the raw state: on frozen frames (_flow_last_good is the raw state) a turn into a lightning, helmet or score
    # item cell was "not free" while the straight test said the cell ahead was free.
    FLOW_TURN_VIEW_V18C=True

    # ---- v18.3 (A) controller and perception switches. Each ships ON unless noted.
    # C1: no runtime suspend on a recognised, moving board: "No safe position inside estimated input-delay horizon" and
    #     the core's "no legal move" become a no-key decision (the runtime's suspend dropped the controller, its tick
    #     phase and its pending keys for 0.3-1 s; the next frames' turn-now / walk turn act inside the server's grace
    #     hold instead). Live 112317, 101030, 102233, 110559, 111541 (v18.2b); 084752, 085654 (v18.1).
    FLOW_NO_SUSPEND_V18D=True
    # C4: no overdue re-send of the key in flight while a chained key is queued behind it (the game ran u, l, u: the
    #     re-sent key fired after the chained one; live 111541, v18.1 091302); after OVERDUE_CHAIN_TICKS it may go
    FLOW_OVERDUE_CHAIN_V18D=True
    OVERDUE_CHAIN_TICKS=3.0
    # C5: after a display freeze the catch-up frames move one cell per frame: no tick samples for FZ_TICK_SKIP_MOVES
    #     moves, and no sample below the level's measured tick / 1.2 (/ 1.43 more while boosted) (live 101030: 100 ms
    #     against 165 real; 112549: 102 against 156). flow_timing FZ_TICK_V18D / TICK_FLOOR_V18D.
    FLOW_FZ_TICK_V18D=True
    # OFF: the one-sided floor rejects the low tail of the noisy per-move samples and biases the tick up (death replays:
    # median tick 159 vs 150 ms, learned latency 112 vs 96 ms); the post-freeze skip alone holds 101030 / 112549 at 160
    FLOW_TICK_FLOOR_V18D=False
    FZ_TICK_SKIP_MOVES=4
    # C6a: after a board loss the tracked body can be a short head chain with the rest of the rings read as obstacles
    #      (live 093147: n = 9 against a real 47; the turn-now helper then picked a pocket walled by its own body). The
    #      body is rebuilt from the last complete body: the new chain, then the old body's cells from where the chain
    #      meets it, as long as each is still drawn (an obstacle cell) and adjacent to the previous one.
    FLOW_BODY_REBUILD_V18D=True
    BODY_MEM_S=3.0
    # C6b: a board loss right after a freeze (the phase was just reset) suspended the runtime for the whole loss (live
    #      113129: 1.0 s, the snake ran into the top wall). Blind dead reckoning takes a provisional phase from the last
    #      recognised frame's head progress.
    FLOW_BLIND_PHASE_V18D=True
    # C6c: 'missing_head' / 'ambiguous_head' losses are blind-reckoned too, but only when the head moved within
    #      STILL_HEAD_TICKS of the last recognised frame ('missing_head' is also the red dead snake at every round end;
    #      a dead snake stands still ~0.9 s first). Live 093147 (0.84 s suspend after a freeze escape).
    FLOW_BLIND_HEAD_V18D=True
    # C6d: on a board-loss (blind) frame with a fatal cell inside the horizon, the v18.2 walk turn (free at every walked
    #      cell, so an early landing is safe too) is sent; before, blind frames had no escape at all (live 100458: 1.2 s
    #      loss after a freeze, "No safe position" then the runtime suspend, into a bar)
    FLOW_BLIND_WALK_V18D=True
    # 30 ms loop (pacing FAST_FLOW_LOOP_V18D): a chained key waits >= 50 ms after the first (flow_timing chain_ready)
    FLOW_CHAIN_MIN_GAP_V18D=True
    # the state after a pending turn assumed landed (frozen display, board loss) is marked turn_seen, so the forecast
    # runs along the new heading (v18.2 forecast the old heading from the neck: no key while frozen, into the wall)
    FLOW_LANDED_HEADING_V18D=True
    # v18.3 integration: FlowTiming.cell_jitter_ms (median |raw - smoothed| per-cell arrival over the last 30 steady
    # cells) feeds flow_core's lightning gate through timing_dict; off = the core's estimate from the tick samples
    FLOW_CELL_JITTER_V18D=True
    # v18.7: the tick phase from the last cells and the level's server tick, timed keys
    # posted at their exact lead target (the app holds the post until Decision.post_at), per-level open lead target
    FLOW_PHASE_FIT_V18I=True
    # precise post: off by default. The live landing model gives -0.3 pt on top of the phase fit, but the scored sim
    # lands 1 % more turns early with it (unexplained); kept for a live A/B
    FLOW_PRECISE_POST_V18I=False
    FLOW_LEAD_LEVEL_V18I=True
    _flow_blind_now=False
    # C2: the turn-now helper ranks tail-safe turns first (time-aware: the planner's tail test after the turn), then
    #     the core's planned turn at this cell among tail-safe ones, then v18.2's (room, run, planned). Never a turn
    #     into room that loses the tail when another turn keeps it (live 093147, v18.1 090825).
    FLOW_TURN_TAIL_V18D=True
    # C3: a display freeze's escape-only rule also lets a planned (non-chained) timed turn out when going straight past
    #     its turn cell loses the tail or meets a fatal cell within 3 cells (pocket-timed; v18.2 1c covered only the
    #     wall-timed case). Live 114029, 104813, 105603, 112549.
    FLOW_FROZEN_POCKET_V18D=True
    # Item 4 (ordering.md section 5): the turn out of a picked target is exempt from the FLOW_TARGET_FIRST hold when an
    #     early landing there is safe (the core's exit_move.early_safe, else the controller's early check), except for
    #     triples; in the chained path the key cannot act before the target cell (the game queues it behind the turn
    #     into the target), so only the triple keeps the hold there. The core's exit_move (part B, PICKUP_EXIT_V18D) is
    #     chained with the turn into the target when the core's decision from the chain forecast has no turn.
    # OFF (scored sim, noisy, seeds 100-199): self deaths 26 vs 19 with it off, L5 finished 33 vs 36 (score +0.8M median,
    # 10 triples 66 vs 61). Survival first: kept behind the switch for a live trial
    FLOW_EXIT_TURN_V18D=False

    def _flow_l2t(self):
        t=self.timing
        T=((t.tick_ms if t is not None else None) or 190.0)/1000.0
        L=max(0.0,((t.latency_ms if t is not None else None) or 0.0)/1000.0)
        return L+2.0*T

    def _flow_planned_dir_at(self,cell,max_age=None):
        """v18.2 (1a/1b): the direction the core plans to turn at ``cell`` (its key schedule, or the planned turn the
        escape-only rule held during this freeze), else None. ``max_age``: only a core decision at most that old."""
        if cell is None:
            return None
        held=getattr(self,'_flow_fz_held',None)
        if held is not None and held[1]==cell:
            return held[0]
        cd=getattr(self,'flow_core_dec',None)
        if cd is None:
            return None
        if max_age is not None:
            t0=getattr(self,'_flow_core_dec_t',None);now=getattr(self,'_now',None)
            if t0 is None or now is None or now-t0>max_age:
                return None
        try:
            for k in list(getattr(cd,'keys',None) or ())[:4]:
                if tuple(k[0])==tuple(cell):
                    return self._CORE_DIR.get(k[1])
        except Exception:
            return None
        return None

    def _flow_turn_options(self,state):
        """[(rank, direction)] of the free perpendicular turns at the head, in Direction order. The rank is the
        flood-fill room, with 1a (FLOW_TURN_TIEBREAK_V18C) then the straight run after the turn and the planned turn."""
        if not state.snake or state.direction is None:
            return []
        head=state.snake[0];hd=state.direction
        body=set(state.snake)
        obs=self._flow_fatal_view(state).obstacles if self.FLOW_TURN_VIEW_V18C else state.obstacles
        def free(c):
            return c is not None and c not in obs and c not in body
        tb=self.FLOW_TURN_TIEBREAK_V18C
        planned=self._flow_planned_dir_at(head) if tb else None
        out=[]
        for d in Direction:
            if d==hd or d==hd.opposite:
                continue
            c=state.neighbor(head,d)
            if not free(c):
                continue
            seen={c};todo=[c]
            while todo and len(seen)<400:
                x=todo.pop()
                for dd in Direction:
                    y=state.neighbor(x,dd)
                    if free(y) and y not in seen:
                        seen.add(y);todo.append(y)
            if tb:
                run=0;x=c
                while run<self.TURN_RUN_CAP and free(x):
                    run+=1;x=state.neighbor(x,d)
                out.append(((len(seen),run,int(d==planned)),d))
            else:
                out.append(((len(seen),),d))
        return out

    def _flow_last_turn(self,state):
        """v18: the straight cell ahead of the head is fatal (wall, bar or body, the tail included): the free
        perpendicular turn with the most room (v18.2 1a: then the longest straight run, then the planned turn), else
        None. Ties keep the Direction order."""
        if not state.snake:
            return None
        head=state.snake[0];hd=state.direction
        c=state.neighbor(head,hd)
        obs=self._flow_fatal_view(state).obstacles if self.FLOW_FATAL_ITEMS_V18C else state.obstacles
        if c is not None and c not in obs and c not in set(state.snake):
            return None
        best=None
        for rank,d in self._flow_turn_options(state):
            rank=self._flow_turn_key(state,rank,d)
            if best is None or rank>best[0]:
                best=(rank,d)
        return best[1] if best else None

    def _flow_turn_key(self,state,rank,d):
        """v18.3 (C2): the turn-now rank with (tail kept after the turn, the core's planned turn and the tail kept) in
        front of v18.2's (room, run, planned)."""
        if not self.FLOW_TURN_TAIL_V18D:
            return rank
        ok=self._flow_turn_tail_ok(state,d)
        planned=bool(state.snake and self._flow_planned_dir_at(state.snake[0],max_age=self.PLAN_FIRST_MAX_AGE_S)==d)
        return (int(ok),int(ok and planned))+tuple(rank)

    def _flow_turn_tail_ok(self,state,d):
        """v18.3 (C2): after turning ``d`` at the head the time-aware search still reaches the body (the tail)."""
        try:
            from .planner import _grid_of
            view=self._flow_fatal_view(state) if self.FLOW_TURN_VIEW_V18C else state
            if not view.snake:
                return False
            return bool(self._flow_tail_ok(_grid_of(view),tuple(view.snake),self._flow_p0(),frozenset(view.food),d))
        except Exception:
            return False

    def _flow_dr_step(self,cur,pending):
        """v18.2 (1e): one straight tick of the dead reckoning: (state, pending growth), or None (fatal). On the planning
        view (harmless items are no walls), the scissors halve the snake, the growing items grow it like food."""
        from .planner import advance as _adv
        if not self.FLOW_VH_ITEMS_V18C:
            res=_adv(cur,cur.direction,growth=1,pending=pending)
            if res is None:
                return None
            body,pending,ate=res
            return replace(cur,snake=body,food=cur.food-{body[0]} if ate else cur.food),pending
        view=self._flow_fatal_view(cur)
        nxt=view.neighbor(view.snake[0],view.direction) if view.snake and view.direction is not None else None
        if nxt is None:
            return None
        items=getattr(self,'flow_items_seen',None) or {}
        kind=items.get(nxt)
        grow=kind in self.VANISHED_KINDS and nxt not in view.obstacles
        base=replace(view,food=frozenset(view.food)|{nxt}) if grow else view
        res=_adv(base,view.direction,growth=1,pending=pending)
        if res is None:
            return None
        body,pending,ate=res
        if kind=='shrink' and nxt not in view.obstacles:
            body=tuple(body[:max(1,len(body)//2)]);pending=0
            self.flow_vh_shrinks=getattr(self,'flow_vh_shrinks',0)+1
        obs=frozenset(cur.obstacles)-{nxt} if kind is not None else cur.obstacles
        return replace(cur,snake=tuple(body),obstacles=obs,food=frozenset(cur.food)-{body[0]}),pending

    def _flow_wall_cell(self,st,limit=12):
        """v18.2 (1c): the cell where the head, going straight from ``st``, first faces a fatal straight cell (None)."""
        if not st.snake or st.direction is None:
            return None
        cur=st;pending=0
        for _ in range(limit):
            if self._flow_straight_fatal(cur):
                return cur.snake[0]
            r=self._flow_dr_step(cur,pending)
            if r is None:
                return cur.snake[0]
            cur,pending=r
        return None

    def _flow_state_at(self,st,cell,limit=12):
        """v18.3 (C3): ``st`` dead-reckoned straight on until its head is ``cell`` (None if it never gets there)."""
        cur=st;pending=0
        for _ in range(limit):
            if cur.snake and cur.snake[0]==cell:
                return cur
            r=self._flow_dr_step(cur,pending)
            if r is None:
                return None
            cur,pending=r
        return cur if cur.snake and cur.snake[0]==cell else None

    def _flow_pocket_timed(self,st,cell,turn):
        """v18.3 (C3): the planned ``turn`` at ``cell`` is an escape: going straight past ``cell`` meets a fatal cell
        within 3 cells or loses the tail, while the turn itself is free there."""
        if cell is None or turn is None or not st.snake or st.direction is None:
            return False
        s2=self._flow_state_at(st,cell)
        if s2 is None or s2.direction is None or turn in (s2.direction,s2.direction.opposite):
            return False
        if not self._flow_free_turn(s2,turn):
            return False
        if self._flow_wall_cell(s2,limit=3) is not None:
            return True
        try:
            from .planner import _grid_of
            view=self._flow_fatal_view(s2)
            return not self._flow_tail_ok(_grid_of(view),tuple(view.snake),self._flow_p0(),frozenset(view.food),
                                          view.direction)
        except Exception:
            return False

    def _flow_walk_turn(self,state,changed):
        """v18.2 (2): the fatal cell is a few cells ahead: the roomiest turn free at the last free cell and at every cell
        before it (an early landing is safe too), sent now; None if there is none."""
        if not state.snake or state.direction is None:
            return None
        h=getattr(self,'_flow_h',None)
        h=1 if h is None else int(h)
        cur=state;pending=0;cells=[]
        for _ in range(max(1,h)+1):
            if self._flow_straight_fatal(cur):
                break
            r=self._flow_dr_step(cur,pending)
            if r is None:
                break
            cur,pending=r;cells.append(cur)
        if not cells or not self._flow_straight_fatal(cur):
            return None
        check=([state] if h<=0 else [])+cells
        best=None
        for rank,d in self._flow_turn_options(cur):
            rank=self._flow_turn_key(cur,rank,d)        # v18.3 (C2)
            if all(self._flow_free_turn(c,d) for c in check) and (best is None or rank>best[0]):
                best=(rank,d)
        if best is None:
            return None
        d=best[1]
        self.flow_walk_turns=getattr(self,'flow_walk_turns',0)+1
        self._flow_planned=cur.snake[0]
        why=f'Fatal cell ahead past {cur.snake[0]}: turn there now (the game holds a late key)'
        return self._issue(Plan(d,(cur.neighbor(cur.snake[0],d),),why),why,changed)

    def _flow_fz_blocked(self,now):
        """v18.2 (1d): a frozen key already went out in this freeze less than L + 2 T ago."""
        k=getattr(self,'_flow_fz_key_t',None)
        return bool(self.FLOW_FROZEN_ONE_KEY_V18C and k is not None and now-k<self._flow_l2t())

    def _flow_fz_mark(self,now):
        self._flow_fz_key_t=now

    def _flow_phase_stale(self,state,now):
        """v18.2 (3a, timing #4a): why the tick phase is not to be trusted on this frame, or None."""
        t=self.timing
        if self.FLOW_POST_FREEZE_V18C and getattr(self,'_flow_pf_moves',0)>0:
            return 'after a freeze'
        if (self.FLOW_STALL_EXIT_V18C and getattr(t,'_arrival',1.0) is None and getattr(self,'_flow_seen_move',False)
                and not getattr(t,'stall_active',False) and len(state.snake)>2):
            since=getattr(self,'_flow_dw_since',None)
            T=(t.tick_ms or 190.0)/1000.0
            if since is not None and getattr(self,'_flow_dw_head',None)==state.snake[0] and now-since>T:
                return 'after a stall'
        return None

    def _flow_chain_lead_low(self,state,now):
        """v18.2 (timing #2): the chained key sent now would have less lead than lead_min."""
        if not self.FLOW_CHAIN_LEAD_V18C or not state.snake or state.direction is None:
            return False
        t=self.timing
        a0=getattr(t,'_arrival',None);planned=getattr(t,'_planned',None)
        if a0 is None or planned is None or not hasattr(t,'lead_min_ms'):
            return False
        m=None;c=state.snake[0]
        for i in range(12):
            if c==planned:
                m=i;break
            c=state.neighbor(c,state.direction)
            if c is None:
                break
        if m is None:
            return False
        T=(t.tick_ms or 190.0)/1000.0
        delta=(getattr(t,'_delta_ms',None) or 34.0)/1000.0
        lead=(a0+(m+2)*T-now-delta)*1000.0
        if lead<t.lead_min_ms():
            self.flow_chain_lead_low=getattr(self,'flow_chain_lead_low',0)+1
            return True
        return False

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

    # v18a (C1): a display freeze (state.display_frozen: the board image is identical to the previous frame) while the
    # game runs on. Live v17: 31 freezes, 0.3-1.2 s, in 3-4 deaths (150706, 151141, 154815, 161755); keys sent during
    # a freeze reach the server on time (152351 202.777, 154909 399.512). The frozen frame is not observed (the
    # tick clock and phase keep running, no stall is detected, no ack times out); the decision is made as on a blind
    # frame from the last real state, where the timing counts the cells since the last real arrival (the virtual
    # head); a fatal straight cell ahead of the virtual head gets the roomiest turn. No still-head rule, no ack wait
    # (a pending turn is assumed landed once its tick is over).
    FLOW_FROZEN_V18A=True
    FROZEN_MAX_S=1.5            # dead reckoning with the normal plan up to this long ...
    FROZEN_SURVIVE_S=4.0        # ... then (C4: a hung capture) only escape turns before a fatal straight, up to this

    def _flow_virtual_head(self,st,now):
        """v18a (C1): the last real state moved straight on by the cells the tick clock says have passed since its
        snapshot became visible (stops before a fatal cell)."""
        t=self.timing
        a0=getattr(t,'_arrival',None)
        T=(t.tick_ms or 190.0)/1000.0
        self._flow_vh_cells=0       # v18.1: cells the virtual head is ahead of the last real head
        if a0 is None or T<=0 or not st.snake:
            return st
        speed=float(self.FLOW_VH_SPEED_V18C or 1.0)     # v18.2 (timing #4b)
        k=int(max(0.0,speed*(now-(a0+0.75*T))/T))
        cur=st;pending=0
        for _ in range(min(k,12)):
            r=self._flow_dr_step(cur,pending)          # v18.2 (1e): items on the path
            if r is None:
                break
            cur,pending=r
            self._flow_vh_cells+=1
        return cur

    def _flow_frozen_turn(self,vh,st):
        """The escape turn at the virtual head, preferring one that is also free at the last real head (safe
        whether the server moved on or stalled)."""
        best=self._flow_last_turn(vh)
        if self.FLOW_FROZEN_PLAN_FIRST_V18C and best is not None and vh.snake:
            # v18.2 (1b): the core's planned turn at this cell, when free and roomy (222557: the route's d into open
            # board, not the u toward the top wall)
            pd=self._flow_planned_dir_at(vh.snake[0],max_age=self.PLAN_FIRST_MAX_AGE_S)
            if pd is not None and pd!=best and pd not in (vh.direction,vh.direction.opposite):
                opts={d:r for r,d in self._flow_turn_options(vh)}
                if (pd in opts and opts[pd][0]>=min(len(vh.snake)+2,max(r[0] for r in opts.values()))
                        and (not self.FLOW_TURN_TAIL_V18D or self._flow_turn_tail_ok(vh,pd)
                             or not self._flow_turn_tail_ok(vh,best))):
                    self.flow_frozen_plan_first=getattr(self,'flow_frozen_plan_first',0)+1
                    return pd
        if best is None or not st.snake or self._flow_free_turn(st,best) or st.direction is not vh.direction:
            return best
        runs={d:r[1] for r,d in self._flow_turn_options(vh) if len(r)>1} if self.FLOW_TURN_TIEBREAK_V18C else {}
        for d in Direction:
            if d not in (best,vh.direction,vh.direction.opposite) and self._flow_free_turn(vh,d) and \
                    self._flow_free_turn(st,d):
                if runs and runs.get(d,0)<min(3,runs.get(best,0)):
                    # v18.2 (1a): not a 1-2 cell run into a corner for a turn that is also free at the old head
                    self.flow_frozen_short_alt=getattr(self,'flow_frozen_short_alt',0)+1
                    continue
                if (self.FLOW_TURN_TAIL_V18D and not self._flow_turn_tail_ok(vh,d)
                        and self._flow_turn_tail_ok(vh,best)):
                    continue                # v18.3 (C2): not a turn that loses the tail for one that keeps it
                return d
        return best

    # v18 (integration, scored sim with display freezes): an escape key sent during a freeze was checked by the timing
    # against the last real state (the head still at the old turn cell), so it was not tracked: the dead reckoning
    # never turned, and the same key went out every frame while the real snake ran on into the next wall. The escape
    # key is now tracked against the virtual head (planned at its cell), so it is assumed landed like any key.
    FLOW_FROZEN_TRACK_V18=True
    # v18.1 (C1, v18-live/deaths.md section 6.3):
    # 3b: the "turn at the last free cell" key goes out only when a key sent now lands at that cell (or later: the
    #     server's grace hold takes a late key at the fatal cell), never early (200033: an escape meant ~10 cells on
    #     turned the snake at once toward the right wall).
    # 3c: after a frozen escape no chained key until one tick after the escape lands, and the chained key of the
    #     abandoned route is cleared (202034: the core's chained l went out 68 ms after the escape u and replaced it).
    # 3d: when the last real state's straight cell is fatal, the snake cannot have gone on: turn now (B1/B2) instead of
    #     dead-reckoning or waiting for an acknowledgement (202034: 0.8 s of "waiting for visual turn acknowledgement"
    #     in the server's grace hold). A chained key without a first key in flight is stale and does not count.
    FLOW_FROZEN_FIX_V18B=True
    FLOW_FROZEN_ESCAPE_ONLY_V18B=True   # v18.1 follow-up 4: while the display is frozen only escape keys go out

    # v18.1 (3d, live 202034): the straight cell is fatal and the key in flight would turn here, but it is overdue
    # (sent more than L + 1.5 T ago and still not on screen: the server replaced it with a later key, or it was lost).
    # Waiting for its acknowledgement spent the whole 0.3 s grace hold (and 0.8 s more of identical frames); the
    # roomiest turn goes out now, the same direction again if need be (harmless if the first key is still coming).
    FLOW_FATAL_OVERDUE_V18B=True
    FATAL_OVERDUE_TICKS=1.5

    def _flow_pending_overdue(self,now):
        t=self.timing
        if not self.FLOW_FATAL_OVERDUE_V18B or t is None or not t.pending:
            return False
        ts=getattr(t,'_pending_time',None)
        if ts is None:
            return False
        T=(t.tick_ms or 190.0)/1000.0
        L=max(0.0,(t.latency_ms or 0.0)/1000.0)
        ticks=self.FATAL_OVERDUE_TICKS
        if self.FLOW_CHAIN_ACK_V18C and hasattr(t,'pending_promoted') and t.pending_promoted():
            from .flow_timing import CHAIN_ACK_TICKS
            ticks=max(ticks,CHAIN_ACK_TICKS)          # v18.2 (timing #1): the promoted chained key's own clock
        if self.FLOW_OVERDUE_CHAIN_V18D and getattr(t,'_chain',None) is not None:
            # v18.3 (C4): a chained key is queued behind the key in flight: a re-send would act after it (live 111541)
            if now-ts<=L+max(ticks,self.OVERDUE_CHAIN_TICKS)*T:
                self.flow_overdue_chain_held=getattr(self,'flow_overdue_chain_held',0)+1
                return False
        return now-ts>L+ticks*T

    def _flow_escape_hold(self,now):
        """v18.1 (3c): hold chained keys until one tick after the escape key lands; drop the stale chained key."""
        t=self.timing
        T=(t.tick_ms or 190.0)/1000.0
        L=max(0.0,(t.latency_ms or 0.0)/1000.0)
        self._flow_chain_hold_until=now+L+2.0*T
        if getattr(t,'_chain',None) is not None:
            t._chain=None
            if hasattr(t,'_chained_planned'):
                t._chained_planned=None

    def _flow_chain_held(self,now):
        return self.FLOW_FROZEN_FIX_V18B and now<getattr(self,'_flow_chain_hold_until',-1e9)

    def _flow_frozen(self,state,now):
        if self.FLOW_SIMPLE_V19:
            return self._flow_simple_frozen(state,now)
        last=getattr(self,'_flow_last_good',None)
        t=self.timing
        # identical frames also come before the first move of a level (length 1), on death frames and in a real
        # server stall: dead-reckon only once the snake has been seen moving since the level/round start
        if not getattr(self,'_flow_seen_move',False) or len(state.snake)<=1:
            return None
        if t is not None and t.pending:
            # v18.4 (PENDING_HOLD_ESCAPE_V18E): before the turn in flight is assumed landed where it was planned
            dec=self._flow_pending_escape(state,now,False,True)
            if dec is not None:
                return dec
        fs=getattr(state,'frozen_s',0.0) or 0.0
        if (last is None or fs>self.FROZEN_SURVIVE_S or not getattr(t,'phase_known',False)
                or t.frozen(now) or now-last[1]>self.FROZEN_SURVIVE_S+0.3):
            return None
        survive=fs>self.FROZEN_MAX_S or now-last[1]>self.FROZEN_MAX_S+0.3
        self.flow_frozen_frames=getattr(self,'flow_frozen_frames',0)+1
        st=last[0]
        fix=self.FLOW_FROZEN_FIX_V18B
        if fix and st.snake and st.direction is not None:
            # 3d: the last real head faces a fatal cell and the key in flight does not turn there
            pend0=t.pending_direction if t.pending else None
            overdue=self._flow_pending_overdue(now)
            if self._flow_straight_fatal(st) and (overdue or not self._flow_free_turn(st,pend0)):
                self.state=st
                dec=self._flow_fatal_turn(st,False,'Display frozen · fatal cell ahead of the last real head: turn now',
                                          allow_pending=overdue)
                if dec is not None:
                    if dec.plan is not None and dec.plan.direction is not None:
                        self.flow_frozen_escapes=getattr(self,'flow_frozen_escapes',0)+1
                        self._flow_planned=st.snake[0]
                        self._flow_escape_hold(now)
                        self._flow_fz_mark(now)
                    return dec
        if t.pending:
            landed=self._flow_assume_landed(st,now)
            if landed is not None:
                st=landed
        self.state=st
        vh=self._flow_virtual_head(st,now)
        pend=t.pending_direction if t.pending else None
        chained=getattr(t,'chained_direction',None)
        if fix and pend is None:
            chained=None                # 3d: no first key in flight: the chained key is from an abandoned route
        if self._flow_straight_fatal(vh) and not self._flow_free_turn(vh,pend) and not self._flow_free_turn(
                vh,chained):
            if self._flow_fz_blocked(now):
                self.flow_frozen_one_key=getattr(self,'flow_frozen_one_key',0)+1
                return Decision(None,'Display frozen · one key per freeze: no second dead-reckoned key',False)
            last_turn=self._flow_frozen_turn(vh,st)
            if last_turn is not None and last_turn!=pend:
                why='Display frozen · fatal cell ahead of the virtual head: turn now'
                self.flow_frozen_escapes=getattr(self,'flow_frozen_escapes',0)+1
                if self.FLOW_FROZEN_TRACK_V18:
                    self.state=vh;self._flow_planned=vh.snake[0]
                if fix:
                    self._flow_escape_hold(now)
                self._flow_fz_mark(now)
                return self._issue(Plan(last_turn,(vh.neighbor(vh.snake[0],last_turn),),why),why,False)
        if survive:
            # the dead reckoning is too old to chase targets: keep the snake alive only
            self.flow_frozen_survive=getattr(self,'flow_frozen_survive',0)+1
            return Decision(None,'Display frozen too long: escape turns only',False)
        dec=self._flow_v2_decide(st,now,False,blind=True)
        if dec.plan is None or dec.plan.direction is None:
            if 'No safe' in (dec.reason or '') or dec.stop:
                # the key's landing cell is past a fatal cell: turn where the virtual head meets it
                cur=vh;pending=0;walked=0
                for _ in range(12):
                    if self._flow_straight_fatal(cur):
                        break
                    r=self._flow_dr_step(cur,pending)      # v18.2 (1e)
                    if r is None:
                        break
                    cur,pending=r
                    walked+=1
                lt=self._flow_frozen_turn(cur,st) if not t.pending else None
                if lt is not None and fix:
                    # 3b: a key sent now turns at the cell ``prepare`` names (cells from the last real head)
                    try:
                        h=int(t.prepare(now))
                    except Exception:
                        h=None
                    need=getattr(self,'_flow_vh_cells',0)+walked
                    if h is None or h<need:
                        self.flow_frozen_early_skips=getattr(self,'flow_frozen_early_skips',0)+1
                        lt=None
                if lt is not None and self._flow_fz_blocked(now):
                    self.flow_frozen_one_key=getattr(self,'flow_frozen_one_key',0)+1
                    lt=None
                if lt is not None:
                    why='Display frozen · fatal cell ahead: turn at the last free cell'
                    self.flow_frozen_escapes=getattr(self,'flow_frozen_escapes',0)+1
                    self._flow_planned=cur.snake[0]
                    if self.FLOW_FROZEN_TRACK_V18:
                        self.state=cur
                    if fix:
                        self._flow_escape_hold(now)
                    self._flow_fz_mark(now)
                    return self._issue(Plan(lt,(cur.neighbor(cur.snake[0],lt),),why),why,False)
        if dec.stop:
            return Decision(None,'Display frozen · '+dec.reason,False)
        if self.FLOW_FROZEN_ESCAPE_ONLY_V18B and dec.plan is not None and dec.plan.direction is not None:
            # v18.1 (timing.md section 9/11 #5): of 47 live keys sent during a freeze only 10 landed clean; the
            # escape keys above go out, a planned turn waits for the next real frame
            sc=getattr(self,'_flow_send_cell',None)
            unchained=sc is not None and not (dec.reason or '').startswith('Chained') and not self._flow_fz_blocked(now)
            wall_t=self.FLOW_FROZEN_WALL_TURN_V18C and unchained and sc==self._flow_wall_cell(st)
            pocket_t=(not wall_t and self.FLOW_FROZEN_POCKET_V18D and unchained
                      and self._flow_pocket_timed(st,sc,dec.plan.direction))
            if wall_t or pocket_t:
                # v18.2 (1c): the planned turn is timed for the cell before the fatal straight cell: it is the escape
                # v18.3 (C3): or going straight past its turn cell loses the tail / meets a fatal cell within 3 cells
                if pocket_t:
                    self.flow_frozen_pocket_turns=getattr(self,'flow_frozen_pocket_turns',0)+1
                    self._flow_fz_mark(now)
                    if fix:
                        self._flow_escape_hold(now)
                    self._flow_fz_held=None
                    return replace(dec,reason='Display frozen · pocket-timed turn: '+dec.reason)
                self.flow_frozen_wall_turns=getattr(self,'flow_frozen_wall_turns',0)+1
                self._flow_fz_mark(now)
                if fix:
                    self._flow_escape_hold(now)
                self._flow_fz_held=None
                return replace(dec,reason='Display frozen · wall-timed turn: '+dec.reason)
            if sc is not None:
                self._flow_fz_held=(dec.plan.direction,sc)      # v18.2 (1b): the escape at that cell takes it
            self.flow_frozen_keys_held=getattr(self,'flow_frozen_keys_held',0)+1
            return Decision(None,'Display frozen · no key (escape keys only): '+dec.reason,False)
        return replace(dec,reason='Display frozen · '+dec.reason)

    def _flow_blind(self,observation,now):
        """Decision from the last recognised state and the learned tick phase, or None (old behaviour).

        The timing model counts the cells a key sent now still needs from the last seen head, so the
        normal plan works from the last state. A turn still pending whose landing tick is over is taken
        as landed at its planned cell."""
        last=getattr(self,'_flow_last_good',None)
        reason=(getattr(observation,'reason','') or '')
        head_loss=bool(self.FLOW_BLIND_HEAD_V18D and reason.startswith(('missing_head','ambiguous_head')))
        if last is None or not (reason.startswith(self.FLOW_BLIND_REASONS) or head_loss):
            return None
        st,seen=last
        t=self.timing
        if head_loss:
            # v18.3 (C6c): only a snake seen moving just before the loss (the dead red snake stands still first)
            T=max(t.tick_ms or 0.0,150.0)/1000.0
            lc=self.last_change
            if lc is None or seen-lc>self.STILL_HEAD_TICKS*T or not getattr(self,'_flow_seen_move',False):
                return None
        if now-seen>self.FLOW_BLIND_MAX_S or t.frozen(now):
            return None
        if not getattr(t,'phase_known',False):
            # v18.3 (C6b): a provisional phase from the last recognised frame (the loss came right after a freeze or a
            # re-anchor); the first recognised frame after the loss re-anchors it without a tick sample
            a0=self._flow_provisional_arrival(seen) if self.FLOW_BLIND_PHASE_V18D else None
            if a0 is None:
                return None
            t._arrival=a0
            t._arrival_parts=None
            self._flow_prov_a0=a0
            self.flow_blind_provisional=getattr(self,'flow_blind_provisional',0)+1
        if head_loss:
            self.flow_blind_head=getattr(self,'flow_blind_head',0)+1
        if self._flow_level_over(now,early_s=1.0):
            # v13: the board is lost near the end of a level (the level change clears it): send nothing
            self.state=last[0]
            self.flow_level_end_holds=getattr(self,'flow_level_end_holds',0)+1
            return Decision(None,'Blind · level ending; no key while the board is lost',False)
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
        self._flow_blind_now=True
        try:
            dec=self._flow_v2_decide(st,now,False,blind=True)
        finally:
            self._flow_blind_now=False
        if dec.stop:
            return Decision(None,'Blind · '+dec.reason,False)
        return replace(dec,reason='Blind · '+dec.reason)

    def _flow_body_rebuild(self,state,now):
        """v18.3 (C6a): ``state`` with the body rebuilt from the last complete body when the tracked one is short
        (the rest of the rings read as obstacles); else ``state``. Keeps the memory of the last complete body."""
        snake=tuple(state.snake or ())
        n=len(snake)
        if n<2:
            return state
        lv=self._flow_level()
        est=getattr(self,'_flow_len_est',None)
        mem=getattr(self,'_flow_body_mem',None)
        out=state
        if (mem is not None and now-mem[1]<=self.BODY_MEM_S and mem[2]==lv and est is not None and est-n>=2
                and len(mem[0])>n+1 and now-getattr(self,'_flow_len_scissors_t',-1e9)>=2.0
                and 'shrink' not in (getattr(self,'_flow_len_picked',()) or ())):
            body=mem[0]
            cur=set(snake)
            tail=snake[-1]
            def adj(a,b):
                return abs(a[0]-b[0])+abs(a[1]-b[1])==1
            if tail in body:
                j=body.index(tail)+1
            else:
                js=[i for i,c in enumerate(body) if c not in cur and adj(c,tail)]
                j=min(js) if js else None
            if j is not None:
                obs=frozenset(state.obstacles)
                cap=max(est,len(body))
                added=[];last=tail
                for c in body[j:]:
                    if n+len(added)>=cap or c in cur or c not in obs or not adj(c,last):
                        break
                    added.append(c);last=c
                if len(added)>=2:
                    out=replace(state,snake=snake+tuple(added),obstacles=obs-frozenset(added))
                    self.flow_body_rebuilds=getattr(self,'flow_body_rebuilds',0)+1
                    self.flow_body_rebuilt_cells=getattr(self,'flow_body_rebuilt_cells',0)+len(added)
        if est is None or len(out.snake)>=est-2:      # (the estimate runs a meal or two ahead of the drawn body)
            self._flow_body_mem=(tuple(out.snake),now,lv)
        return out

    def _flow_provisional_arrival(self,seen):
        """v18.3 (C6b): the snapshot arrival of the last recognised frame's head cell from its drawn progress (the
        FlowTiming.observe formula), or None; not while the game is stalled."""
        t=self.timing
        if t is None or getattr(t,'stall_active',False):
            return None
        lp=getattr(self,'_flow_last_pg',None)
        if lp is None or abs(lp[1]-seen)>1e-6:
            return None
        from .flow_timing import GLIDE_STRAIGHT
        T=(t.tick_ms or 190.0)/1000.0
        pg=lp[0]
        if pg is not None and -0.55<=pg<=0.55:
            return seen-((pg+0.5)+GLIDE_STRAIGHT)*T
        fm=(getattr(t,'frame_ms',None) or 60.0)/1000.0
        return seen-0.5*fm-GLIDE_STRAIGHT*T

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
        van=self._flow_vanished_ahead(state)
        self.flow_vanished_pending=0
        grow=grow|van
        if not grow:
            return fn(state)
        fc=fn(_replace(state,food=frozenset(state.food)|grow))
        if fc is None:
            return None
        if van:
            # a vanished collectible the forecast did not reach is still eaten (the server head is already
            # there): the planner keeps the tail that many ticks longer
            self.flow_vanished_pending=sum(1 for c in van if c not in fc.snake)
            if len(fc.snake)>len(state.snake) or self.flow_vanished_pending:
                self.flow_vanished_used=getattr(self,'flow_vanished_used',0)+1
        return _replace(fc,food=frozenset(c for c in fc.food if c in state.food))

    # v13: growth from a collectible that vanished just before the drawn head reached it. The server eats the food
    # (or item) ~0.75 tick before the head is drawn on it, so the frame that plans the eaten cell no longer shows
    # it and the look-ahead moved the tail. Live: 4 of 14 v9-v11 deaths (073142 278k, 071419, 072810, 082535 the
    # only v11 death), all self-collisions on the eat tick, two of them chained keys. Cells that vanished in the
    # last FLOW_VANISHED_TICKS ticks, on the straight line ahead of the drawn head, count as food in the normal and
    # the chained look-ahead (scissors and the snowflake do not grow the snake).
    FLOW_VANISHED_GROWTH=True
    FLOW_VANISHED_TICKS=1.5
    VANISHED_KINDS=frozenset({'extra10','extra50','triple','shield','speed'})

    def _flow_vanish_update(self,state,now):
        if not self.FLOW_VANISHED_GROWTH:
            self._flow_vanished={}
            return
        det=getattr(self.tracker,'last_detection',None)
        items={}
        for c,k in (getattr(det,'items',()) or ()):
            items[tuple(c)]=k
        T=((self.timing.tick_ms if self.timing is not None else None) or 190.0)/1000.0
        body=set(state.snake)
        van={c:t0 for c,t0 in (getattr(self,'_flow_vanished',None) or {}).items()
             if now-t0<=self.FLOW_VANISHED_TICKS*T+1e-9}
        prev_food=getattr(self,'_flow_vf_food',None)
        if prev_food is not None:
            food=set(state.food)
            for c in prev_food:
                if c not in food:
                    van[c]=now
            for c,k in (getattr(self,'_flow_vf_items',None) or {}).items():
                if k in self.VANISHED_KINDS and c not in items:
                    van[c]=now
        # a cell under the drawn body is already counted by the tracked length
        self._flow_vanished={c:t0 for c,t0 in van.items() if c not in body}
        self._flow_vf_food=frozenset(state.food)
        self._flow_vf_items=items

    def _flow_vanished_ahead(self,state):
        van=getattr(self,'_flow_vanished',None)
        if not self.FLOW_VANISHED_GROWTH or not van or not state.snake:
            return frozenset()
        from .timing import _heading
        heading=_heading(state)
        out=set();c=state.snake[0]
        reach=(getattr(self.timing,'max_horizon',8) if self.timing is not None else 8)+2
        for _ in range(reach):
            c=state.neighbor(c,heading)
            if c is None or c in state.obstacles:
                break
            if c in van and c not in state.snake:
                out.add(c)
        # a turn in flight: the cells after its planned turn cell (the chained look-ahead steps over them)
        t=self.timing
        d1=getattr(t,'pending_direction',None) if t is not None and getattr(t,'pending',False) else None
        planned=getattr(t,'_planned',None)
        if d1 is not None and planned is not None:
            c=planned
            for _ in range(2):
                c=state.neighbor(c,d1)
                if c is None or c in state.obstacles:
                    break
                if c in van and c not in state.snake:
                    out.add(c)
        return frozenset(out)

    def _flow_speed_active(self,now):
        it=getattr(self,'flow_item_tracker',None)
        from . import flow_items as _fi
        return bool(_fi.ITEMS_V13 and _fi.TAKE_SPEED and it is not None and it.active('speed',now))

    # v13: a turn sent with little slack may act one cell late (live 291k round: 31 % late below 50 ms slack, 6 % at
    # 50-100, 2 % at 100-150). If going straight is safe but the same turn one cell later hits a bar, wall or the
    # body, do not send it: go straight and plan again from the next cell, when a safe plan exists there. Live v10
    # 081431 (L5, 291k, 47 ms), v9 072921 (98 ms) and v12 085815 (L4, 143 ms, the tick estimate unsteady) died
    # this way. While the lightning is active the threshold is 0.75 tick.
    FLOW_LATE_FATAL=True
    LATE_FATAL_SLACK_MS=150.0
    # v13: for the first ticks of a level the tick is the seed (not yet learned): defer a turn whose early or late
    # landing is fatal when going straight leaves a safe plan. Live v9 073621: L2, 1.1 s in, early into a bar.
    FLOW_LEVEL_START_GUARD=True

    # v13: no arrow key once a level's time is up or while the board is lost near the end of a level. Live v10
    # 081219: at the L1 -> L2 change (60.0 s) a key went out as the board was cleared and the page scrolled to the
    # leaderboard; the round was lost unsteered. The level clock starts at the first recognised frame of a round
    # (kept by the timing object across controller rebuilds) and restarts on a HUD level change; levels last
    # 30 x (level + 1) s (60, 90, 120, 150, 180 measured). Normal keys are held only after the estimated end of
    # level 1 (its clock is reliable); blind keys from 1 s before the estimated end of any level.
    FLOW_LEVEL_END_GUARD=True
    LEVEL_END_HOLD_S=3.5
    # v19.2: see _process_observation
    # v19.2: see _flow_simple_decide_v19. OFF: it reuses the wall aim, which is a SHORTER lead (a wall turn relies on
    # the server's grace hold), so it sent these keys later, not earlier: sim seeds 104/105/111 died with it on
    # (4 deaths in 18 seeds against 1), all three completed with it off. An early aim needs its own lead target.
    V192_LATE_FATAL_AIM=False
    LATE_FATAL_AIM_V196=True        # v19.6: the late-fatal turn's own earlier lead (see _flow_simple_decide_v19)
    V192_FREEZE_HOLD=True
    V192_FREEZE_LOSS_S=1.5
    V192_FREEZE_HOLD_S=0.8
    # v13: no key once the drawn snake has not moved for more than 2 ticks (dead, or the board is going away).
    # Live v12 085815: two arrow keys went out 0.7-0.9 s after the death, before the board was relocated.
    FLOW_STILL_HEAD=True
    FLOW_STILL_PENDING_V18I=True    # v18.7: a stalled key in flight that turns free here is waited for (see below)
    STILL_PENDING_MAX_S=1.0

    def _flow_still_pending(self,state,now):
        """v18.7 (run1.md section 3): the head has not moved since last_change, the key in flight was sent before it
        stopped (by at most the key latency), at most STILL_PENDING_MAX_S ago, and it turns into a free cell here:
        the server is holding (a stall); the key is not lost and no other key should go."""
        t=self.timing
        if not self.FLOW_STILL_PENDING_V18I or t is None or not t.pending or self.last_change is None:
            return False
        pts=getattr(t,'_pending_time',None)
        return (pts is not None and pts<=self.last_change+max(0.0,(t.latency_ms or 0.0)/1000.0)
                and now-self.last_change<=self.STILL_PENDING_MAX_S
                and self._flow_free_turn(state,t.pending_direction))
    STILL_HEAD_TICKS=2.0        # the next level's board appears ~3 s after the end

    LEVEL_START_LEN=3           # a round starts with a snake this short: the bot was there from the start

    def _flow_level_clock(self,now,state=None):
        t=self.timing
        if t is None:
            return
        lv=self._flow_level()
        if getattr(t,'level_t0',None) is None:
            t.level_t0=t.level_t0_first=now
            t.level_t0_lv=lv or 1
            t.level_t0_hud=lv is not None
            # started mid-round (a long snake on the first frame): the clock does not know the level's start
            t.level_t0_fresh=state is None or len(state.snake)<=self.LEVEL_START_LEN
        elif lv is not None and lv!=getattr(t,'level_t0_lv',lv):
            t.level_t0=now
            t.level_t0_lv=lv
            t.level_t0_hud=True
            t.level_t0_fresh=True

    def _flow_level_over(self,now,early_s=0.0):
        t=self.timing
        if not self.FLOW_LEVEL_END_GUARD or t is None or getattr(t,'level_t0',None) is None:
            return False
        lv=getattr(t,'level_t0_lv',1) or 1
        if early_s<=0 and lv!=1:
            return False
        if lv==1 and not getattr(t,'level_t0_fresh',True):
            return False
        el=now-t.level_t0
        if lv!=1 and getattr(t,'level_t0_hud',False) and t.level_t0>getattr(t,'level_t0_first',t.level_t0):
            el-=2.5                 # a HUD level change comes with the banner, ~3 s before the snake moves
        if lv!=1:
            early_s+=1.0            # ... give or take a second
        dur=30.0*(lv+1)
        return dur-early_s<=el<=dur+self.LEVEL_END_HOLD_S

    @staticmethod
    def _flow_late_fatal(forecast,heading,turn):
        """The turn, landing one cell late, runs into a wall, obstacle or the body."""
        head=forecast.snake[0]
        late=forecast.neighbor(head,heading)
        if late is None or late in forecast.obstacles or late in forecast.snake[:-1]:
            return False            # straight is fatal: the wall-ahead case, the key must go
        nxt=forecast.neighbor(late,turn)
        return nxt is None or nxt in forecast.obstacles or nxt in forecast.snake[:-2]

    # v13: the level-start guard lasts this many tick samples after a round or level start (~1.6 s at 160 ms;
    # the replayed L4 learner of the 596k round settled after 5-6 samples)
    LEVEL_START_SAMPLES=10

    def _flow_seeded(self):
        t=self.timing
        if getattr(t,'_tick',1) is None:
            return True
        n=getattr(t,'level_samples',None)
        if n is None:
            return len(getattr(t,'_arr_samples',()) or ())<3
        return n<self.LEVEL_START_SAMPLES

    # v13: the timing is suspect when 2 of the last 4 landings were early or late, the tick estimate moved by more
    # than 15 % within 1 s, or the mean of the last 6 cell periods differs from the tick by more than 15 %. Then the
    # slack is not trusted: the late- and early-fatal deferrals apply whatever the slack. SUSPECT_NO_HOLD also skips
    # the hold-to-time; it is off: in the simulator the unheld keys missed more often, which kept the timing suspect
    # (long snake, L2: 21.6 s against 25.6 s with the hold kept).
    # Live v12 085815 (the 596k round, L4): 4 of 4 landings off, the tick flipping 122/193 ms, the period 155 ms;
    # the fatal key had 142.6 ms of slack on paper and about -18 ms in truth.
    FLOW_TIMING_SUSPECT=True
    SUSPECT_FRAC=0.15
    # v18.7 (run1.md section 3): a tick or period jump within SPEED_SUSPECT_S of a lightning pickup / expiry is the
    # boost itself (FlowTiming.speed_event_t; with BOOST_END_NOMINAL_V18I the tick is the level's server tick at once),
    # not suspect timing: it held the direct turn of the 143.5 s death and sent the route into the corner pocket
    FLOW_BOOST_SUSPECT_V18I=True
    SPEED_SUSPECT_S=1.5
    SUSPECT_NO_HOLD=False

    def _flow_tick_note(self,now):
        """Keep the tick estimates of the last second (called on every recognised frame)."""
        t=self.timing
        tick=getattr(t,'tick_ms',None) if t is not None else None
        hist=getattr(self,'_flow_tick_hist',None)
        if hist is None:
            from collections import deque
            hist=self._flow_tick_hist=deque(maxlen=64)
        if tick and (not hist or hist[-1][1]!=tick or now-hist[-1][0]>0.25):
            hist.append((now,tick))
        while hist and now-hist[0][0]>1.0:
            hist.popleft()
        return tick,hist

    def _flow_timing_suspect(self,now):
        if not self.FLOW_TIMING_SUSPECT:
            return False
        t=self.timing
        tick,hist=self._flow_tick_note(now)
        if not tick:
            return False
        why=''
        unrel=getattr(t,'unreliable',None)
        if unrel is not None and unrel(now):
            why='stall'             # v16d: a game stall, or the phase not re-anchored since one (FlowTiming.STALL_V16D)
        recent=[r.get('result') for r in (getattr(t,'landings',None) or [])[-4:]]
        if not why and sum(1 for r in recent if r in ('early','late'))>=2:
            why='landings'
        ticks=[k for _t,k in hist]
        if not why and len(ticks)>=2 and max(ticks)>(1.0+self.SUSPECT_FRAC)*min(ticks):
            why='tick'
        pl=getattr(self,'_flow_periods',None) or ()
        per=sum(pl)/len(pl) if len(pl)>=6 else None     # the mean of 6 cell periods (frames quantise each one)
        if not why and per and 0.05<per<0.5 and abs(per*1000.0-tick)>self.SUSPECT_FRAC*per*1000.0:
            why='period'
        sev=getattr(t,'speed_event_t',None)
        if (why in ('tick','period') and self.FLOW_BOOST_SUSPECT_V18I and sev is not None
                and 0.0<=now-sev<=self.SPEED_SUSPECT_S):
            self.flow_suspect_boost_skips=getattr(self,'flow_suspect_boost_skips',0)+1
            why=''
        if why:
            self.flow_timing_suspect=getattr(self,'flow_timing_suspect',0)+1
            self.flow_suspect_why=why
        return bool(why)

    def _flow_defer(self,forecast,heading,turn,now):
        """Reason to go straight instead of sending ``turn`` now, or ''."""
        if self._flow_core() is not None:
            return ''               # v17: the core is the single source of the turn choice
        t=self.timing
        s=t.last_slack_ms
        suspect=self._flow_timing_suspect(now)
        if suspect:
            s=0.0                   # the slack is not trusted
        seeded=self._flow_seeded()
        why=''
        if self.FLOW_LATE_FATAL and s is not None:
            thr=self.LATE_FATAL_SLACK_MS
            if self._flow_speed_active(now):
                thr=max(thr,0.75*(t.tick_ms or 190.0))
            if s<thr and self._flow_late_fatal(forecast,heading,turn):
                why=f'a late landing would be fatal (slack {s:.0f} ms)'
        if not why and self.FLOW_LEVEL_START_GUARD and seeded and (
                self._flow_late_fatal(forecast,heading,turn) or self._flow_early_fatal(forecast,heading,turn)):
            why='level start: an early or late landing would be fatal'
        if not why and suspect and self._flow_early_fatal(forecast,heading,turn):
            why='timing unsteady: an early landing would be fatal'
        if why and suspect and 'unsteady' not in why:
            why+=' (timing unsteady)'
        if not why:
            return ''
        from .planner import advance as _adv
        res=_adv(forecast,heading,growth=1)
        if res is None:
            return ''
        body,_p,ate=res
        nxt=replace(forecast,snake=body,food=forecast.food-{body[0]} if ate else forecast.food)
        alt=self._choose_flow(nxt)
        if alt.direction is None or 'no legal' in (alt.reason or '') or 'max area' in (alt.reason or ''):
            return ''
        self.flow_deferred=getattr(self,'flow_deferred',0)+1
        return why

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
        if self.FLOW_LANDED_HEADING_V18D:
            # v18.3: the forecast takes the heading from neck -> head unless turn_seen: without it the assumed landing
            # was forecast straight on along the OLD heading (sim freeze rounds: "Straight" into the wall)
            cur=replace(cur,direction=d,turn_seen=True)
        else:
            cur=replace(cur,direction=d)
        self._flow_last_good=(cur,now)
        self.flow_blind_assumed=getattr(self,'flow_blind_assumed',0)+1
        return cur

    # ------------------------------------------------------------------ v19: the simple planner
    # Snake v19: one planner (flow_simple.plan) decides every move: powerups, then the
    # food, by the shortest time-aware route; tie-breaks spaced turns > fewer turns > no food before a powerup; tail
    # safety is the only reason to deviate. The controller keeps perception, the item tracker, the timing layer
    # (tick phase, per-level centre aim) and the recorder; it bypasses every older strategy layer (combo / x50 /
    # triple banking, meal timing and guard, SHORT_* routes, corner anchors, pocket holds, lightning margins,
    # waiting and circling, chained keys, fatal re-sends and hold escapes). One key in flight at a time; after each
    # turn the planned cell is kept as a commitment only until the body geometry confirms (or contradicts) it.
    FLOW_SIMPLE_V19=True
    V19_COMMIT_S=1.0                # a commitment older than this is dropped (the geometry decides)
    V19_COMMIT_WAIT=False           # off: holding the next turn until the body shows the last one sent it late (sim)
    V19_SOLID_S=0.35                # an obstacle sprite on a cell the body left less than this ago is a tail ghost (sim: 0.3 s)
    # Turn pairs. When the route's first
    # turn (K1) is followed by a turn on the very next cell, the second key (K2) is tapped PAIR_CHAIN_MIN_S after K1
    # while K1 is still in flight, as a chained key (flow_timing chain_sent: graded at its own cell once K1 lands). The
    # game client holds it until the server confirms K1 and sends it at once, so the server applies it on the next tick
    # (v18 live: 1048 of 1054 chained pairs turned on consecutive cells). v19 sent the next key only after K1 showed on
    # screen (median 186 ms after K1), a tick too late for a consecutive cell at most ticks. K2 is not tapped later
    # than PAIR_CHAIN_MAX_T ticks after K1 (it could miss the tick after K1's); then the pair is dropped and the
    # planner re-plans after the acknowledgement (no pair from that state). No chain on blind or frozen frames.
    PAIR_CHAIN_TP=True
    PAIR_CHAIN_MIN_S=0.05           # K1's least hold (flow_timing.CHAIN_MIN_GAP_S): the game polls isDown per frame
    PAIR_CHAIN_MAX_T=0.9

    # v19.7 N1:
    # a probe replan with no plan and no stop (the level-start hold, the post-freeze catch-up hold, "Straight", "Turn
    # timed") is a healthy board, not a failed adoption: the runtime keeps valid_frames, so the first frame whose
    # decision is a key adopts the probe and sends it on that frame. Before, valid_frames went back to 0 on every such
    # replan and the next frame (the first with a plan) only counted to 1: 15 of 15 level-start turns were decided and
    # never sent (live 192147, 192713, 134551). A maze probe (kind 'maze') keeps the old rule.
    FLOW_ADOPT_V197=True

    # v19.7 N2 FOOD_TAIL_HOLD_V197: the food on the cell beside the tail
    # is read as one more body ring (the drawn tail) for 0.1-0.25 s, about once a minute (192147: 8 episodes, 4 with
    # the target dropped: "no target: follow the tail", and the timed turn lost; at 314.28 the food came back with the
    # head one cell from the turn and the late 'u' was fatal). A food of the last frame that is now the drawn tail,
    # on a cell the snake did not occupy on that frame (so the head never ate it), stays food for up to
    # V197_FOOD_TAIL_S, and that tail cell is dropped from the body (the length estimate, the walk and the planner
    # see the true snake). While held, a drawn body still one ring longer than the true one with its tail beside the
    # food is cut the same way (192147 at 314.249: the misread chain moved on with the snake, tail (10,2)), and the held
    # food cell is not an obstacle (the fading ring sprite read as one at 314.249).
    FOOD_TAIL_HOLD_V197=True
    V197_FOOD_TAIL_S=0.3

    def _v197_food_tail(self,state,now):
        prev=getattr(self,'_v197_ft_prev',None)
        held=getattr(self,'_v197_ft_held',None)      # (food cell, since, the true length then)
        snake=tuple(tuple(c) for c in (state.snake or ()))
        food=frozenset(tuple(c) for c in (state.food or ()))
        out=state

        def adj(a,b):
            return abs(a[0]-b[0])+abs(a[1]-b[1])==1
        if held is not None:
            c,t0,n0=held
            if (now-t0>self.V197_FOOD_TAIL_S or c in food or not snake or snake[0]==c or c in snake[:-1]
                    or len(snake)<3):
                held=None                   # the food is drawn again, eaten, or the hold ran out
            else:
                sn=snake
                if snake[-1]==c or (len(snake)==n0+1 and adj(snake[-1],c)):
                    sn=snake[:-1]           # the ring on the food (or the ring the misread chain still carries)
                out=replace(state,snake=sn,food=food|{c},obstacles=frozenset(state.obstacles)-{c})
                self.flow_v197_food_tail=getattr(self,'flow_v197_food_tail',0)+1
        if held is None and prev is not None and len(snake)>=4 and now-prev[2]<=self.V197_FOOD_TAIL_S:
            pfood,pbody,_=prev
            tail=snake[-1]
            if (tail in pfood and tail not in food and tail not in pbody and tail not in snake[:-1]
                    and snake[0]!=tail and adj(tail,snake[-2])):
                held=(tail,now,len(snake)-1)
                out=replace(state,snake=snake[:-1],food=food|{tail},obstacles=frozenset(state.obstacles)-{tail})
                self.flow_v197_food_tail=getattr(self,'flow_v197_food_tail',0)+1
                self.flow_v197_food_tail_eps=getattr(self,'flow_v197_food_tail_eps',0)+1
        self._v197_ft_held=held
        self._v197_ft_prev=(frozenset(tuple(c) for c in out.food),frozenset(tuple(c) for c in out.snake),now)
        return out

    # v19.7 N3 LATE_FATAL_GUARD_V197 (v195-live2 report; deaths 192147 at 314.29 and 172405): a late-fatal turn (its
    # landing one cell late is fatal) whose lead is already shorter than its late-fatal target by more than a frame
    # is not sent: the route is planned again without this late turn (its first cell blocked, so no plan lands the
    # late copy: straight on to the late-landing cell and the fatal turn there), and when that plan goes straight on
    # here (no key now), or turns the other way here with both its late and early landings free (that key goes out
    # now instead), and reaches its first pickup at most V197_GUARD_EXTRA moves later than the turn's route, it is
    # taken. Otherwise the key goes out as before.
    LATE_FATAL_GUARD_V197=True
    V197_GUARD_EXTRA=10

    def _v197_late_guard(self,p,fb,fhd,fgap,nxt,walk_board,grow,aim_wall,w,hgt,base_obs,foods,its,level,pgrow,wrap,tick,life,
                         soft,clk,skip,surv,changed):
        from . import flow_simple as fs
        t=self.timing
        x=getattr(t,'last_lead_ms',None)
        if x is None or not hasattr(t,'lead_target_ms'):
            return None
        target=t.lead_target_ms(aim_wall,False,True)
        dt=t.frame_ms
        if x>=target-dt:
            return None
        if not p.path:
            return None
        tc=tuple(p.path[0])         # the turn's first cell: blocked, the replan cannot take this turn here
        self.flow_v197_guard_checks=getattr(self,'flow_v197_guard_checks',0)+1

        def cost(q):
            if q.targets and q.path:
                try:
                    return q.path.index(tuple(q.targets[0]))+1
                except ValueError:
                    return len(q.path)
            return None
        c0=cost(p)
        p2=fs.plan(w,hgt,fb,fhd,gap=fgap,obstacles=frozenset(base_obs)|{tc},food=[c for c in foods if c!=tc],
                   items={c:k for c,k in its.items() if c!=tc},level=level,grow=pgrow,wrap=wrap,tick_s=tick,
                   life={c:v for c,v in life.items() if v is not None},soft_walls=soft,clock_left=clk,skip_kinds=skip,
                   survive=surv)
        c2=cost(p2)
        self.flow_v197_guard_last=(c0,c2,p2.direction,p2.mode,p2.safe,p2.reason)
        ok=(p2.direction is not None and p2.direction!=p.direction and p2.safe and p2.mode=='route'
            and c2 is not None and (c0 is None or c2<=c0+self.V197_GUARD_EXTRA))
        if ok and p2.direction!=fhd:
            # the other turn at the same cell: its key goes out now with the same short lead, so it is taken only when
            # its landing one cell late and one cell early are both free
            free=fs._free_step(fb,grow)
            d2=p2.direction
            lc2=walk_board.step(nxt,d2) if nxt is not None else None
            ok=lc2 is not None and free.get(lc2,0)<=2
            if ok and len(fb)>1:
                ec=walk_board.step(fb[1],d2)
                ok=ec is not None and not (ec in set(fb[2:]) and ec!=fb[-1])
                if ok:
                    ec2=walk_board.step(ec,d2)
                    ok=ec2 is not None and free.get(ec2,0)<=1
        if not ok:
            self.flow_v197_guard_sent=getattr(self,'flow_v197_guard_sent',0)+1
            return None
        extra=c2-(c0 if c0 is not None else c2)
        if p2.direction!=fhd:
            self.flow_v197_guard_swaps=getattr(self,'flow_v197_guard_swaps',0)+1
            p2.reason=(f'Late-fatal guard (v19.7): lead {x:.0f} ms < {target:.0f} ms; {p2.direction} instead of '
                       f'{p.direction} (+{extra} moves) · '+p2.reason)
            return p2
        self.flow_v197_guard_holds=getattr(self,'flow_v197_guard_holds',0)+1
        return Decision(None,f'Late-fatal guard (v19.7): lead {x:.0f} ms < {target:.0f} ms; no turn into {tc}, straight on'
                             f' (+{extra} moves) · '+p2.reason,changed)

    # v19.8 HELMET_WRAP_LATE_V198: the decision plans
    # without the helmet's wrap, so a turn at the board edge has no straight cell and counts as a wall turn: the short
    # wall lead (the server holds a late key at a wall) and no late-landing check. With the helmet on there is no hold:
    # a late key wraps the head to the far edge and turns there (070804: 'l' for (8, 0) landed at (8, 13) into the bar
    # (7, 13); 064555: 'd' for (0, 5) at (20, 5) into the bar (20, 6); 034139: the helmet taken ON the turn cell (4, 13),
    # 'r' landed at (4, 0) into the body). While the helmet may be on (soft walls, or a shield eaten by the time the key
    # acts), the late landing is stepped through the wrap; when it is fatal the turn is late-fatal: the late-fatal lead
    # (not the wall lead) and the N3 guard, whose other-turn check also steps through the wrap.
    HELMET_WRAP_LATE_V198=True

    @staticmethod
    def _v198_helmet(soft,edible,left):
        """The helmet may be on when the key acts: soft walls, or a shield eaten on the walk to the turn cell."""
        return bool(soft) or any(k=='shield' and c not in left for c,k in (edible or {}).items())

    @staticmethod
    def _v198_wrap_late(fb,fhd,d,w,hgt,blocked,grow):
        """(late landing fatal, the wrapped straight cell or None when it is fatal itself, the wrap board) of the turn
        ``d`` at ``fb[0]`` whose straight cell is off the board: the late key acts one cell on, through the wrap."""
        from . import flow_simple as fs
        wb=fs.Board(w,hgt,blocked,True)
        nw=wb.step(fb[0],fhd)
        free=fs._free_step(fb,grow)
        if nw is None or free.get(nw,0)>1:
            return True,None,wb                     # straight on through the wrap is fatal itself: no late landing lives
        lc=wb.step(nw,d)
        return (lc is None or free.get(lc,0)>2),nw,wb

    def _tp_note_pair(self,p,fb,kd,w,hgt,wrap,now):
        """At K1's send: the plan's next turn is on the next cell (a turn pair): remember it for the chained K2."""
        self._tp_pair=None
        if not self.PAIR_CHAIN_TP or len(p.path)<2:
            return
        d2=self._v19_dir(tuple(p.path[0]),tuple(p.path[1]),w,hgt,wrap)
        from .flow_simple import OPP
        if d2 is None or d2==kd or d2==OPP[kd]:
            return
        self._tp_pair=dict(d1=kd,c1=tuple(fb[0]),d2=d2,c2=tuple(p.path[0]),nxt=tuple(p.path[1]),t=now,why=p.reason)
        self.flow_tp_pairs=getattr(self,'flow_tp_pairs',0)+1

    def _tp_chain(self,state,now,changed,blind):
        """K1 of a turn pair is in flight: tap K2 now (chained), wait for K1's hold, or drop the pair (None)."""
        pr=getattr(self,'_tp_pair',None)
        if pr is None:
            return None
        t=self.timing
        D1,D2=self._CORE_DIR[pr['d1']],self._CORE_DIR[pr['d2']]
        ts=getattr(t,'_pending_time',None)
        promoted=bool(getattr(t,'pending_promoted',None) and t.pending_promoted())
        if (t.pending_direction is not D1 or ts is None or ts<pr['t']-1e-6 or getattr(t,'_chain',None) is not None
                or promoted):
            self._tp_pair=None              # not our K1 in flight (re-sent, replaced, landed, or already chained)
            return None
        if blind or getattr(state,'display_frozen',False):
            self._tp_pair=None
            self.flow_tp_dropped=getattr(self,'flow_tp_dropped',0)+1
            return None
        el=now-ts
        if el<self.PAIR_CHAIN_MIN_S:
            return Decision(None,f'Turn pair: the chained key for {pr["c2"]} waits for the first key\'s hold',changed)
        T=(t.tick_ms or 190.0)/1000.0
        obs=set(tuple(c) for c in state.obstacles)
        if el>max(self.PAIR_CHAIN_MIN_S+0.03,self.PAIR_CHAIN_MAX_T*T) or pr['c2'] in obs or pr['nxt'] in obs:
            self._tp_pair=None              # too late for the tick after K1's (or the pair's cells changed): re-plan
            self.flow_tp_late=getattr(self,'flow_tp_late',0)+1
            return None
        self._tp_pair=None
        if self.PAIR_CONFIRM_V198:
            self._v198_pair=dict(c1=pr['c1'],d1=pr['d1'],c2=pr['c2'],d2=pr['d2'],nxt=pr['nxt'],t=now,
                                 lim=max(self.V198_PAIR_WAIT_S,self.V198_PAIR_WAIT_T*T))
        if self.PAIR_RESEND_V199:
            self._v199_pair=dict(c1=pr['c1'],d1=pr['d1'],c2=pr['c2'],d2=pr['d2'],nxt=pr['nxt'],t=now)
        self._flow_chain=(D2,pr['c2'])     # command_sent -> timing.chain_sent(planned=c2)
        self._v19_key=(pr['d2'],pr['c2'])
        self.flow_tp_chains=getattr(self,'flow_tp_chains',0)+1
        why=f'Chained turn (turn pair) at {pr["c2"]} · '+pr['why']
        # retry: the dispatcher sends a key equal to the drawn heading (an S pair's K2 is the old heading)
        return self._issue(Plan(D2,(pr['nxt'],),why),why,changed,retry=True)

    # v19.8 PAIR_CONFIRM_V198: K1 'u' for (14, 6) and the chained
    # K2 'l' for (14, 5) were in flight when a misread frame drew the head at (15, 6) heading up: the timing graded K1
    # early, K2 resolved, and the next frame's route key 'u' (379.124) went out behind K2; it turned at (13, 5) into the
    # bar (13, 4). After a chained pair no new key is sent until the drawn body shows both turns (nxt, c2, c1 in a
    # row), or shows the pair broken (a turn cell passed without its turn), or V198_PAIR_WAIT_S / _T ticks passed.
    PAIR_CONFIRM_V198=True
    V198_PAIR_WAIT_S=0.6
    V198_PAIR_WAIT_T=4.0
    PAIR_SHIFT_V199=True        # v19.9: a K1 turn drawn at another cell than c1 ends the pair wait (_v198_pair_wait)

    def _v198_pair_wait(self,body,now):
        """True while a chained turn pair is not yet confirmed by the drawn body (see PAIR_CONFIRM_V198)."""
        pr=getattr(self,'_v198_pair',None)
        if pr is None:
            return False
        c1,c2,nx=pr['c1'],pr['c2'],pr['nxt']
        done=now-pr['t']>pr['lim']
        if not done:
            for i in range(len(body)-2):
                if body[i]==nx and body[i+1]==c2 and body[i+2]==c1:
                    done=True                           # both turns show
                    break
        if not done and c1 in body[1:] and body[body.index(c1)-1]!=c2:
            done=True                                   # K1 did not turn at c1 (late, early or lost): re-plan
        if not done and c2 in body[1:] and body[body.index(c2)-1]!=nx:
            done=True                                   # K2 did not turn at c2
        if not done and self.PAIR_SHIFT_V199 and c1 not in body:
            # v19.9 (sim seed 190 L4): K1 landed a cell late or early, so c1 is never drawn and the checks above
            # never fire; the gate held every key for V198_PAIR_WAIT_S while the head ran into its own body. A d1
            # turn drawn at another cell is K1: the pair is broken, re-plan now.
            for j in range(min(4,len(body)-2)):
                k=body[j+1]
                if (self._v19_dir(k,body[j],99,99,False)==pr.get('d1')
                        and self._v19_dir(body[j+2],k,99,99,False)!=pr.get('d1')
                        and abs(k[0]-c1[0])+abs(k[1]-c1[1])<=1):
                    done=True
                    self.flow_v199_pair_shift=getattr(self,'flow_v199_pair_shift',0)+1
                    break
        if done:
            self._v198_pair=None
            return False
        self.flow_v198_pair_waits=getattr(self,'flow_v198_pair_waits',0)+1
        return True

    def _v19_reset(self):
        self._v198_pair=None
        self._v19_key=None              # (dir 'u'.., planned cell) of the key in flight
        self._v19_commit=None           # (dir, cell, t): acknowledged turn not yet confirmed by the body
        self._v19_cache=None

    @staticmethod
    def _v19_dir(a,b,w,h,wrap):
        dx,dy=b[0]-a[0],b[1]-a[1]
        if wrap:
            if abs(dx)>1:
                dx=-1 if dx>0 else 1
            if abs(dy)>1:
                dy=-1 if dy>0 else 1
        return {(0,-1):'u',(1,0):'r',(0,1):'d',(-1,0):'l'}.get((dx,dy))

    @staticmethod
    def _v19_ahead(head,d,cell,n,w,h,wrap):
        """``cell`` is 1..n steps from ``head`` along ``d``."""
        from .flow_simple import DIRS
        x,y=head;dx,dy=DIRS[d]
        for _ in range(max(0,n)):
            x,y=x+dx,y+dy
            if wrap:
                x,y=x%w,y%h
            if (x,y)==cell:
                return True
        return False

    def _flow_simple_frozen(self,state,now):
        """v19: a display freeze. The decision is made from the last real state (the timing counts the cells since
        its arrival); only a turn whose straight cell is fatal goes out (_flow_simple_decide with blind=True)."""
        last=getattr(self,'_flow_last_good',None)
        t=self.timing
        if not getattr(self,'_flow_seen_move',False) or len(state.snake)<=1:
            return None
        fs=getattr(state,'frozen_s',0.0) or 0.0
        v193=self.FREEZE_NO_DEADRECKON_V193
        if (last is None or fs>self.FROZEN_SURVIVE_S or (not v193 and not getattr(t,'phase_known',False))
                or t.frozen(now) or now-last[1]>self.FROZEN_SURVIVE_S+0.3):
            return None
        if v193 and self.FREEZE_ESCAPE_V195:
            return self._v195_frozen(now)       # v19.5: the run-on head; one escape before a fatal cell only
        if t.pending:
            return Decision(None,'Display frozen · waiting for the key in flight',False)
        if v193:
            return self._v193_frozen(now)
        self.state=last[0]
        dec=self._flow_v2_decide(last[0],now,False,blind=True)
        return replace(dec,reason='Display frozen · '+(dec.reason or ''),stop=False)

    # v19.3: in most
    # display freezes the game itself pauses and resumes where it stopped (180 of 348 v19.1 freezes of 0.3 s or more
    # moved at most 1 cell where 3-6 were due), so a key timed from the dead-reckoned head lands early (225441: the
    # 'l' at the virtual (20,13) landed 2 cells early). While the display is frozen no key goes out from a
    # dead-reckoned position. The one exception: the cell straight ahead of the last REAL head is fatal; the server
    # holds the snake there until a key arrives (v183-live/walls.md), so an escape planned from that real head (no
    # cells ahead) lands on that cell whether the game paused or ran on. The first moving frame re-syncs (the tracker
    # reads the real body; FLOW_JUMP_V18A drops the old phase) and plans again. A board loss with no real frame since
    # the freeze is not dead-reckoned either (_flow_blind is skipped; V192_FREEZE_HOLD holds it).
    FREEZE_NO_DEADRECKON_V193=True

    def _v193_frozen(self,now):
        real=getattr(self,'_v193_real',None) or getattr(self,'_flow_last_good',None)
        st=real[0]
        self.state=st
        self._v193_h0=True
        try:
            dec=self._flow_v2_decide(st,now,False,blind=True)
        finally:
            self._v193_h0=False
        sent=dec.plan is not None and dec.plan.direction is not None and not dec.stop
        if sent:
            self.flow_v193_escapes=getattr(self,'flow_v193_escapes',0)+1
        else:
            self.flow_v193_frozen_holds=getattr(self,'flow_v193_frozen_holds',0)+1
        return replace(dec,reason='Display frozen · '+(dec.reason or ''),stop=False)

    def _v193_no_blind(self):
        """v19.3: no real frame since the last display freeze (a board loss then must not dead-reckon)."""
        if not self.FREEZE_NO_DEADRECKON_V193:
            return False
        fz=getattr(self,'_v192_fz_t',None)
        real=getattr(self,'_v193_real',None)
        return fz is not None and (real is None or real[1]<=fz)

    # v19.4: the game does NOT pause in most display freezes. In 171 of
    # 192 v19.1 freezes of 0.3 s or more the server ran on; on the resume the display fast-forwards the backlog
    # (median 3.8 ticks behind at the first moving frame, 2.8 at +0.1 s, 1.2 at +0.2 s, back to steady by +0.3 s; moves
    # 1-3 after the resume come 0.2-0.4 ticks apart). Keys decided on those frames were timed from a head 1-3 cells
    # behind the server's, with a phase anchored on catch-up arrivals: 11 of the 13 v19.1 class B deaths. For the
    # settle (from the first moving frame to the first steady move, at most V194_SETTLE_MAX_S):
    # - every catch-up move voids the tick anchor (the timing re-anchors on the first steady move only);
    # - the reach of a key sent now is the steady horizon plus the backlog (ticks due since the frozen cell's arrival,
    #   by the pre-freeze phase, minus the cells drawn since): the server may be anywhere up to there (the game ran on
    #   in 171 of 192 freezes; a paused one has no backlog, so the escape below must be free where it lands early);
    # - no route key; a fatal cell inside the reach is escaped at once (no wait, no post_at), with a turn that is
    #   also free where it lands if the game paused instead (the steady horizon).
    POSTFREEZE_RESYNC_V194=True
    V194_MIN_FREEZE_S=0.1           # shorter episodes leave under a tick of backlog
    POSTFREEZE_TICKREL_V196=True    # v19.6: the gate is V196_MIN_FREEZE_TICKS x the tick, still + frame gap (see _v194_begin)
    V196_MIN_FREEZE_TICKS=0.75
    V194_STEADY_FRAC=0.7            # a move this many ticks after the previous drawn move is on the server's grid
    V194_SETTLE_MAX_S=0.5           # backlog p50 0.57 / p90 1.46 ticks at +0.3 s, steady (0.4 / 1.3) by +0.4 s
    V194_MAX_REACH=6
    V194_GLIDE=0.75                 # flow_timing.GLIDE_STRAIGHT
    V194_CATCHUP_FRAC=0.6           # a move sooner than this after the previous one is the display fast-forwarding
    # OFF: count the backlog only after the resume shows a run-on. It delayed the escape by 40-210 ms in 9 of the 11
    # replayed class B windows (the snake is in the server's ~0.3 s hold by then); the game ran on in 89 % of freezes,
    # and a paused game's early escape is still a free turn (_v194_escape_dir checks every cell it can land on)
    V194_RANON_GATE=False

    def _v194_begin(self,state,now):
        """The first moving frame after a display freeze (before FLOW_JUMP_V18A drops the old phase)."""
        fz=getattr(self,'_flow_fz_ep_s',0.0) or 0.0
        t=self.timing
        if t is None:
            return
        T=(t.tick_ms or 190.0)/1000.0
        if self.POSTFREEZE_TICKREL_V196:
            # v19.6: the still measured to this first moving frame (the
            # last frozen frame's frozen_s plus the frame gap) against the tick in force (boosted while the lightning
            # runs): a 0.097 s still at a 119 ms boosted tick left a backlog of a cell, under the flat 0.1 s gate
            lf=getattr(self,'_v192_fz_t',None)
            gap=min(0.1,max(0.0,now-lf)) if lf is not None else 0.0
            if fz+gap<self.V196_MIN_FREEZE_TICKS*T:
                return
            if fz<self.V194_MIN_FREEZE_S:
                self.flow_v196_short_settles=getattr(self,'flow_v196_short_settles',0)+1
        elif fz<self.V194_MIN_FREEZE_S:
            return
        prev=getattr(self,'_v194',None)
        if prev is not None and now-prev['t0']<=self.V194_SETTLE_MAX_S+fz+0.2:
            # a freeze inside the settle: the backlog keeps its pre-freeze date
            prev.update(t0=now,k=0,last=None,fz=prev['fz']+fz)
            self.flow_v194_settles=getattr(self,'flow_v194_settles',0)+1
            return
        try:
            a=t.phase_arrival() if hasattr(t,'phase_arrival') else getattr(t,'_arrival',None)
        except Exception:
            a=None
        ls=getattr(t,'_last_state',None)
        head=ls.snake[0] if ls is not None and ls.snake else None
        self._v194={'t0':now,'a':a,'T':T,'head':head,'cells':0,'k':0,'last':None,'fz':fz,'ranon':False}
        self.flow_v194_settles=getattr(self,'flow_v194_settles',0)+1

    def _v194_after_observe(self,state,now):
        """Count the drawn moves of the settle; void the anchor on catch-up moves, end on the first steady one."""
        s=self._v194
        t=self.timing
        if now-s['t0']>self.V194_SETTLE_MAX_S:
            self._v194=None
            self.flow_v194_timeouts=getattr(self,'flow_v194_timeouts',0)+1
            return
        if not state.snake or s['head'] is None:
            return
        h0,h1=s['head'],state.snake[0]
        if h1==h0:
            return
        c=abs(h1[0]-h0[0])+abs(h1[1]-h0[1])
        if c>4:
            c=1                                         # an edge wrap
        s['cells']+=c
        s['head']=h1
        gap=now-s['last'] if s['last'] is not None else None
        steady=s['k']>=1 and c==1 and gap is not None and gap>=self.V194_STEADY_FRAC*s['T']
        if c>=2 or (s['k']>=1 and gap is not None and gap<self.V194_CATCHUP_FRAC*s['T']):
            s['ranon']=True                             # a jump or a fast-forwarded move: the game ran on
        s['k']+=1
        s['last']=now
        if steady:
            self._v194=None                             # this move's arrival is the fresh anchor
            self.flow_v194_steady=getattr(self,'flow_v194_steady',0)+1
            return
        t._arrival=t._prev_arrival=None                 # a catch-up arrival: no phase from it
        t._arrival_parts=None
        t._planned=t._planned_k=None
        if hasattr(t,'_pf_raw'):
            t._pf_raw=None

    def _v194_backlog(self,now):
        """Cells the server may be ahead of the drawn head (ran on through the freeze), >= 0."""
        s=self._v194
        if self.V194_RANON_GATE and not s.get('ranon'):
            return 0            # no evidence yet that the game ran on (it may have paused: then there is no backlog)
        T=s['T']
        # snapshots due since the frozen cell's snapshot, less the glide (a drawn move shows ~0.75 T after its
        # snapshot): 0 in steady play
        due=(math.floor((now-s['a'])/T-self.V194_GLIDE) if s['a'] is not None
             else int(round(s['fz']/T)))
        return max(0,due-s['cells'])

    def _v194_reach(self,now,h):
        """The walk length for this frame inside the settle, or None outside it."""
        s=getattr(self,'_v194',None)
        if s is None:
            return None
        if now-s['t0']>self.V194_SETTLE_MAX_S:
            self._v194=None
            self.flow_v194_timeouts=getattr(self,'flow_v194_timeouts',0)+1
            return None
        return max(1,min(self.V194_MAX_REACH,max(h,1)+self._v194_backlog(now)))

    def _v194_escape_dir(self,plan,d,board,body,grow,gd,hd0,gap,cm,edible,lo,hh):
        """The escape turn planned at the last free cell (walk ``hh``) must also be free at the cells before it the
        server may be on (walks lo..hh-1); else the other side when that one is; else the plan as it is."""
        from . import flow_simple as fs

        def free_all(dd):
            for n in range(lo,hh+1):
                w=self._v19_walk(board,body,grow,gd,hd0,gap,cm,n,edible)
                if w is None:
                    return False
                b,hd,_g,gr,_f,_l=w
                if dd in (hd,fs.OPP[hd]):
                    return False
                nb=board.step(b[0],dd)
                if nb is None or fs._free_step(b,gr).get(nb,0)>1:
                    return False
            return True
        if d is None or hh<=lo or free_all(d):
            return plan
        sides=[od for od in ('u','r','d','l') if od!=d and free_all(od)]     # (free_all refuses the heading/reverse)
        if self.FREEZE_KEYS_V198 and len(sides)>1:
            w=self._v19_walk(board,body,grow,gd,hd0,gap,cm,hh,edible)
            if w is not None:       # v19.8 (c): the free side with the most room at the farthest reachable cell
                sides.sort(key=lambda od:self._v198_side_room(board,w[0],w[3],od),reverse=True)
        for od in sides:
            self.flow_v194_side_swaps=getattr(self,'flow_v194_side_swaps',0)+1
            return Plan(self._CORE_DIR[od],(),plan.reason+' (v19.4: the side free at every reachable cell)')
        return plan

    # v19.5: in 9 of the 11 v19.1 class B deaths left after v19.4
    # the server head reached a wall, bar or body DURING the display freeze (the game ran on in 171 of 192 freezes) and
    # its ~0.3 s grace hold ran out before the first moving frame; only a key sent during the freeze could save it. While
    # the display is frozen the server head is dead-reckoned from the pre-freeze tick phase and anchor (FlowTiming's
    # phase_arrival, which stays right through a run-on), the key in flight counted as landed at its planned cell and the
    # lightning boost (and its revert) in the tick. ONLY when that head meets a fatal cell by the server's next move is
    # ONE escape sent, posted so that it reaches the server V195_HOLD_AIM_S into the hold at that cell (post_at, as a
    # timed wall turn). Its side must be free at every cell the server may then be on, from the first cell past the
    # key in flight ("paused at the last real head") to the run-on cell; else the side free at the run-on cell (the
    # planner's). Route turns stay forbidden while frozen (v19.3). After the resume the escape is the key in flight for
    # v19.4's settle; no second escape until it shows, is acknowledged, or V195_GUARD_S has passed.
    FREEZE_ESCAPE_V195=True
    AFTER_DEATH_ESCAPE_V196=True    # v19.6: no in-freeze escape later than V196_HOLD_LEFT_S past its aim (see _v195_send)
    V196_HOLD_LEFT_S=0.25           # 0.25 s past the aim (0.12 s into the hold): the key lands ~0.33 s into it, past the measured 0.21-0.27 s hold
    V195_HOLD_AIM_S=0.12            # into the hold (0.21-0.27 s measured + the stop; judge.py models 0.3 s)
    V195_MAX_REACH=10               # cells (a 0.75 s freeze at the boosted L5 tick + the key's lead)
    V195_GUARD_S=0.5                # after the resume: v19.4's settle length

    def _v195_episode(self,now):
        """The freeze episode record (anchor, tick, boost, key in flight), created on its first frozen frame."""
        ep=getattr(self,'_v195_ep',None)
        if ep is not None and now-ep['last']<=0.5:
            ep['last']=now
            return ep
        t=self.timing                       # (a stale record, no resume seen in between: a new episode)
        try:
            a=t.phase_arrival() if hasattr(t,'phase_arrival') else getattr(t,'_arrival',None)
        except Exception:
            a=None
        T=(t.tick_ms or 190.0)/1000.0
        rv=getattr(t,'_speed_revert',None)
        Ts=None
        if rv is not None:
            from .flow_timing import LEVEL_NOMINAL_TICK_MS,BOOST_END_NOMINAL_V18I
            nom=(LEVEL_NOMINAL_TICK_MS.get(int(t.level or 0))
                 if BOOST_END_NOMINAL_V18I and getattr(t,'_level_seen',False) else None)
            Ts=(nom/1000.0) if nom else T*rv[1]
        inflight=None
        if t.pending:
            d=self._CORE_HD.get(t.pending_direction)
            k=getattr(self,'_v19_key',None)
            cell=k[1] if (k is not None and k[0]==d) else getattr(t,'_planned',None)
            inflight=(d,tuple(cell),now) if (d is not None and cell is not None) else None
        ep={'t0':now,'last':now,'a':a,'T':T,'rv':rv,'Ts':Ts,'inflight':inflight,'esc':None,'grid':None}
        self._v195_ep=ep
        self._v199_timed=None
        self.flow_v195_episodes=getattr(self,'flow_v195_episodes',0)+1
        return ep

    def _v195_frozen(self,now):
        t=self.timing
        ep=self._v195_episode(now)
        if ep['esc'] is not None:
            return Decision(None,'Display frozen · in-freeze escape sent (v19.5); no second key',False)
        if ep['a'] is None or (t.pending and ep['inflight'] is None):
            if t.pending:
                return Decision(None,'Display frozen · waiting for the key in flight',False)
            return self._v193_frozen(now)               # no pre-freeze phase: v19.3 (the last real head only)
        real=getattr(self,'_v193_real',None) or getattr(self,'_flow_last_good',None)
        st=real[0]
        self.state=st
        self._v195_on=ep
        try:
            dec=self._flow_v2_decide(st,now,False,blind=True)
        finally:
            self._v195_on=None
        return replace(dec,reason='Display frozen · '+(dec.reason or ''),stop=False)

    def _v195_grid(self,ep):
        """Server move times since the frozen cell's arrival (k = 0..V195_MAX_REACH+1), the boost revert included (the
        tick in flight at the revert is still the fast one: SPEED_EXPIRY_V18C)."""
        g=ep.get('grid')
        if g is None:
            x=ep['a'];g=[x];rv=ep['rv']
            for _ in range(self.V195_MAX_REACH+1):
                x+=ep['T'] if (rv is None or x<rv[0] or ep['Ts'] is None) else ep['Ts']
                g.append(x)
            ep['grid']=g
        return g

    def _v195_lead(self):
        t=self.timing
        try:
            return t.lead_min_ms()/1000.0
        except Exception:
            return max(0.0,(t.latency_ms or 0.0)/1000.0)+0.015

    def _v195_reach(self,now,ep):
        """The walk length: one move past the moves the server has made when a key sent now arrives."""
        g=self._v195_grid(ep)
        lead=self._v195_lead()
        n=sum(1 for x in g[1:] if x<=now+lead)
        return max(1,min(self.V195_MAX_REACH,n+1))

    def _v195_escape_dir(self,plan,d,board,body,grow,gd,hd0,gap,cm,edible,hh,fhd):
        """The escape must be free at every cell the server may be on when it lands: from the first cell past the key
        in flight (the game paused at the last real head) to ``hh`` (it ran on). Else the other side when that one is;
        else the planner's side (free at ``hh``: the run-on case, 89 % of freezes)."""
        from . import flow_simple as fs
        lo=0
        for n in range(hh,-1,-1):
            w=self._v19_walk(board,body,grow,gd,hd0,gap,cm,n,edible)
            if w is None or w[1]!=fhd:
                lo=n+1
                break
        lo=min(lo,hh)

        def free_all(dd):
            for n in range(lo,hh+1):
                w=self._v19_walk(board,body,grow,gd,hd0,gap,cm,n,edible)
                if w is None:
                    return False
                b,hd,_g,gr,_f,_l=w
                if dd in (hd,fs.OPP[hd]):
                    return False
                nb=board.step(b[0],dd)
                if nb is None or fs._free_step(b,gr).get(nb,0)>1:
                    return False
            return True
        if free_all(d):
            self.flow_v195_both=getattr(self,'flow_v195_both',0)+1
            return plan,'safe if paused or ran on'
        sides=[od for od in ('u','r','d','l') if od!=d and free_all(od)]
        if self.FREEZE_KEYS_V198 and len(sides)>1:
            w=self._v19_walk(board,body,grow,gd,hd0,gap,cm,hh,edible)
            if w is not None:       # v19.8 (c): the free side with the most room at the run-on cell
                sides.sort(key=lambda od:self._v198_side_room(board,w[0],w[3],od),reverse=True)
        for od in sides:
            self.flow_v195_side_swaps=getattr(self,'flow_v195_side_swaps',0)+1
            return Plan(self._CORE_DIR[od],(),plan.reason),'other side: safe if paused or ran on'
        self.flow_v195_ranon_only=getattr(self,'flow_v195_ranon_only',0)+1
        return plan,'safe if it ran on only'

    def _v195_send(self,state,now,changed,ep,plan,p,fb,fhd,hh,urgent,board,body,pend,gd,hd0,gap0,cm,edible,fc):
        """v19.5, a frozen frame with the run-on walk planned at ``fb`` (walk ``hh``): the escape, or no key."""
        t=self.timing
        if not urgent:
            # the run-on head meets no fatal cell by the server's next move: no key (route turns wait for a real
            # frame, v19.3)
            self.flow_v195_holds=getattr(self,'flow_v195_holds',0)+1
            return Decision(None,'No key while frozen: the run-on head meets no fatal cell yet (v19.5) · '+p.reason,
                            changed)
        g=self._v195_grid(ep)
        # the fatal move is move hh+1: the server holds the head at fb[0] from g[hh+1]
        target=g[min(hh+1,len(g)-1)]+self.V195_HOLD_AIM_S-self._v195_lead()
        if self.AFTER_DEATH_ESCAPE_V196 and ep.get('esc') is None and self._v196_late_death(body,board,now):
            # v19.6 (deaths.md: 172405 'l' for (15,4), 135611 'r' for (9,6)): the last route key's cell is behind the
            # drawn head with no turn there, and that turn from the drawn head is fatal: it landed late into the
            # bar, the freeze is the death hold (the escapes at 371.47 / 179.79 went into it)
            self.flow_v196_dead_holds=getattr(self,'flow_v196_dead_holds',0)+1
            return Decision(None,'No escape: the last turn key landed late into a fatal cell (death hold) (v19.6) · '
                            +p.reason,changed)
        if (self.AFTER_DEATH_ESCAPE_V196 and ep.get('esc') is None
                and now-target>self.V196_HOLD_LEFT_S):
            # v19.6: a key sent now
            # reaches the server more than the hold after its fatal move: the snake has hit the cell (a death hold
            # the freeze detector cannot tell from a freeze) or the walk is wrong; no escape
            self.flow_v196_dead_holds=getattr(self,'flow_v196_dead_holds',0)+1
            return Decision(None,f'No escape: the server hold at {fb[0]} is over (death hold?) (v19.6) · '+p.reason,
                            changed)
        from .flow_timing import PRECISE_FRAME_MULT
        if target-now>=PRECISE_FRAME_MULT*(t.frame_ms/1000.0):
            self.flow_v195_timed=getattr(self,'flow_v195_timed',0)+1
            if self.PF_GATE_V199:
                # v19.9 B1 (b): keep the escape as it would go out, in case the freeze ends before its time
                try:
                    plan2,why2=self._v195_escape_dir(plan,p.direction,board,body,pend,gd,hd0,gap0,cm,edible,hh,fhd)
                    kd2=self._CORE_HD.get(plan2.direction,p.direction)
                    ep['timed']=dict(kd=kd2,cell=fb[0],target=target,t=now,plan=plan2,why=why2,fc=fc,hd=gd,
                                     hds=(gd,fhd))
                except Exception:
                    self.flow_v199_errors=getattr(self,'flow_v199_errors',0)+1
            return Decision(None,f'Escape at {fb[0]} timed into the server hold (v19.5; {1000*(target-now):.0f} ms)',
                            changed)
        plan,why=self._v195_escape_dir(plan,p.direction,board,body,pend,gd,hd0,gap0,cm,edible,hh,fhd)
        kd=self._CORE_HD.get(plan.direction,p.direction)
        if t.pending and ep.get('inflight') is not None:
            ep['esc_k1']=ep['inflight'][:2]     # v19.8: the escape goes out behind an unconfirmed key (client drop risk)
        if t.pending:
            # the key in flight is taken as landed (its cell is in the walk); the escape becomes the tracked key
            t.clear_pending()
            if getattr(t,'_chain',None) is not None:
                t._chain=None
            self.flow_v195_inflight_landed=getattr(self,'flow_v195_inflight_landed',0)+1
        self.state=fc               # the run-on head and heading: the key sanity checks and command_sent use them
        t.last_horizon=hh
        self._flow_planned=fb[0]
        self._flow_send_cell=fb[0]
        self._flow_pair_plan=None
        self._flow_exit_plan=None
        self._v19_key=(kd,fb[0])
        self._v19_commit=None
        ep['esc']=(kd,fb[0],now)
        self.flow_v19_keys=getattr(self,'flow_v19_keys',0)+1
        self.flow_v195_escapes=getattr(self,'flow_v195_escapes',0)+1
        dec=self._issue(plan,f'In-freeze escape at {fb[0]} into the server hold (v19.5; {why}) · '+p.reason,changed)
        if target>now:
            dec.post_at=target
        return dec

    V196_LATE_KEY_S=1.0

    def _v196_late_death(self,body,board,now):
        """v19.6: the last route key (dir, cell, t) passed unturned, and its turn from the drawn head is fatal."""
        lk=getattr(self,'_v196_lastkey',None)
        if lk is None or body is None or len(body)<3 or board is None:
            return False
        d,P,kt=lk
        if now-kt>self.V196_LATE_KEY_S or P not in body[1:]:
            return False
        i=body.index(P)
        if self._v19_dir(P,body[i-1],99,99,False)==d:
            return False                    # the turn shows at its cell: it landed
        if any(self._v19_dir(body[j+1],body[j],99,99,False)==d for j in range(0,i)):
            return False                    # it turned after its cell (a late but free landing)
        nb=board.step(body[0],d)
        return nb is None or nb in set(body[1:-1])

    def _v195_guarded(self,body,now,state=None):
        """v19.5: after the resume, the in-freeze escape is the key in flight until it shows (or is acknowledged)."""
        g=getattr(self,'_v195_guard',None)
        if g is None:
            return False
        d,P,_ts=g['esc']
        shown=False
        if P in body[1:]:
            i=body.index(P)
            shown=self._v19_dir(P,body[i-1],99,99,False)==d
        if self.FREEZE_KEYS_V198:
            # v19.8: the drawn head sprite turns with the key on the client before the server takes it, so the timing's
            # acknowledgement is no proof here (055304: four keys in 120 ms); the escape shows in the body or the
            # guard times out. An escape sent behind an unconfirmed key K1 was probably dropped by the client (4 of 7
            # live, all deaths): once K1's turn shows, the client sends again, so the key is decided again now.
            if self.RESEND_LIMIT_V199:
                # v19.9 B2 (034629): a catch-up frame drew the escape's turn two cells before its cell; only a turn
                # within a cell of the escape's cell is the escape on screen
                seen=self._v199_turn_near(body,d,P)
            else:
                seen=self._v198_turn_shown(body,d)
            if shown or now>g['until'] or seen:
                self._v195_guard=None
                return False
            k1=g.get('k1')
            if k1 is not None and self._v198_turn_shown(body,k1[0]) and self.RESEND_LIMIT_V199:
                # v19.9 B2: the client probably dropped the escape behind K1: send THE SAME key once (no new
                # decision on a catch-up frame: 030002), and only while its cell is still ahead of the drawn head
                self._v195_guard=None
                self._v199_resend=(d,P,now)
                self.flow_v198_resends=getattr(self,'flow_v198_resends',0)+1
                pf=getattr(self,'_v198_pf',None)
                if pf is not None:
                    pf['ok']=True
                    pf['key']=None
                return False
            if k1 is not None and self._v198_turn_shown(body,k1[0]):
                self._v195_guard=None
                self._v198_resend=now
                self.flow_v198_resends=getattr(self,'flow_v198_resends',0)+1
                pf=getattr(self,'_v198_pf',None)
                if pf is not None:
                    pf['ok']=True
                    pf['key']=None
                return False
            self.flow_v195_guard_holds=getattr(self,'flow_v195_guard_holds',0)+1
            return True
        if now>g['until'] or getattr(self.timing,'acknowledged',0)>g['ack'] or shown:
            self._v195_guard=None
            return False
        self.flow_v195_guard_holds=getattr(self,'flow_v195_guard_holds',0)+1
        return True

    # v19.8 FREEZE_KEYS_V198. (a) For V198_PF_S
    # after a display freeze (V198_PF_MIN_FREEZE_S or longer): no key until one consistent moving frame (the head one
    # cell on from the last drawn head, the body behind it, not a jump, no board loss in the last V198_PF_CLEAN_S) or a
    # head still for V198_PF_STILL_T ticks (a server hold); then one key at a time until its turn shows in the drawn
    # body (or V198_PF_CONFIRM_S / _T ticks): the catch-up frames draw the head sprite turned before the server takes
    # the key, and v19.7 sent a key on each of them (003007, 013943, 030234, 053058, 055304). (b) An in-freeze escape
    # sent behind an unconfirmed key K1 is decided again on the first frame that shows K1's turn (014309, 015452,
    # 031919, 032313, 081233: the client dropped it) instead of being "the key in flight". (c) An escape that must
    # leave the planner's side takes the free side with the most room (003007), not the first in u/r/d/l order.
    FREEZE_KEYS_V198=True
    V198_PF_MIN_FREEZE_S=0.1
    V198_PF_S=1.0
    V198_PF_CLEAN_S=0.1
    V198_PF_STILL_T=0.6
    V198_PF_CONFIRM_S=0.45
    V198_PF_CONFIRM_T=3.0

    # ------------------------------------------------------------------ v19.9
    # B1 PF_GATE_V199: the v19.8 post-freeze gate held the needed turn.
    # (a) "no key until a consistent moving frame" is not applied while a wall, bar or body cell is within
    #     V199_DANGER_CELLS (+ the v19.4 backlog) straight ahead of the drawn head: the decision runs (v19.4 only lets an
    #     urgent escape out on the catch-up frames anyway);
    # (b) an in-freeze escape v19.5 had TIMED (post_at) but the freeze ended first is sent when its time comes, on
    #     the post-freeze frames, a board-loss frame included (145905, 004345, 005353, 012807, 050405, 054103, 060013);
    # (c) "one key at a time" is released at once when the held key is a reversal or the heading itself (it can never
    #     show in the body: 232148).
    PF_GATE_V199=True
    V199_DANGER_CELLS=2
    # B2 RESEND_LIMIT_V199 (class B: 030002, 034629, 004618, 033020): the v19.8 (b) re-send window lets ONE key out and
    # only on a frame that is not a catch-up/jump frame and whose head has not reached the escape cell; a post-freeze
    # "consistent" frame must not draw a turn no key of ours explains (034629: a fake turn on the catch-up frame);
    # under the lightning boost, after an unchained key the next key waits until that key's turn shows in the body
    # (or V199_SPEED_ONEKEY_T ticks), so a target flip-flop cannot send l, d, l, u in 160-240 ms.
    RESEND_LIMIT_V199=True
    V199_SPEED_TICK_S=0.13
    V199_SPEED_ONEKEY_T=3.0
    # B3 TRUE_LEN_V199 (class D: 011624, 045939, 045141): the planner's pending growth also counts (a) a growth run (the
    # drawn tail end still while the head moved >= 2 cells: +min(run - 1, V199_GROW_CAP)), (b) a food that was on the
    # head's cell within V199_FOOD_MEM_S and is gone with no growth seen yet (eaten under the head sprite: +1), and (c)
    # a drawn length below the longest length seen on two consecutive frames in the last V199_LEN_MEM_S (no scissors).
    TRUE_LEN_V199=True
    V199_GROW_CAP=3
    V199_FOOD_MEM_S=0.4
    V199_LEN_MEM_S=1.0
    # B4 PAIR_RESEND_V199 (class F: 021457, 025547, 062838, 023038, 220235): a chained K2 whose pair shows K1 turned but
    # K2 not (its cell passed straight, or the head held at it facing a fatal cell) is lost: the key in flight is
    # cleared so the decision escapes now instead of "Waiting for visual turn acknowledgement" (the U-turn pair rule is
    # flow_simple.PAIR_UTURN_V199).
    PAIR_RESEND_V199=True
    # A3 SURVIVE_COMBO_V199 (220921: x2 combo still open at T10; survive drew no more cards): no T10 survive while the
    # round's combo is open (fewer than three extras eaten, all extra50) and the round was joined from its start.
    SURVIVE_COMBO_V199=True

    def _v199_danger(self,state,body,items):
        """B1: a wall, bar, obstacle sprite or body cell within V199_DANGER_CELLS (+ the v19.4 backlog) straight ahead
        of the drawn head (time-aware body)."""
        if len(body)<2 or state is None:
            return False
        from . import flow_simple as fs
        w,h=state.width,state.height
        wrap=bool(getattr(state,'wrap',False))
        d=self._v19_dir(body[1],body[0],w,h,wrap) or self._CORE_HD.get(state.direction)
        if d is None:
            return False
        n=self.V199_DANGER_CELLS
        s=getattr(self,'_v194',None)
        if s is not None:
            try:
                n+=min(4,self._v194_backlog(self._now))
            except Exception:
                pass
        obs=set(tuple(c) for c in state.obstacles)|{tuple(c) for c,k in (items or {}).items() if k in fs.OBSTACLE_KINDS}
        free=fs._free_step(body,0)
        x,y=body[0];dx,dy=fs.DIRS[d]
        for k in range(1,n+1):
            x,y=x+dx,y+dy
            if wrap:
                x,y=x%w,y%h
            elif not (0<=x<w and 0<=y<h):
                return True
            if (x,y) in obs or free.get((x,y),0)>k:
                return True
        return False

    def _v199_timed_due(self,now,state):
        """B1 (b): the escape v19.5 timed in the freeze, due now; None when there is none (or it is void)."""
        tm=getattr(self,'_v199_timed',None)
        if tm is None:
            return None
        if now-tm['target']>self.V196_HOLD_LEFT_S or now-tm['t']>2.0:
            self._v199_timed=None
            return None
        if state is not None and state.snake and len(state.snake)>1:
            body=tuple(tuple(c) for c in state.snake)
            gd=self._v19_dir(body[1],body[0],state.width,state.height,bool(state.wrap))
            if gd is not None and gd!=tm['hd']:
                self._v199_timed=None           # the drawn snake turned (another key, or our escape landed)
                return None
            if tm['cell'] in body[1:]:
                self._v199_timed=None           # the drawn head is past the escape cell: the hold is over
                return None
        fr=(self.timing.frame_ms/1000.0) if self.timing is not None else 0.033
        if now<tm['target']-0.5*fr:
            return None
        return tm

    def _v199_send_timed(self,tm,now,changed,state):
        """B1 (b): send the stored in-freeze escape (as _v195_send does) and guard it as the key in flight."""
        t=self.timing
        self._v199_timed=None
        if t.pending:
            t.clear_pending()
            if getattr(t,'_chain',None) is not None:
                t._chain=None
        if state is None:
            self.state=tm['fc']
        self._flow_planned=tm['cell']
        self._flow_send_cell=tm['cell']
        self._flow_pair_plan=None
        self._flow_exit_plan=None
        self._v19_key=(tm['kd'],tm['cell'])
        self._v19_commit=None
        self._v196_lastkey=(tm['kd'],tm['cell'],now)
        self._v195_guard={'esc':(tm['kd'],tm['cell'],now),'until':now+self.V195_GUARD_S,
                          'ack':getattr(t,'acknowledged',0),'k1':None,'v199':True}
        self.flow_v19_keys=getattr(self,'flow_v19_keys',0)+1
        self.flow_v199_timed_sent=getattr(self,'flow_v199_timed_sent',0)+1
        dec=self._issue(tm['plan'],f'Post-freeze: the in-freeze escape at {tm["cell"]} timed into the server hold '
                        f'(v19.9; {tm["why"]})',changed)
        if tm['target']>now:
            dec.post_at=tm['target']
        return dec

    def _v199_k2_lost(self,body,now,state):
        """B4: the chained pair's K1 turned and K2 provably did not (its cell passed straight, or the head is held
        at it facing a fatal cell)."""
        pr=getattr(self,'_v198_pair',None) or getattr(self,'_v199_pair',None)
        if pr is None or len(body)<3:
            return False
        c1,c2,nx=pr['c1'],pr['c2'],pr['nxt']
        if now-pr['t']>2.0:
            self._v199_pair=None
            return False
        k1=c1 in body[1:] and body[body.index(c1)-1]==c2
        if not k1:
            return False
        t=self.timing
        T=((t.tick_ms or 190.0)/1000.0) if t is not None else 0.19
        lat=((t.latency_ms or 90.0)/1000.0) if t is not None else 0.09
        if c2 in body[2:] and now-pr['t']>lat+2.0*T:
            i=body.index(c2)
            if all(self._v19_dir(body[j+1],body[j],99,99,False)!=pr['d2'] for j in range(i)):
                return True                     # two cells past K2's cell with no K2 turn (a late K2 turns one past)
        if body[0]==c2:
            if now-pr['t']>lat+1.5*T:
                from . import flow_simple as fs
                d1=pr['d1']
                dx,dy=fs.DIRS[d1]
                a=(c2[0]+dx,c2[1]+dy)
                obs=set(tuple(c) for c in state.obstacles)
                if (not (0<=a[0]<state.width and 0<=a[1]<state.height) or a in obs or a in set(body[1:-1])):
                    return True                 # held at K2's cell facing a fatal cell: K2 never arrived
        return False

    def _v199_resend_key(self,body,now,changed,state):
        """B2: the one re-send of an in-freeze escape dropped behind K1: the same key, while its cell is ahead."""
        d,P,t0=self._v199_resend
        self._v199_resend=None
        if now-t0>0.3 or len(body)<2 or self._v198_turn_shown(body,d):
            return None
        gd=self._v19_dir(body[1],body[0],state.width,state.height,bool(state.wrap))
        if gd is None or d==gd or P in body[1:]:
            return None                         # landed, or its cell is behind the head (the hold is over)
        if P!=body[0] and not self._v19_ahead(body[0],gd,P,6,state.width,state.height,bool(state.wrap)):
            return None
        from .flow_simple import OPP as _OPP
        if d==_OPP[gd]:
            return None
        self._flow_planned=P
        self._flow_send_cell=P
        self._flow_pair_plan=None
        self._flow_exit_plan=None
        self._v19_key=(d,P)
        self._v19_commit=None
        self._v196_lastkey=(d,P,now)
        self.flow_v19_keys=getattr(self,'flow_v19_keys',0)+1
        self.flow_v199_resends=getattr(self,'flow_v199_resends',0)+1
        return self._issue(Plan(self._CORE_DIR[d],(),'re-send'),
                           f'Re-send of the in-freeze escape at {P} (dropped behind the key before it; v19.9)',changed)

    def _v199_turn_near(self,body,d,P,n=3):
        """B2: the drawn body's last ``n`` moves include a turn in direction ``d`` made within one cell of ``P``."""
        for j in range(min(n,len(body)-1)):
            if self._v19_dir(body[j+1],body[j],99,99,False)==d:
                c=body[j+1]
                prev=self._v19_dir(body[j+2],body[j+1],99,99,False) if j+2<len(body) else None
                if prev!=d and abs(c[0]-P[0])+abs(c[1]-P[1])<=1:
                    return True
        return False

    def _v199_speed_cancel(self,kd,now,tick,urgent,wall):
        """B2 (004618, 033020): under the boost, no key back to the heading the last key turned from while that key may
        still be landing (a target flip-flop, not a plan)."""
        if not self.RESEND_LIMIT_V199 or urgent or wall or tick>=self.V199_SPEED_TICK_S:
            return False
        k1=getattr(self,'_v199_k1',None)
        if k1 is None:
            return False
        kd1,pre,kt=k1
        t=self.timing
        lat=((t.latency_ms or 90.0)/1000.0) if t is not None else 0.09
        if now-kt<lat+tick and kd==pre and kd!=kd1:
            self.flow_v199_speed_cancel=getattr(self,'flow_v199_speed_cancel',0)+1
            return True
        return False

    def _v199_fake_turn(self,prev2,prev,head,now):
        """B2: a drawn one-cell turn (prev2 -> prev -> head) that no key of ours in the last 1.2 s explains."""
        if prev2 is None or prev is None:
            return False
        m0=self._v19_dir(prev2,prev,99,99,False)
        m1=self._v19_dir(prev,head,99,99,False)
        if m0 is None or m1 is None or m0==m1:
            return False
        esc=getattr(self,'_v199_esc',None)
        if esc is not None and now-esc[2]<=1.5 and m1==esc[0]:
            P=esc[1]
            # 034629: the catch-up frame drew the escape's turn two cells before its cell (the real turn came later)
            return abs(prev[0]-P[0])+abs(prev[1]-P[1])>=2
        try:
            for kt,kd in self._v196_keys():
                if kd==m1 and -0.05<=now-kt<=1.2:
                    return False
        except Exception:
            return False
        return True

    def _v199_len_observe(self,state,now):
        """B3: the drawn length history, the growth run (tail end still while the head moves) and food memory."""
        sn=state.snake
        if not sn:
            return
        from collections import deque
        n=len(sn)
        L=getattr(self,'_v199_lens',None)
        if L is None or n<=2:
            L=self._v199_lens=deque()
            self._v199_run=0
        L.append((now,n))
        while L and now-L[0][0]>self.V199_LEN_MEM_S:
            L.popleft()
        head,tail=tuple(sn[0]),tuple(sn[-1])
        ph=getattr(self,'_v199_ph',None)
        if ph is not None and head!=ph:
            if tail==self._v199_pt and n>self._v199_pn:
                self._v199_run=getattr(self,'_v199_run',0)+1
            elif tail!=self._v199_pt:
                self._v199_run=0
        self._v199_ph,self._v199_pt,self._v199_pn=head,tail,n
        fm=getattr(self,'_v199_food',None)
        if fm is None:
            fm=self._v199_food={}
        for c in state.food:
            fm[tuple(c)]=(now,n)
        for c in [c for c,v in fm.items() if now-v[0]>self.V199_FOOD_MEM_S]:
            del fm[c]
        self._v199_food_prev=getattr(self,'_v199_food_cur',frozenset())
        self._v199_food_cur=frozenset(tuple(c) for c in state.food)

    def _v199_pend(self,state,body,now,pend):
        """B3: the planner's pending growth with the true length (see TRUE_LEN_V199)."""
        n=len(body)
        if n<=2:
            return pend
        g_len=0
        if now-getattr(self,'_flow_len_scissors_t',-1e9)>self.V199_LEN_MEM_S+0.5:
            L=list(getattr(self,'_v199_lens',()) or ())
            best=0
            for (_t1,n1),(_t2,n2) in zip(L,L[1:]):
                best=max(best,min(n1,n2))
            g_len=max(0,best-n)
        run=getattr(self,'_v199_run',0) or 0
        g_run=min(run-1,self.V199_GROW_CAP) if run>=2 else 0
        g_food=0
        fm=getattr(self,'_v199_food',None) or {}
        cur=getattr(self,'_v199_food_cur',frozenset())
        prv=getattr(self,'_v199_food_prev',frozenset())
        for c in body[:2]:
            v=fm.get(c)
            if v is not None and c not in cur and c not in prv and now-v[0]<=self.V199_FOOD_MEM_S and n<=v[1]:
                g_food=1                        # eaten under the head sprite, no growth drawn yet
                break
        out=max(pend,g_len)+max(g_run,g_food)
        if out>pend:
            self.flow_v199_len_adds=getattr(self,'flow_v199_len_adds',0)+1
        return out

    def _v198_turn_shown(self,body,d,n=3):
        """The drawn body's last ``n`` moves include one in direction ``d``."""
        for j in range(min(n,len(body)-1)):
            if self._v19_dir(body[j+1],body[j],99,99,False)==d:
                return True
        return False

    def _v198_pf_start(self,state,now):
        fz=getattr(self,'_flow_fz_ep_s',0.0) or 0.0
        if fz<self.V198_PF_MIN_FREEZE_S:
            return
        head=state.snake[0] if state.snake else None
        self._v198_pf={'t0':now,'until':now+self.V198_PF_S,'ok':False,'key':None,'prev':None,'still':(head,now)}
        self.flow_v198_pf=getattr(self,'flow_v198_pf',0)+1

    def _v198_pf_observe(self,state,now):
        pf=self._v198_pf
        if now>pf['until'] and pf['key'] is None:
            self._v198_pf=None
            return
        if not state.snake:
            return
        head=state.snake[0]
        prev,pf['prev']=pf['prev'],head
        if pf['ok']:
            return
        lost=getattr(self,'_v198_lost_t',None)
        clean=lost is None or now-lost>=self.V198_PF_CLEAN_S
        if head!=pf['still'][0]:
            pf['still']=(head,now)
        elif clean:
            T=((self.timing.tick_ms or 190.0)/1000.0) if self.timing is not None else 0.19
            if now-pf['still'][1]>=self.V198_PF_STILL_T*T:
                pf['ok']=True                           # a still head: the server hold (no catch-up to misread)
                return
        prev2=pf.get('prev2')
        if head!=prev:
            pf['prev2']=prev
        if (prev is not None and head!=prev and clean and abs(head[0]-prev[0])+abs(head[1]-prev[1])==1
                and (len(state.snake)==1 or tuple(state.snake[1])==tuple(prev))    # a head alone: level start
                and not getattr(state,'jumped',False) and not getattr(state,'display_frozen',False)):
            if self.RESEND_LIMIT_V199 and self._v199_fake_turn(prev2,prev,head,now):
                self.flow_v199_fake_turns=getattr(self,'flow_v199_fake_turns',0)+1
                return                                  # v19.9 B2: a turn no key of ours explains (034629)
            pf['ok']=True

    def _v198_pf_sent(self,direction,now):
        pf=self._v198_pf
        if now>pf['until']+0.05:
            return
        d={'up':'u','right':'r','down':'d','left':'l'}.get(getattr(direction,'value',direction))
        if d is None:
            return
        T=((self.timing.tick_ms or 190.0)/1000.0) if self.timing is not None else 0.19
        pf['key']=(d,now,max(self.V198_PF_CONFIRM_S,self.V198_PF_CONFIRM_T*T))

    def _v198_pf_gate(self,body,now,state=None,items=None):
        """The reason no key goes out on this post-freeze frame, or None (see FREEZE_KEYS_V198)."""
        pf=getattr(self,'_v198_pf',None)
        if pf is None:
            return None
        rs=getattr(self,'_v198_resend',None)
        if rs is not None and now-rs<0.15:
            return None                                 # (b): decided again now that K1 shows
        k=pf['key']
        if k is not None:
            d,t0,lim=k
            from .flow_simple import OPP as _OPP
            gd=self._v19_dir(body[1],body[0],99,99,False) if len(body)>1 else None
            if self._v198_turn_shown(body,d) or now-t0>lim:
                pf['key']=None
            elif self.PF_GATE_V199 and gd is not None and d==_OPP[gd]:
                pf['key']=None                          # v19.9 B1 (c): a reversal never shows in the body
                self.flow_v199_pf_rev=getattr(self,'flow_v199_pf_rev',0)+1
            else:
                self.flow_v198_pf_holds=getattr(self,'flow_v198_pf_holds',0)+1
                return 'Post-freeze: one key at a time, the last one\'s turn is not in the body yet (v19.8)'
        if now>pf['until']:
            self._v198_pf=None
            return None
        if not pf['ok']:
            if self.PF_GATE_V199 and state is not None and self._v199_danger(state,body,items):
                # v19.9 B1 (a): a fatal cell close ahead: no wait for a clean frame (v19.4 escapes urgently only)
                self.flow_v199_pf_danger=getattr(self,'flow_v199_pf_danger',0)+1
                return None
            self.flow_v198_pf_waits=getattr(self,'flow_v198_pf_waits',0)+1
            return 'Post-freeze: no key until a consistent moving frame (v19.8)'
        return None

    def _v198_side_room(self,board,b,gr,od):
        """(tail reachable, region) after one move ``od`` from the walk state (body ``b``, growth ``gr``)."""
        from . import flow_simple as fs
        r=fs.simulate(board,b,gr,[od],{})
        if r is None:
            return (False,-1)
        nb,ngr,_e=r
        try:
            ok,reg,_ts=fs.room(board,nb,ngr,od,fs._gap_after(fs.MIN_TURN_GAP,None,od))
        except Exception:
            return (False,-1)
        return (bool(ok),reg)

    def _v195_resume(self,now):
        """The first moving frame after a freeze: the episode ends; an escape sent in it is guarded."""
        ep=getattr(self,'_v195_ep',None)
        self._v195_ep=None
        if ep is not None and ep.get('esc') is not None:
            self._v199_esc=ep['esc']            # v19.9 B2: the fake-turn check (_v199_fake_turn)
            self._v195_guard={'esc':ep['esc'],'until':now+self.V195_GUARD_S,
                              'ack':getattr(self.timing,'acknowledged',0),'k1':ep.get('esc_k1')}
        elif self.PF_GATE_V199 and ep is not None and ep.get('timed') is not None:
            self._v199_timed=ep['timed']        # v19.9 B1 (b): sent when its time comes (_v199_timed_due)
            self.flow_v199_timed_handover=getattr(self,'flow_v199_timed_handover',0)+1

    # v19.1: True = turns 3 moves apart while the tick is under 130 ms (flow_simple.gap_for_tick). Off: replayed on the
    # live L4 death window it turned a 6-move route into 14 (321.63 s); a gap-2 turn missed at a boosted tick lands one
    # cell late (+2 moves), cheaper than the planned detours.
    V19_FAST_GAP=False
    V191_HOLD_PHASE_RESET=True      # v19.1: restart the tick-phase fit after a key sent into the server's hold
    V19_SOFT_WALL_S=8.0             # v19.1: after a helmet pickup, walls count as soft (no forced turn) this long

    def _flow_simple_decide(self,state,now,changed,blind,items):
        """v19.1: the v19 decision with the turn spacing the key pipeline can execute at the current tick."""
        from . import flow_simple as fs
        t=self.timing
        tick_s=((t.tick_ms or 190.0)/1000.0) if t is not None else None
        n=fs.gap_for_tick(tick_s) if self.V19_FAST_GAP else 2
        self.flow_v19_gap=n
        if fs.FREE_PAIR_TP and not self.PAIR_CHAIN_TP:
            # v19.7: turn pairs are planned only with their chained second key (turnpair report: without it only
            # 74-93 % of pairs land at normal speed, 14-47 % boosted)
            fs._set_free_pair(False)
            try:
                with fs.turn_gap(n):
                    return self._flow_simple_decide_v19(state,now,changed,blind,items)
            finally:
                fs._set_free_pair(True)
        with fs.turn_gap(n):
            return self._flow_simple_decide_v19(state,now,changed,blind,items)

    def _flow_simple_decide_v19(self,state,now,changed,blind,items):
        from . import flow_simple as fs
        t=self.timing
        if not hasattr(self,'_v19_commit'):
            self._v19_reset()
        if not state.snake:
            return Decision(None,'No snake',changed)
        if self.RESTART_GATE_V1910 or self.RESTART_LOG_V1910:
            dec=self._v1910_restart(state,now,changed,blind)
            if dec is not None:
                return dec
        w,hgt=state.width,state.height
        wrap=False      # v19: the helmet's wrap is never planned with (it ends without notice: sim seed 106 L3)
        hd_of=self._CORE_HD
        # ---- the key in flight: wait for it; when it resolves, keep its cell as a commitment
        v195=getattr(self,'_v195_on',None)      # v19.5: a frozen frame: the run-on head (its episode record)
        if v195 is None and not blind:
            if self.TRUE_LEN_V199:
                self._v199_len_observe(state,now)
            if self.PF_GATE_V199 and getattr(self,'_v199_timed',None) is not None:
                tm=self._v199_timed_due(now,state)
                if tm is not None:
                    return self._v199_send_timed(tm,now,changed,state)
            if (self.PAIR_RESEND_V199 and t.pending and len(state.snake)>2
                    and self._v199_k2_lost(tuple(tuple(c) for c in state.snake),now,state)):
                # v19.9 B4: the chained K2 provably did not land: no longer the key in flight; decide (escape) now
                t.clear_pending()
                if getattr(t,'_chain',None) is not None:
                    t._chain=None
                self._v198_pair=None
                self._v199_pair=None
                self._tp_pair=None
                self.flow_v199_k2_lost=getattr(self,'flow_v199_k2_lost',0)+1
        if t.pending and v195 is None:
            if self.PAIR_CHAIN_TP:
                dec=self._tp_chain(state,now,changed,blind)
                if dec is not None:
                    return dec
            return Decision(None,'Waiting for visual turn acknowledgement',changed)
        if self.PAIR_CHAIN_TP:
            self._tp_pair=None
            self._flow_chain=None           # a chained key decided but never sent is not queued behind a later key
            # v19.7: no key in flight here, so a chained key (turn pair K2) has landed or is gone. Its flight record
            # (_flow_note_chain_flight) is expired only by the v18 path's _flow_chain_in_flight, which v19 never
            # calls: stale, it made _flow_no_reverse block every later key opposite to K2 (sim seed 128 L2: 'r' at
            # the top wall blocked by a 6 s old chained 'l'; 5 wall deaths in 50 seeds)
            self._flow_chain_flight=None
        body=tuple(tuple(c) for c in state.snake)
        if v195 is None and self.PAIR_CONFIRM_V198 and self._v198_pair_wait(body,now):
            return Decision(None,'Turn pair: no new key until both turns show (v19.8)',changed)
        if v195 is None and self.FREEZE_ESCAPE_V195 and self._v195_guarded(body,now,state):
            return Decision(None,'In-freeze escape (v19.5) not on screen yet: it is the key in flight; no second key',
                            changed)
        if v195 is None and self.RESEND_LIMIT_V199 and getattr(self,'_v199_resend',None) is not None:
            dec=self._v199_resend_key(body,now,changed,state)
            if dec is not None:
                return dec
        if v195 is None and self.FREEZE_KEYS_V198:
            why=self._v198_pf_gate(body,now,state,items)
            if why is not None:
                return Decision(None,why,changed)
        gd=self._v19_dir(body[1],body[0],w,hgt,bool(state.wrap)) if len(body)>1 else None
        td=hd_of.get(state.direction) if state.direction is not None else None
        ts=bool(getattr(state,'turn_seen',False))
        if gd is None:
            gd=td
        if v195 is not None and t.pending:
            # v19.5: the key in flight counts as landed at its planned cell (it did in all 9 replayed windows)
            cm=v195['inflight']
        else:
            key=self._v19_key
            if key is not None:
                self._v19_key=None
                if td==key[0] or gd==key[0]:
                    self._v19_commit=(key[0],key[1],now)
            cm=self._v19_commit
        if cm is not None:
            k,P,t0=cm
            if now-t0>self.V19_COMMIT_S or P in body[1:]:
                cm=None                                     # passed (the body shows what happened) or too old
            elif P!=body[0] and not self._v19_ahead(body[0],gd,P,(t.max_horizon or 8)+2,w,hgt,wrap):
                cm=None
            if v195 is None or not t.pending:
                self._v19_commit=cm
        if not ts and td is not None and gd is not None and td!=gd and td!=fs.OPP[gd]:
            # the drawn heading is ahead of the body: only our own acknowledged turn explains it
            if cm is None or cm[0]!=td:
                self.flow_v19_unconfirmed=getattr(self,'flow_v19_unconfirmed',0)+1
                return Decision(None,'Heading not confirmed by the body yet; waiting',changed)
        hd0=td if ts and td is not None else gd
        # ---- the planning board
        items=dict(items or {})
        level=self._flow_level()
        if level is None:
            lv=getattr(t,'level',None)
            level=lv if isinstance(lv,int) and lv>0 else None
        # an obstacle sprite on a cell the body left less than V19_SOLID_S ago is the tail's fading ghost, not a wall
        # (the walk read it as a fatal cell ahead and sent late keys: sim seed 104)
        obs_now=frozenset(tuple(c) for c in state.obstacles)-frozenset(items)
        vac=getattr(self,'_v19_vacated',None) or {}
        if not blind:
            pb=getattr(self,'_v19_prev_body',None)
            if pb:
                bs=set(body)
                for c in pb:
                    if c not in bs:
                        vac[c]=now
            vac={c:t0 for c,t0 in vac.items() if now-t0<self.V19_SOLID_S and c not in set(body)}
            self._v19_vacated=vac
            self._v19_prev_body=body
        base_obs=frozenset(c for c in obs_now if c not in vac)
        walk_block=set(base_obs)|{c for c,k in items.items() if k in fs.OBSTACLE_KINDS}
        walk_board=fs.Board(w,hgt,walk_block-set(body),wrap)
        edible={tuple(c):'food' for c in state.food}
        for c,k in items.items():
            if k not in fs.OBSTACLE_KINDS:
                edible[c]=k
        pend=self._flow_hidden() if self.FLOW_HIDDEN else 0
        if self.FLOW_LENGTH_EST:
            pend=max(pend,getattr(self,'flow_length_gap',0) or 0)
        if self.TRUE_LEN_V199 and v195 is None and not blind:
            pend=self._v199_pend(state,body,now,pend)
        van=self._flow_vanished_ahead(state)
        for c in van:
            edible.setdefault(c,'food')
        self.flow_hidden_tail=pend
        gap0=fs.start_gap(body,gd,walk_board)
        # ---- where a key sent now acts: walk the drawn state h cells (the commitment applied at its cell)
        h=t.prepare(now)
        v193=bool(getattr(self,'_v193_h0',False))
        if v193:
            h=0                 # v19.3: frozen display: the last real head, no dead-reckoned cells
        if v195 is not None:
            h=self._v195_reach(now,v195)        # v19.5: the server's run-on moves by the time a key sent now arrives
        h_steady=h
        v194=None
        if not v193 and not blind and self.POSTFREEZE_RESYNC_V194:
            v194=self._v194_reach(now,h)        # v19.4: inside the post-freeze settle: every cell the server may be on
            if v194 is not None:
                h=v194
        self._flow_h=h
        walk=None;hh=h
        while hh>=0:
            walk=self._v19_walk(walk_board,body,pend,gd,hd0,gap0,cm,hh,edible)
            if walk is not None:
                break
            hh-=1
        if walk is None:
            return Decision(None,'No forecast: straight is fatal at once; no key',changed)
        urgent=hh<h
        fb,fhd,fgap,fgrow,forced,left=walk
        grow=fgrow+sum(1 for c in van if c in left)
        if forced is not None:
            # the forecast cell is our committed turn's cell: a key now would replace it
            return Decision(None,f'Turn at {fb[0]} in progress; no key',changed)
        tick=((t.tick_ms or 190.0)/1000.0)
        tr=getattr(self,'flow_item_tracker',None)
        life={}
        for c,k in items.items():
            try:
                life[c]=tr.remaining(c,now) if tr is not None else None
            except Exception:
                life[c]=None
        its={c:k for c,k in left.items() if k!='food'}
        its.update({c:k for c,k in items.items() if k in fs.OBSTACLE_KINDS})     # freeze / unknown / barrier sprites
        foods=[c for c,k in left.items() if k=='food' and c in set(tuple(x) for x in state.food)]
        if blind and self.FLOW_BLIND_UNION and v195 is None:
            # blind: the snake may have grown in the gap; the tail cells the walk dropped stay occupied (unseen body)
            base_obs=base_obs|(frozenset(body)-frozenset(fb))
        # v19.1: the helmet may be on (border seen, or taken less than its longest effect ago): walls wrap, so a turn
        # at a wall is not a forced (grace-held) turn for the planner
        soft=bool(state.wrap)
        if not soft and tr is not None:
            try:
                ss=getattr(tr,'shield_since',None)
                soft=bool(tr.active('shield',now) or (ss is not None and now-ss<self.V19_SOFT_WALL_S))
            except Exception:
                soft=False
        # v19.2 (flow_simple.LEVEL_END_MEAL_V192): the level clock, only near the end (the plan cache stays warm)
        clk=self._v192_clock_left(now,level)
        if clk is not None and clk>fs.end_meal_w()+8.0:
            clk=None
        clk=self._v1912_clock(clk)
        # v19.6: the round's combo / triple state (flow_combo.RoundScore196)
        self._v1910_len=len(fb)+grow
        skip,surv=self._v196_modes(its)
        pgrow=grow
        if self.POSTMEAL_MARGIN_V196:
            mt=getattr(self,'_v196_meal_t',None)
            if mt is not None and 0.0<=now-mt<=self.V196_MEAL_MARGIN_TICKS*tick:
                # v19.6 (134239: the body grew one more than planned after a meal and
                # the route re-entered its own U at exactly the tail margin): the plans right after a meal count one
                # more cell of growth (the tail frees a tick later everywhere, the end check included)
                pgrow=grow+1
                self.flow_v196_meal_margin=getattr(self,'flow_v196_meal_margin',0)+1
        # v19.10 (flow_simple.BOOST_STRICT_V1910 / BOOST_FB_LATE_V1910): the lightning is on
        boost=bool((fs.BOOST_STRICT_V1910 or fs.BOOST_FB_LATE_V1910) and self._flow_speed_active(now))
        careful=bool(self.CAREFUL_T10_V1910 and self.PLAY_ON_V199 and not surv and self._v1910_t10())
        # v19.13: the post-T10 play-on plans (flow_simple plan(playon=True)); inert while PLAY_ON_V199 is off
        playon=bool(self.PLAYON_SAFE_V1913 and self.PLAY_ON_V199 and not surv and self._v1910_t10())
        ffirst=bool(self.FOOD_FIRST_V1913 and not surv and self._v1913_pre_t1())
        ck=(fb,fhd,fgap,pgrow,frozenset(its.items()),frozenset(foods),base_obs,level,wrap,soft,
            None if clk is None else round(clk,1),skip,surv,boost,careful,playon,ffirst)
        cache=self._v19_cache
        if cache is not None and cache[0]==ck:
            p=cache[1]
        else:
            p=fs.plan(w,hgt,fb,fhd,gap=fgap,obstacles=base_obs,food=foods,items=its,level=level,grow=pgrow,
                      wrap=wrap,tick_s=tick,life={c:v for c,v in life.items() if v is not None},soft_walls=soft,
                      clock_left=clk,skip_kinds=skip,survive=surv,boost=boost,careful=careful,playon=playon,
                      po_strict=self.PLAYON_STRICT_V1913,food_first=ffirst)
            if skip and any(k in skip for k in its.values()):
                if getattr(p,'forced_skip',False):
                    self.flow_v196_forced_x10=getattr(self,'flow_v196_forced_x10',0)+1
                    rs=self._v196_round()
                    if rs is not None:
                        rs.forced_x10+=1
                else:
                    p.reason='combo x50 open: extra10 left (v19.6) · '+p.reason
            self._v19_cache=(ck,p)
            self._v19_note(p,fb,fhd,now)
        fc=replace(state,snake=fb,direction=self._CORE_DIR[fhd],food=frozenset(foods),turn_seen=False,
                   obstacles=frozenset(state.obstacles)|base_obs)
        self.flow_forecast=fc
        if p.direction is None:
            return Decision(Plan(None,(),p.reason),'No legal move ('+p.reason+'); no key',changed)
        plan=Plan(self._CORE_DIR[p.direction],tuple(p.path),p.reason)
        if p.direction==fhd:
            return Decision(None,'Straight · '+p.reason,changed)
        nxt=walk_board.step(fb[0],fhd)
        wall=nxt is None or fs._free_step(fb,grow).get(nxt,0)>1     # straight on from the turn cell is fatal
        if v195 is not None:
            return self._v195_send(state,now,changed,v195,plan,p,fb,fhd,hh,urgent,walk_board,body,pend,gd,hd0,gap0,
                                   cm,edible,fc)
        if cm is not None and self.V19_COMMIT_WAIT and not urgent and not wall:
            # the last turn is not yet confirmed by the body: plan, but send the next turn after the confirmation
            return Decision(None,f'Turn at {fb[0]} waits for the last turn to show · '+p.reason,changed)
        if v193 and not wall:
            return Decision(None,'No key while frozen: straight on from the last real head is free (v19.3) · '
                            +p.reason,changed)
        if v194 is not None:
            if not urgent and not wall:
                # v19.4: the display is still fast-forwarding the server's backlog; the drawn head is behind the server
                # and the catch-up cell changes give no tick phase: no route key until a fresh steady move anchors it
                self.flow_v194_holds=getattr(self,'flow_v194_holds',0)+1
                return Decision(None,'Post-freeze catch-up: no key until a steady move gives the tick phase (v19.4) · '
                                +p.reason,changed)
            # a fatal cell inside the reach: escape now (the server holds the snake at a wall or bar until a key
            # arrives); the turn must also be free where it lands if the game paused (a cell or more earlier)
            plan=self._v194_escape_dir(plan,p.direction,walk_board,body,pend,gd,hd0,gap0,cm,edible,
                                        min(h_steady,hh),hh)
        if blind and not wall and not urgent:
            self.flow_v19_blind_waits=getattr(self,'flow_v19_blind_waits',0)+1
            return Decision(None,'No key on a blind frame (planned turn waits for a real frame) · '+p.reason,changed)
        early=False
        if len(fb)>1:
            ec=walk_board.step(fb[1],p.direction)       # the turn one cell early (from the cell before)
            early=ec is None or (ec in set(fb[2:]) and ec!=fb[-1])
            if not early:                                # or the cell after it (an early landing into a pocket)
                ec2=walk_board.step(ec,p.direction)
                early=ec2 is None or fs._free_step(fb,grow).get(ec2,0)>1
        aim_wall=wall
        late_fatal=False
        if self.LATE_FATAL_AIM_V196 and not wall and not early and nxt is not None:
            # v19.6 (172405: 'l' for (15,4) landed 8 ms late at (15,3), into the
            # bar (14,3)): a turn whose one-cell-late landing is fatal and early landing is not gets its own lead,
            # flow_timing.lead_target_ms(late_fatal=True): the open lead + LEAD_LATE_FATAL_EXTRA_MS (V192's reused
            # the wall lead T - 10 ms, which is shorter than the open lead)
            lc=walk_board.step(nxt,p.direction)
            if lc is None or fs._free_step(fb,grow).get(lc,0)>2:
                late_fatal=True
                self.flow_v196_late_aims=getattr(self,'flow_v196_late_aims',0)+1
        if self.V192_LATE_FATAL_AIM and not wall and not early and nxt is not None:
            # v19.2 (deaths.md class C: 7 deaths were a turn landing one cell late into a bar beside the turn cell,
            # straight on free; e.g. 051817 at 536.7, 'r' at (1,8) landed (1,9) into the bar (2,9)): the turn one
            # cell late is fatal, one cell early is not: aim early in the window as for a wall ahead
            lc=walk_board.step(nxt,p.direction)
            if lc is None or fs._free_step(fb,grow).get(lc,0)>2:
                aim_wall=True
                self.flow_v192_late_aims=getattr(self,'flow_v192_late_aims',0)+1
        g_nxt,g_board=nxt,walk_board
        if (self.HELMET_WRAP_LATE_V198 and nxt is None and not early and len(fb)>1
                and self._v198_helmet(soft,edible,left)):
            lf,nw,wb=self._v198_wrap_late(fb,fhd,p.direction,w,hgt,walk_board.blocked,grow)
            if lf:
                late_fatal=True
                aim_wall=False      # no server hold at the wall with the helmet: the late-fatal lead, not the wall's
                g_nxt,g_board=nw,wb
                self.flow_v198_wrap_late=getattr(self,'flow_v198_wrap_late',0)+1
        if not urgent and not v193 and v194 is None and (t.should_wait(now,wall_ahead=aim_wall,early_fatal=early) if early
                                        else t.should_wait(now,wall_ahead=aim_wall,late_fatal=True) if late_fatal
                                        else t.should_wait(now,wall_ahead=aim_wall)):
            sl=t.last_slack_ms
            return Decision(None,f'Turn timed for {fb[0]} '+(f'(slack {sl:.0f} ms)' if sl is not None
                                                             else '(waiting for the tick phase)'),changed)
        if self.LATE_FATAL_GUARD_V197 and late_fatal and not urgent and not v193 and v194 is None:
            g=self._v197_late_guard(p,fb,fhd,fgap,g_nxt,g_board,grow,aim_wall,w,hgt,base_obs,foods,its,level,pgrow,wrap,
                                    tick,life,soft,clk,skip,surv,changed)
            if isinstance(g,Decision):
                return g
            if g is not None:
                p=g                 # the other turn here, whose late and early landings are both free
                plan=Plan(self._CORE_DIR[p.direction],tuple(p.path),p.reason)
        kd=self._CORE_HD.get(plan.direction,p.direction) if v194 is not None else p.direction
        if self._v199_speed_cancel(kd,now,tick,urgent,wall):
            return Decision(None,'Lightning: no cancel key while the last key may be landing (v19.9) · '+p.reason,
                            changed)
        self._v199_k1=(kd,fhd,now)
        self._flow_planned=fb[0]
        self._flow_send_cell=fb[0]
        self._flow_pair_plan=None
        self._flow_exit_plan=None
        self._v19_key=(kd,fb[0])
        self._v196_lastkey=(kd,fb[0],now)     # v19.6 AFTER_DEATH_ESCAPE_V196
        self._v19_commit=None
        if not v193 and v194 is None and not blind and kd==p.direction:
            self._tp_note_pair(p,fb,kd,w,hgt,wrap,now)      # turn pairs: K2 goes out chained (PAIR_CHAIN_TP)
        self.flow_v19_keys=getattr(self,'flow_v19_keys',0)+1
        if v194 is not None:
            self.flow_v194_escapes=getattr(self,'flow_v194_escapes',0)+1
        dec=self._issue(plan,('Escape from the last real head (v19.3) · ' if v193 else
                              'Post-freeze escape (v19.4) · ' if v194 is not None else
                              'Late key · ' if urgent else '')+p.reason,changed)
        if urgent and self.V191_HOLD_PHASE_RESET and t is not None and hasattr(t,'_pf_raw'):
            # v19.1: a late key acts on the server's hold at a fatal cell, and the server's tick schedule restarts
            # from that move. The old cell arrivals no longer give the phase: restart the fit from the next move
            # (sim seed 101 L4: the next key went out 43 ms early by the pre-hold phase and turned into a bar).
            t._pf_raw=None
            self.flow_v191_phase_resets=getattr(self,'flow_v191_phase_resets',0)+1
        pd=getattr(t,'post_deadline',None)
        if pd is not None and not urgent and not v193 and v194 is None:
            dec.post_at=pd(now)
        return dec

    V192_CLOCK_STALE_S=3.0

    def _v192_clock_left(self,now,level=None):
        """v19.2: the level clock left, s, from the HUD hint (None = unknown). The hint already counts down from its
        last read (flow_hud); when it goes blank, the last value keeps counting down for V192_CLOCK_STALE_S (same
        level only)."""
        hint=getattr(self,'flow_hud_hint',None) or {}
        tl=hint.get('time_left') if isinstance(hint,dict) else None
        if isinstance(tl,(int,float)) and not isinstance(tl,bool) and 0.0<=tl<=200.0:
            self._v192_tl=(float(tl),now,level)
            t=getattr(self,'timing',None)
            if self.CLOCK_FALLBACK_V196 and t is not None:
                t._v196_end=(level,now+float(tl),now)       # rides on the timing (kept across probes)
            return float(tl)
        st=getattr(self,'_v192_tl',None)
        if st is not None:
            v,t0,lv=st
            if lv!=level or now-t0>self.V192_CLOCK_STALE_S:
                self._v192_tl=None
            else:
                return max(0.0,v-(now-t0))
        if self.CLOCK_FALLBACK_V196:
            return self._v196_clock_fallback(now,level)
        return None

    # v19.6 (plan.md section 4.2): a blank HUD clock never disables the level-end guard. First the level end from the
    # last HUD clock reading of this level (any age), else the level start (timing.level_t0, _flow_level_clock) and
    # the level's length 30 (L + 1) s (live L1-L4: 63.0/93.0/123.0/153.0 s between level starts, p50 of 124 rounds,
    # banner included), counted early by V196_CLOCK_MARGIN_S (the guard starts early rather than late).
    CLOCK_FALLBACK_V196=True
    V196_CLOCK_MARGIN_S=1.0
    V196_BANNER_S=2.5               # a HUD level change shows with the banner, this long before the snake moves

    def _v196_clock_fallback(self,now,level=None):
        t=getattr(self,'timing',None)
        if t is None:
            return None
        end=getattr(t,'_v196_end',None)
        if end is not None:
            lv,te,tr=end
            if (level is None or lv is None or lv==level) and now<=te+2.0 and now-tr<=200.0:
                self.flow_v196_clock_hud=getattr(self,'flow_v196_clock_hud',0)+1
                return max(0.0,te-now)
        t0=getattr(t,'level_t0',None)
        if t0 is None:
            return None
        lv=getattr(t,'level_t0_lv',None) or 1
        if level is not None and lv!=level:
            return None
        if lv==1 and not getattr(t,'level_t0_fresh',True):
            return None             # joined level 1 mid-way: its start is unknown
        el=now-t0
        if lv!=1 and getattr(t,'level_t0_hud',False) and t0>getattr(t,'level_t0_first',t0):
            el-=self.V196_BANNER_S
        left=30.0*(lv+1)-el-self.V196_CLOCK_MARGIN_S
        if left<-2.0:
            return None
        self.flow_v196_clock_start=getattr(self,'flow_v196_clock_start',0)+1
        return max(0.0,left)

    # ------------------------------------------------------------------ v19.6: the round's score state
    # COMBO50_V196 (plan.md section 4.1): while the round's x50 combo is open (fewer than three extras eaten, all
    # extra50), every extra10 is an obstacle for the planner (left to expire after 8.0 s; food is eaten meanwhile, it
    # draws no card while the extra10 holds the slot). Eaten only when no plan leaving it is safe; the combo is then
    # dead. Once it fired ("done") or died, extra10s are normal targets.
    # T10_SURVIVE_V196 (section 4.4): after the round's 10th triple, food and the other items are no longer targets
    # (each point is worth 1/59,049 of one before it); the snake keeps its length and follows its tail. Triples stay
    # targets (a miscount must not cost one). The level clock runs on regardless of meals (levels are timed).
    # The state (flow_combo.RoundScore196) rides on the round's flow_planner (kept across probe controllers: level
    # changes, recoveries; a new round builds a new planner), else on the controller.
    COMBO50_V196=True
    T10_SURVIVE_V196=True
    # v19.9 D1 PLAY_ON_V199 (2026-12-17): no T10 survive mode. After the
    # 10th triple the planner keeps taking every item and food on the shortest clean route (lightning included); the
    # safety left is the planner's own: the tail (or the room) still reachable after each meal, the late/early landing
    # checks, and the tail chase only while no safe target exists. The level-end no-meal guard and the extra10 combo
    # skip (scoring rules) stay. Off: v19.6-v19.9 T10 survive (SURVIVE_TAKE / SURVIVE_COMBO / SURVIVE_MARGIN /
    # SURVIVE_LATE apply there only).
    PLAY_ON_V199=False       # D1 gate (freeze model, 100 seeds): 66/100 completed on vs 77/100 off -> off
    # v19.10 CAREFUL_T10_V1910 (with PLAY_ON_V199): after the round's 10th triple the plans are made with
    # flow_simple plan(careful=True): every leg avoids turns that must land on their exact tick (one cell late or early
    # fatal) and turn pairs, when another path exists, and the fallback ranks late-safe / open moves first (the v19.9
    # survive margin). The targets are the normal ones (food, lightning, every item).
    CAREFUL_T10_V1910=True        # inert while PLAY_ON_V199 is off
    # v19.10 PLAYON_MAXLEN_V1910 (with PLAY_ON_V199; 0 = off): after T10 the food is a target only while the snake is
    # shorter than this (T10 survive above it, back to food V1910_MAXLEN_HYST cells shorter).
    PLAYON_MAXLEN_V1910=30        # sim E7: cap 30 best (25: 39, 40: 39, 30: 40 of 50 freeze model); inert while PLAY_ON is off
    # v19.13 PLAYON_SAFE_V1913 (with PLAY_ON_V199): after T10 the plans are flow_simple play-on plans (plan(playon=True),
    # see PO_STRICT_V1913 / PO_SLACK_V1913 / PO_FB_LATE_V1913 / PO_APPROACH_V1913); inert while PLAY_ON_V199 is off
    PLAYON_SAFE_V1913=True
    FOOD_FIRST_V1913=True         # v19.13: before T1, "food, then the item" when the food is on the way (flow_simple)
    PLAYON_STRICT_V1913='both'    # vision keys land early or late: the strict legs refuse both copies ('' = none)
    V1910_MAXLEN_HYST=3
    # POSTMEAL_MARGIN_V196: plans within V196_MEAL_MARGIN_TICKS ticks
    # of a meal (the food set changed) count one more cell of growth (see _flow_simple_decide_v19).
    # OFF: sim 50 seeds, same completion (43/50), mean 11.61M -> 9.99M; superseded by flow_simple.SELFTRAP_V196
    # (ROUTE_MARGIN/SAFE_MARGIN apply the tick margin on every route, not only after meals).
    POSTMEAL_MARGIN_V196=False
    V196_MEAL_MARGIN_TICKS=6.0
    # OUTSIDE_INPUT_LOG_V196 (deaths.md class E, 171228): a drawn turn with no bot key of its direction in the
    # V196_OUTSIDE_KEY_S before it is logged as a recorder event "outside_input" (diagnostics only, no behaviour)
    OUTSIDE_INPUT_LOG_V196=True
    V196_OUTSIDE_KEY_S=1.5

    def _v196_round(self):
        host=self.flow_planner if self.flow_planner is not None else self
        rs=getattr(host,'round196',None)
        if rs is None:
            from .flow_combo import RoundScore196
            rs=RoundScore196()
            try:
                host.round196=rs
            except Exception:
                self.round196=rs
                rs=self.round196
        return rs

    def _v196_keys(self):
        host=self.flow_planner if self.flow_planner is not None else self
        ks=getattr(host,'keys196',None)
        if ks is None:
            from collections import deque
            ks=deque(maxlen=16)
            try:
                host.keys196=ks
            except Exception:
                self.keys196=ks
                ks=self.keys196
        return ks

    def _v196_outside(self,state,now):
        """OUTSIDE_INPUT_LOG_V196: a drawn one-cell turn with no bot key of its direction shortly before it."""
        sn=state.snake
        prev=getattr(self,'_v196_head',None)
        self._v196_head=sn[0] if sn else None
        if not sn or prev is None or sn[0]==prev:
            return
        dx,dy=sn[0][0]-prev[0],sn[0][1]-prev[1]
        d={(0,-1):'u',(1,0):'r',(0,1):'d',(-1,0):'l'}.get((dx,dy))
        last=getattr(self,'_v196_mv',None)
        self._v196_mv=d
        if d is None or last is None or d==last or {d,last} in ({'u','d'},{'l','r'}):
            return
        for kt,kd in self._v196_keys():
            if kd==d and 0.0<=now-kt<=self.V196_OUTSIDE_KEY_S:
                return
        self.flow_v196_outside=getattr(self,'flow_v196_outside',0)+1
        try:
            from . import decision_rec
            rec=decision_rec.recorder()
            if rec is not None and getattr(rec,'t0',None) is not None:
                rec.event('outside_input',cell=list(sn[0]),frm=list(prev),dir=d,was=last,
                          note='a drawn turn with no bot key of its direction in the last %.1f s (v19.6)'
                          %self.V196_OUTSIDE_KEY_S)
        except Exception:
            pass

    def _v196_update(self,state,items,now,it):
        if self.OUTSIDE_INPUT_LOG_V196:
            try:
                self._v196_outside(state,now)
            except Exception:
                self.flow_v196_errors=getattr(self,'flow_v196_errors',0)+1
        if not (self.COMBO50_V196 or self.T10_SURVIVE_V196):
            return
        try:
            rs=self._v196_round()
            hint=getattr(self,'flow_hud_hint',None) or {}
            sc=hint.get('score') if isinstance(hint,dict) else None
            taken=tuple(getattr(it,'taken',None) or ())[-8:]
            rs.update(now,items,state.snake,self._flow_level(),sc,taken)     # items: this frame's detection
        except Exception:
            self.flow_v196_errors=getattr(self,'flow_v196_errors',0)+1

    # v19.10 RESTART_GATE_V1910 (end the run quicker when the
    # score is low at the first triple): flow_combo.RoundScore196.restart_verdict at flow_combo.RESTART_THR_V1910 (the
    # one threshold: 300 default, 500 best-single-game board, 150 summed board). "abandon": steer into the nearest
    # wall, bar or body cell (the server holds a fatal move <= 0.3 s, then the round ends) and let the normal death ->
    # "Incepe din nou" restart start the next game. With the helmet on, walls wrap: only bars and the body count.
    # RESTART_LOG_V1910: the verdict is computed and counted (flow_v1910_restart_*) even with the gate off.
    RESTART_GATE_V1910=True       # gate_on sim (100-119): verdict -> death median 1.07 s, max 4.9 s (helmet)
    RESTART_LOG_V1910=True
    # v19.12 RESTART_STICKY_KEEP_V1912: live v19.10 had no wrong abandon (13 verdicts,
    # every s0 equal to the HUD x3 step; the kept 20.85M round re-logged the same "keep" at each level change), but the
    # gate must never act after the first-triple verdict: a kept round stays kept for the rest of the game.
    RESTART_STICKY_KEEP_V1912=True

    def _v1910_restart(self,state,now,changed,blind):
        """v19.10: the restart gate. Returns a Decision while the round is being abandoned, else None."""
        try:
            from . import flow_combo as fc
            rs=self._v196_round()
            verdict,proj,why=rs.restart_verdict(self._v1910_thr())
        except Exception:
            self.flow_v1910_errors=getattr(self,'flow_v1910_errors',0)+1
            return None
        if self.RESTART_STICKY_KEEP_V1912:
            self._v1912_sticky_clear(state)
        if verdict is None:
            return None
        if self.RESTART_STICKY_KEEP_V1912:
            # v19.12: the verdict latch below is per Controller, and a recovery builds a new one that asks the round
            # object again. A round once kept (by this planner, i.e. this game) is never abandoned later, even if the
            # round object was reset by a misread (a HUD level 1 mid-round restarts its T1 search). A fresh game on
            # the same planner (level 1, a snake of at most 4, the HUD score below 10) clears it.
            host=self.flow_planner if self.flow_planner is not None else self
            if verdict=='keep':
                try:
                    host._v1912_kept=True
                except Exception:
                    self._v1912_kept=True
            elif getattr(host,'_v1912_kept',False) or getattr(self,'_v1912_kept',False):
                self.flow_v1912_sticky_keep=getattr(self,'flow_v1912_sticky_keep',0)+1
                verdict,why='keep','kept earlier this round (v19.12); now: '+why
        if getattr(self,'_v1910_verdict',None) is None:
            self._v1910_verdict=(verdict,proj,why,now)
            setattr(self,'flow_v1910_restart_'+verdict,1)
            try:
                from . import decision_rec
                rec=decision_rec.recorder()
                if rec is not None and getattr(rec,'t0',None) is not None:
                    rec.event('restart_gate',verdict=verdict,proj=proj,why=why,
                              gate=bool(self.RESTART_GATE_V1910))
            except Exception:
                pass
        verdict,proj,why,t0=self._v1910_verdict
        if verdict!='abandon' or not self.RESTART_GATE_V1910:
            return None
        self.flow_v1910_abandon_frames=getattr(self,'flow_v1910_abandon_frames',0)+1
        self._v199_timed=None                       # no scheduled escape key
        tag=f'Restart gate (v19.10): {why}; ending the round'
        if blind or getattr(self,'_v195_on',None) is not None:
            return Decision(None,tag+' · no key on a blind / frozen frame',changed)
        t=self.timing
        if t is not None and t.pending:
            return Decision(None,tag+' · key in flight',changed)
        body=tuple(tuple(c) for c in state.snake)
        if len(body)<2:
            return Decision(None,tag,changed)
        w,hgt=state.width,state.height
        gd=self._v19_dir(body[1],body[0],w,hgt,bool(state.wrap))
        if gd is None:
            gd=self._CORE_HD.get(state.direction) if state.direction is not None else None
        if gd is None:
            return Decision(None,tag+' · heading unknown',changed)
        soft=bool(state.wrap)
        tr=getattr(self,'flow_item_tracker',None)
        if not soft and tr is not None:
            try:
                ss=getattr(tr,'shield_since',None)
                soft=bool(tr.active('shield',now) or (ss is not None and now-ss<self.V19_SOFT_WALL_S))
            except Exception:
                pass
        obst=frozenset(tuple(c) for c in (state.obstacles or ()))
        d,k,cells=self._v1910_crash_dir(w,hgt,body,gd,obst,soft)
        if d is None:
            self.flow_v1910_no_crash=getattr(self,'flow_v1910_no_crash',0)+1
            return Decision(None,tag+' · no fatal cell in reach yet (helmet / open board): straight on',changed)
        if d==gd:
            return Decision(None,tag+f' · straight on into a fatal cell in {k} moves',changed)
        self.flow_v1910_crash_keys=getattr(self,'flow_v1910_crash_keys',0)+1
        return self._issue(Plan(self._CORE_DIR[d],tuple(cells),tag),tag+f' · turn {d}: fatal cell in {k} moves',
                           changed)

    def _v1912_clock(self,clk):
        """v19.12 (flow_simple.END_MEAL_TIGHT_V1912): no level clock for the level-end meal guard once the round's
        10 triples are spent (RoundScore196.t10()): no triple is left to be wiped, and an extra is worth nothing."""
        from . import flow_simple as fs
        if clk is None or not fs.END_MEAL_TIGHT_V1912:
            return clk
        try:
            if self._v196_round().t10():
                self.flow_v1912_t10_noguard=getattr(self,'flow_v1912_t10_noguard',0)+1
                return None
        except Exception:
            self.flow_v196_errors=getattr(self,'flow_v196_errors',0)+1
        return clk

    def _v1912_sticky_clear(self,state):
        """v19.12 RESTART_STICKY_KEEP_V1912: forget a kept verdict when a fresh game shows on the same planner."""
        host=self.flow_planner if self.flow_planner is not None else self
        if not (getattr(host,'_v1912_kept',False) or getattr(self,'_v1912_kept',False)):
            return
        if not self._v1912_fresh_game(state):
            return
        try:
            host._v1912_kept=False
        except Exception:
            pass
        self._v1912_kept=False
        self.flow_v1912_sticky_cleared=getattr(self,'flow_v1912_sticky_cleared',0)+1

    def _v1912_fresh_game(self,state):
        """Level 1, a snake of at most LEVEL_START_LEN+1 cells and the HUD score below 10: a new game."""
        try:
            hint=getattr(self,'flow_hud_hint',None) or {}
            sc=hint.get('score') if isinstance(hint,dict) else None
            return (self._flow_level()==1 and state is not None and len(state.snake or ())<=self.LEVEL_START_LEN+1
                    and isinstance(sc,int) and not isinstance(sc,bool) and 0<=sc<10)
        except Exception:
            return False

    def _v1910_thr(self):
        """v19.10: the restart threshold: settings.json snake_restart_threshold, else flow_combo.RESTART_THR_V1910
        (read once per controller, i.e. once per round)."""
        thr=getattr(self,'_v1910_thr_v',None)
        if thr is None:
            from . import flow_combo as fc
            thr=fc.RESTART_THR_V1910
            try:
                from .appinfo import snake_restart_threshold
                v=snake_restart_threshold()
                if v is not None:
                    thr=v
            except Exception:
                pass
            self._v1910_thr_v=thr
        return thr

    @staticmethod
    def _v1910_crash_dir(w,hgt,body,gd,obst,soft,avoid=()):
        """v19.10: the move that reaches a fatal cell (wall unless ``soft``, bar, body still there) soonest: straight
        on (no key) or a turn (counted from the worse of its on-time and one-cell-late landings, +1). Returns
        (direction or None, moves, cells). v19.13 ``avoid``: cells the way there must not cross (Script mode: the
        triple that decided the abandon at its spawn is left on the board); a way through one is not a candidate."""
        D={'u':(0,-1),'r':(1,0),'d':(0,1),'l':(-1,0)}
        O={'u':'d','d':'u','l':'r','r':'l'}
        n=len(body)
        occ={c:n-i for i,c in enumerate(body)}          # a body cell stays occupied this many more ticks

        def step(c,d):
            x,y=c[0]+D[d][0],c[1]+D[d][1]
            if soft:
                return (x%w,y%hgt)
            return (x,y) if 0<=x<w and 0<=y<hgt else None

        def fatal(c,k):
            return c is None or c in obst or occ.get(c,0)>k

        def run(start,d,k0):
            c=start;cells=[]
            for k in range(k0,k0+w+hgt+2):
                c=step(c,d)
                if fatal(c,k):
                    return k,cells
                if c in avoid:
                    return None,cells
                cells.append(c)
            return None,cells

        best=(None,None,[])
        ks,cs=run(body[0],gd,1)
        if ks is not None:
            best=(gd,ks,cs)
        c1=step(body[0],gd)
        for d in D:
            if d in (gd,O[gd]):
                continue
            k_on,cells=run(body[0],d,1)
            if k_on is None:
                continue
            if c1 is not None and not fatal(c1,1):
                k_late,_=run(c1,d,2)
                if k_late is None:
                    continue
                k_on=max(k_on,k_late)
            if best[1] is None or k_on+1<best[1]:
                best=(d,k_on+1,cells)
        return best

    def _v1913_pre_t1(self):
        """v19.13 FOOD_FIRST_V1913: the round's first triple is not eaten yet (RoundScore196)."""
        try:
            rs=self._v196_round()
            return bool(rs is not None and rs.t1 is None and rs.triples_eaten==0)
        except Exception:
            return False

    def _v1910_t10(self):
        """v19.10: the round's 10th triple is in (RoundScore196.t10)."""
        try:
            rs=self._v196_round()
            return bool(rs is not None and rs.t10())
        except Exception:
            return False

    def _v196_modes(self,its):
        """(skip kinds, survive) for this plan."""
        if not (self.COMBO50_V196 or self.T10_SURVIVE_V196):
            return frozenset(),False
        try:
            rs=self._v196_round()
            skip=frozenset({'extra10'}) if (self.COMBO50_V196 and rs.skip_extra10()) else frozenset()
            surv=bool(self.T10_SURVIVE_V196 and not self.PLAY_ON_V199 and rs.t10())
            if self.T10_SURVIVE_V196 and self.PLAY_ON_V199 and self.PLAYON_MAXLEN_V1910 and rs.t10():
                # v19.10: play on (food too) while the snake is short; at PLAYON_MAXLEN_V1910 the food stops (the
                # v19.6-v19.9 survive rules: items, lightning included, are still taken) until it is
                # V1910_MAXLEN_HYST shorter again (a scissors pickup)
                n=getattr(self,'_v1910_len',0) or 0
                cap=self.PLAYON_MAXLEN_V1910
                was=getattr(self,'_v1910_capped',False)
                capped=n>=cap or (was and n>cap-self.V1910_MAXLEN_HYST)
                self._v1910_capped=capped
                if capped:
                    surv=True
                    self.flow_v1910_capped=getattr(self,'flow_v1910_capped',0)+1
            if surv and self.SURVIVE_COMBO_V199 and rs.combo=='open' and not rs.late:
                surv=False      # v19.9 A3: the x2 combo can still fire: keep eating (cards are drawn by meals)
                self.flow_v199_combo_open=getattr(self,'flow_v199_combo_open',0)+1
        except Exception:
            self.flow_v196_errors=getattr(self,'flow_v196_errors',0)+1
            return frozenset(),False
        return skip,surv

    def _v19_walk(self,board,body,grow,gd,hd0,gap,cm,n,edible):
        """The drawn state moved ``n`` cells: straight on (``hd0`` first), turning at the commitment's cell.
        Returns (body, heading, gap, grow, forced dir or None, edibles left) or None on a collision."""
        from . import flow_simple as fs
        b=body;hd=hd0;prev=gd;left=dict(edible);used=cm is None
        for _ in range(n):
            d=hd
            if not used and b[0]==cm[1]:
                d=cm[0];used=True
            r=fs.simulate(board,b,grow,[d],left)
            if r is None:
                return None
            b,grow,eaten=r
            for _s,c,_k in eaten:
                left.pop(c,None)
            gap=fs._gap_after(gap,prev,d)
            prev=hd=d
        forced=cm[0] if (not used and b[0]==cm[1]) else None
        return b,hd,gap,grow,forced,left

    def _v19_note(self,p,fb,fhd,now):
        """The recorder's planner fields (core17 stats / mode / reason, flow_core_dec.keys = the turn schedule)."""
        core=self._flow_core()
        if core is not None:
            try:
                core.stats['calls']=core.stats.get('calls',0)+1
                core.last_mode=p.mode
                core.last_detail=p.reason
                core.last_ms=p.ms
                core.last_candidates=[[self._CORE_NAME[p.direction],[len(p.path),p.turns,0],p.mode+' *']] \
                    if p.direction else []
            except Exception:
                pass
        try:
            from .flow_core import CoreDecision
            keys=[];prev=fhd;cur=fb[0]
            for c in p.path:
                d=self._v19_dir(cur,c,self.state.width if self.state else 21,self.state.height if self.state else 14,
                                bool(getattr(self.state,'wrap',False)))
                if d is not None and d!=prev:
                    keys.append((cur,d,False))
                prev=d or prev;cur=c
            tgt=p.targets[0] if p.targets else None
            kind=p.kinds[0] if p.kinds else None
            self.flow_core_dec=CoreDecision(p.direction,None,list(p.path),keys,p.mode,p.reason,target=tgt,kind=kind,
                                            ms=p.ms)
            self._flow_core_dec_t=now
            self.flow_item_target=(tgt,kind) if tgt is not None and kind!='food' else None
            tr=getattr(self,'flow_item_tracker',None)
            if tr is not None:
                tr.target=tgt if kind!='food' else None
        except Exception:
            pass

    def _flow_v2_decide(self,state,now,changed,blind=False):
        """Snake v2: plan on every frame from the cell where a key sent now lands, time the send."""
        self._flow_send_cell=None           # v18.2 (1c): the turn cell of a timed route key sent on this frame
        self._flow_fatal_cand=self._flow_first_cand=None
        if not blind and state.snake:
            # v18.2 (3a, 3b, timing #4a): the drawn head's cell and since when it is there; moves after a freeze
            if getattr(self,'_flow_dw_head',None)!=state.snake[0]:
                if getattr(self,'_flow_dw_head',None) is not None and getattr(self,'_flow_pf_moves',0)>0:
                    self._flow_pf_moves-=1
                self._flow_dw_head,self._flow_dw_since=state.snake[0],now
        if not changed and self.last_change is not None and now-self.last_change>self.stale_timeout:
            return Decision(None,"Board stopped moving; input stopped",stop=True)
        if changed:
            if self.last_change is not None:
                elapsed=now-self.last_change
                self.period=elapsed if self.period is None else self.period*.75+elapsed*.25
                ls=self.last_snake
                if (self.FLOW_TIMING_SUSPECT and not blind and ls and state.snake
                        and abs(ls[0][0]-state.snake[0][0])+abs(ls[0][1]-state.snake[0][1])==1):
                    pl=getattr(self,'_flow_periods',None)
                    if pl is None:
                        from collections import deque
                        pl=self._flow_periods=deque(maxlen=6)
                    pl.append(elapsed)
            self.last_snake,self.last_change=state.snake,now
        t=self.timing
        if (self.FLOW_STILL_HEAD and not self.FLOW_SIMPLE_V19 and not blind and not changed
                and self.last_change is not None and t is not None):
            T=max(t.tick_ms or 0.0,(self.period or 0.0)*1000.0,150.0)/1000.0
            if now-self.last_change>self.STILL_HEAD_TICKS*T and not (hasattr(t,'frozen') and t.frozen(now)):
                if self._flow_still_pending(state,now):
                    # v18.7 (run1.md section 3): the key in flight was sent before the head stopped, and it turns
                    # into a free cell here: the server is holding (a stall), the key is not lost; no other key
                    self.flow_still_pending=getattr(self,'flow_still_pending',0)+1
                    return Decision(None,'Head still: the key in flight turns here; waiting',changed)
                if self.FLOW_FATAL_NO_WAIT_V18 and self._flow_straight_fatal(state):
                    # v18.1: an overdue key in flight is sent again (sim seed 147 L4: the l after a resume never
                    # landed and the still-head rule refused to repeat it until the grace hold ran out)
                    dec=self._flow_fatal_turn(state,changed,'Fatal cell ahead while the head is still: turn now',
                                              allow_pending=self._flow_pending_overdue(now))
                    if dec is not None:
                        return dec
                self.flow_still_holds=getattr(self,'flow_still_holds',0)+1
                return Decision(None,'Head has not moved for 2 ticks; no key',changed)
        if not blind:
            self._flow_level_clock(now,state)
            if self.FLOW_TIMING_SUSPECT:
                self._flow_tick_note(now)
            if self._flow_level_over(now):
                self.flow_level_end_holds=getattr(self,'flow_level_end_holds',0)+1
                return Decision(None,'Level time is up; no key (an arrow key would scroll the page)',changed)
        if blind:
            items=getattr(self,'flow_items_seen',None) or {}
        else:
            if self.FOOD_TAIL_HOLD_V197:
                state=self._v197_food_tail(state,now)           # v19.7 N2: food beside the tail read as the tail
            self._flow_last_good=(state,now)
            self._v193_real=(state,now)                         # v19.3: the last real (drawn, moving) state
            self._flow_last_pg=(self._flow_progress(),now)      # v18.3 (C6b)
            items=self._flow_items_update(state,now)
            self._flow_vanish_update(state,now)
            self._flow_score_update(state)
            if self.FLOW_LENGTH_EST:
                self.flow_length_gap=self._flow_length_update(state,now)
            self._flow_stalemate_update(state,now)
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
        state=self._flow_plan_state(state,items,now,blind)
        if (self.FLOW_LEVEL_START_V18 and len(state.snake)<=2 and not getattr(self,'_flow_seen_move',True)
                and not self._flow_straight_fatal(state)):
            self.flow_level_start_holds=getattr(self,'flow_level_start_holds',0)+1
            return Decision(None,'Level start: no key until the head moves',changed)
        if self.FLOW_SIMPLE_V19:
            return self._flow_simple_decide(state,now,changed,blind,items)
        if (t.pending and self.FLOW_FATAL_NO_WAIT_V18 and self._flow_straight_fatal(state)
                and not self._flow_free_turn(state,t.pending_direction)):
            dec=self._flow_fatal_turn(state,changed,'Fatal cell ahead and the key in flight cannot turn here: turn now')
            if dec is not None:
                return dec
        if (t.pending and self.FLOW_FATAL_FIRST_V18C and self.FLOW_FATAL_NO_WAIT_V18 and not blind and state.snake
                and getattr(t,'_chain',None) is None and self._flow_straight_fatal(state)
                and self._flow_free_turn(state,t.pending_direction) and not self._flow_turn_visible(state)
                and getattr(t,'_pending_time',None) is not None
                and now-t._pending_time>=max(0.0,(t.latency_ms or 0.0)/1000.0)):
            # v18.2 (3b): the key in flight should have reached the server: send it again inside the grace hold, once
            # per cell (the client drops a duplicate; the timing does not track a key while one is pending)
            pd=t.pending_direction;fl=getattr(self,'_flow_first_resend',None)
            if fl!=(pd,state.snake[0]):
                self._flow_first_cand=(pd,state.snake[0])     # recorded when it is really sent (command_sent)
                self.flow_fatal_first=getattr(self,'flow_fatal_first',0)+1
                why='Fatal cell ahead: the key in flight again (it is not on screen yet)'
                return self._issue(Plan(pd,(state.neighbor(state.snake[0],pd),),why),why,changed)
        if (t.pending and self.FLOW_FATAL_NO_WAIT_V18 and not blind and self._flow_pending_overdue(now)
                and self._flow_straight_fatal(state)):
            dec=self._flow_fatal_turn(state,changed,'Fatal cell ahead and the key in flight is overdue: turn now',
                                      allow_pending=True)
            if dec is not None:
                return dec
        if t.pending:
            if not blind:
                # v18.4 (PENDING_HOLD_ESCAPE_V18E): the server holds the fatal move of the turn in flight
                dec=self._flow_pending_escape(state,now,changed,bool(getattr(state,'display_frozen',False)))
                if dec is not None:
                    return dec
            if (self.FLOW_CHAIN and t.chain_ready(now) and not self._flow_chain_held(now)
                    and (self.FLOW_CHAIN_SPEED_V18 or not self._flow_speed_active(now))
                    and not (hasattr(t,'unreliable') and t.unreliable(now))):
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
                    if self._flow_core() is not None:
                        # v17: the core's chained pair goes out now, S keys included (the held second key killed
                        # live v12 104212, 104820, v13 105536 and v15 121629); only the target-first hold applies.
                        ok=self._flow_core_chain_ok(plan,d1)
                        if not ok:
                            pair=self._flow_pair_key(fc,d1)
                            if pair is not None:
                                plan=Plan(pair,(fc.neighbor(fc.snake[0],pair),),'core pair planned with the first key')
                                ok=True
                                self.flow_pair_chains=getattr(self,'flow_pair_chains',0)+1
                        if not ok:
                            ex=self._flow_exit_key(fc,d1)
                            if ex is not None:
                                # v18.3 (item 4): the core's exit move after the target, chained with the turn into it
                                plan=Plan(ex,(fc.neighbor(fc.snake[0],ex),),'exit turn after the target')
                                ok=True
                                self.flow_exit_chains=getattr(self,'flow_exit_chains',0)+1
                        s_turn=ok and plan.direction==state.direction
                        if ok and FLOW_CORE_PAIR_LATE_V18H and plan.direction is not None and (
                                not self._flow_pair_late_ok(fc,d1,plan.direction,state.direction)
                                or not self._flow_chain_allowed(state,d1,t._planned,plan.direction,fc)):
                            ok=False                # v18.6: plan the second turn after the first one's acknowledgement
                            self.flow_core_pair_late_holds=getattr(self,'flow_core_pair_late_holds',0)+1
                        if ok and self._flow_target_first(now) and self._flow_target_hold(state,fc,d1,items,
                                                                                         turn=plan.direction,
                                                                                         chained=True):
                            ok=False
                            self.flow_target_holds=getattr(self,'flow_target_holds',0)+1
                        if ok and self._flow_chain_lead_low(state,now):
                            ok=False                # v18.2 (timing #2): plan the turn after the acknowledgement
                        if ok:
                            self.flow_forecast=fc
                            self._flow_chain=(plan.direction,fc.snake[0])
                            self.flow_core_chains=getattr(self,'flow_core_chains',0)+1
                            return self._issue(plan,'Chained turn (core route) · '+plan.reason,changed,retry=s_turn)
                        return Decision(None,"Waiting for visual turn acknowledgement",changed)
                    if ok and s_turn and not self._flow_chain_late_ok(fc,d1):
                        ok=False
                        self.flow_chain_s_vetoes=getattr(self,'flow_chain_s_vetoes',0)+1
                    if ok and plan.direction is not None and not self._flow_chain_allowed(state,d1,t._planned,
                                                                                          plan.direction,fc):
                        ok=False
                        self.flow_chain_early_vetoes=getattr(self,'flow_chain_early_vetoes',0)+1
                    if ok and self._flow_target_first(now) and self._flow_target_hold(state,fc,d1,items,
                                                                                     turn=plan.direction,chained=True):
                        ok=False
                        self.flow_target_holds=getattr(self,'flow_target_holds',0)+1
                    if (ok and self.FLOW_ROBUST_KEYS and plan.direction is not None
                            and not self._flow_robust_ok(fc,d1,plan.direction,self._flow_p0())
                            and self._flow_straight_ok(fc,d1,self._flow_p0())):
                        ok=False            # wait and plan from the real position
                        self.flow_robust_chain=getattr(self,'flow_robust_chain',0)+1
                    if ok and self._flow_chain_lead_low(state,now):
                        ok=False                    # v18.2 (timing #2)
                    if ok:
                        self.flow_forecast=fc
                        self._flow_chain=(plan.direction,fc.snake[0])
                        if s_turn:
                            self.flow_chain_s=getattr(self,'flow_chain_s',0)+1
                        return self._issue(plan,'Chained turn (queued by the game after the first) · '+plan.reason,
                                           changed,retry=s_turn)
            return Decision(None,"Waiting for visual turn acknowledgement",changed)
        cfd=self._flow_chain_in_flight(state,now)
        if cfd is not None and not self._flow_straight_fatal(state):
            if (self.FLOW_CHAIN_ESCAPE_V18 and state.snake and not self._flow_free_turn(state,cfd)
                    and getattr(self,'_flow_hold_escape_cell',None)!=state.snake[0]):
                # v18 (integration): the first key of a chained pair landed late, so the chained turn still in
                # flight now turns into a wall / bar / body cell; the game holds that move for a key that is not the
                # turn in flight nor a reversal, so the straight key (the heading) is the escape
                self._flow_hold_escape_cell=state.snake[0]
                self.flow_chain_escapes=getattr(self,'flow_chain_escapes',0)+1
                why=self._HOLD_ESCAPE+'the chained turn in flight is fatal here: keep straight'
                return self._issue(Plan(state.direction,(state.neighbor(state.snake[0],state.direction),),why),
                                   why,changed,retry=True)     # retry: dispatch sends a key equal to the heading
            self.flow_chain_flight_holds=getattr(self,'flow_chain_flight_holds',0)+1
            return Decision(None,'Waiting: a chained key is still in flight',changed)
        h=t.prepare(now)
        self._flow_h=h
        forecast=self._flow_forecast(t.forecast,state,items)
        stale=self._flow_phase_stale(state,now) if not blind else None
        if stale and forecast is not None and not self._flow_straight_fatal(forecast):
            # v18.2 (3a, timing #4a): the phase is stale: plan one cell past the phase-unknown horizon, send at once
            T=(t.tick_ms or 190.0)/1000.0
            hs=min(t.max_horizon,int((max(0.0,t.latency_ms/1000.0)+0.75*T)/T)+1)
            if hs!=h:
                t.last_horizon=hs
                f2=self._flow_forecast(t.forecast,state,items)
                if f2 is not None:
                    forecast=f2
                else:
                    t.last_horizon=h
                    stale=None
        else:
            stale=None
        if forecast is None and h>0 and self.FLOW_WALL_MARGIN:
            # The next cell is fatal straight ahead: a late key is still the only chance; plan the turn
            # where a key sent now most likely lands rather than sending nothing.
            t.last_horizon=h-1
            forecast=self._flow_forecast(t.forecast,state,items)
        if forecast is None:
            return self._flow_no_forecast(state,changed,blind=blind)
        if blind and self.FLOW_BLIND_UNION:
            forecast=self._flow_conservative(state,forecast)
        self.flow_forecast=forecast
        plan=self._choose_flow(forecast)
        if plan.direction is None:
            if self.FLOW_FATAL_NO_WAIT_V18 and self._flow_straight_fatal(state):
                dec=self._flow_fatal_turn(state,changed,'Fatal cell ahead and no safe plan: turn now')
                if dec is not None:
                    return dec
            if self.FLOW_NO_PLAN_WALK_V18C and not blind:
                # v18.2: the forecast state (h cells ahead; 2 at the lightning's 104 ms tick) has no legal move, but a
                # turn free at every cell before the dead end still saves the snake: stopping here sent no key at all
                dec=self._flow_walk_turn(state,changed)
                if dec is not None:
                    self.flow_no_plan_walks=getattr(self,'flow_no_plan_walks',0)+1
                    return dec
            if self.FLOW_NO_SUSPEND_V18D and not blind:
                # v18.3 (C1): no suspend on a moving board (the forecast may be wrong; the next frame plans again)
                self.flow_no_suspend=getattr(self,'flow_no_suspend',0)+1
                return Decision(plan,(plan.reason or 'no plan')+'; no key (no suspend)',changed)
            return Decision(plan,plan.reason,changed,True)
        heading=forecast.direction
        if plan.direction==heading or plan.direction==state.direction:
            return Decision(None,'Straight · '+plan.reason,changed)
        why,plan=self._flow_key_gate(state,forecast,heading,plan,items)
        if why:
            return Decision(None,'Straight · '+why,changed)
        wall=False
        if self.FLOW_WALL_MARGIN:
            ahead=forecast.neighbor(forecast.snake[0],heading)
            wall=ahead is None or ahead in forecast.obstacles or ahead in forecast.snake[:-1]
        early=self.FLOW_EARLY_MARGIN and self._flow_early_fatal(forecast,heading,plan.direction)
        if early:
            self.flow_early_margin=getattr(self,'flow_early_margin',0)+1
        if not wall:
            why=self._flow_defer(forecast,heading,plan.direction,now)
            if why:
                return Decision(None,'Straight · '+why,changed)
        if stale:
            self.flow_stale_sends=getattr(self,'flow_stale_sends',0)+1      # v18.2: no hold on a stale phase
            reason_pre=f'Phase stale ({stale}): one cell further, sent now · '
            self._flow_planned=forecast.snake[0]
            self._flow_send_cell=forecast.snake[0]
            cd=self.flow_core_dec if self._flow_core() is not None else None
            self._flow_pair_plan=((plan.direction,self._CORE_DIR[cd.chain],forecast.snake[0])
                                  if self.FLOW_CORE_PAIR_V18A and cd is not None and cd.chain else None)
            self._flow_exit_plan=self._flow_exit_capture(forecast,plan.direction)     # v18.3 (item 4)
            return self._issue(plan,reason_pre+plan.reason,changed)
        if self.FLOW_TIMING_SUSPECT and self.SUSPECT_NO_HOLD and not wall and self._flow_timing_suspect(now):
            self.flow_suspect_sends=getattr(self,'flow_suspect_sends',0)+1      # no hold: the slack is not trusted
        elif t.should_wait(now,wall_ahead=wall,early_fatal=early) if early else t.should_wait(now,wall_ahead=wall):
            self.flow_timed_waits=getattr(self,'flow_timed_waits',0)+1
            sl=t.last_slack_ms
            return Decision(None,f'Turn timed for {forecast.snake[0]} '+(f'(slack {sl:.0f} ms)' if sl is not None
                                                                         else '(waiting for the tick phase)'),changed)
        self._flow_planned=forecast.snake[0]
        self._flow_send_cell=forecast.snake[0]
        cd=self.flow_core_dec if self._flow_core() is not None else None
        self._flow_pair_plan=((plan.direction,self._CORE_DIR[cd.chain],forecast.snake[0])
                              if self.FLOW_CORE_PAIR_V18A and cd is not None and cd.chain else None)
        self._flow_exit_plan=self._flow_exit_capture(forecast,plan.direction)         # v18.3 (item 4)
        dec=self._issue(plan,plan.reason,changed)
        pd=getattr(t,'post_deadline',None)
        if pd is not None:
            dec.post_at=pd(now)         # v18.7 PRECISE_POST: the app posts the timed key at its exact lead target
        return dec
    # v16: live v14 121115 at 224.80 s: the head (12,13) moving up, a triple straight ahead at (12,12). The forecast
    # head was ON the triple, the planner already planned the next target and sent "left"; the key landed one cell
    # early, the snake turned before the triple and came back for it into a trap. The turn after a target (food or
    # a harmless item) is not sent while the key's landing cell is the target itself and going straight is safe:
    # the controller waits until the target is eaten (seen, or forecast at least one cell behind the landing cell).
    FLOW_TARGET_FIRST=True

    # v16: live v14 120203 at 101.7 s (L2, lightning): "up" was in flight when a "down" went out; the game drops a
    # key opposite to the direction queued, so "down" never showed and the controller waited for its visual
    # acknowledgement for about 1 s while the snake ran into the top wall. A key opposite to the drawn heading or to
    # the turn still in flight is never sent (FLOW_NO_REVERSE), and the acknowledgement wait ends after the latency
    # plus the planned cells and 1.5 ticks (FlowTiming.ACK_TIMEOUT_V16; v15: 3 extra ticks past the horizon).
    FLOW_NO_REVERSE=True
    FLOW_UTURN_CHAIN_V18B=True      # v18.1 follow-up 5: the chained key is checked against the pending turn

    def _flow_core_early_unsafe(self,state,forecast,heading,turn):
        """v17: ``turn`` acting one cell early is fatal or loses the tail. The early variant is the turn taken from the
        drawn state when the forecast is one cell ahead of it (all body cells as they are at that tick), else from the
        forecast's previous cell with the tail held (v16 _flow_robust_ok)."""
        if self._flow_early_fatal(forecast,heading,turn):
            return True
        from .planner import _grid_of
        p0=self._flow_p0()
        if (state is not None and len(state.snake)>=2 and len(forecast.snake)>=2
                and forecast.snake[1]==state.snake[0] and state.direction==heading):
            return not self._flow_tail_ok(_grid_of(state),tuple(state.snake),p0,frozenset(state.food),turn)
        body=tuple(forecast.snake)
        if len(body)>=3 and forecast.neighbor(body[1],heading)==body[0]:
            return not self._flow_tail_ok(_grid_of(forecast),body[1:],p0+1,frozenset(forecast.food),turn)
        return False

    def _flow_no_reverse(self,dec,state):
        if not self.FLOW_NO_REVERSE or dec is None or dec.plan is None or dec.plan.direction is None or state is None:
            return dec
        d=dec.plan.direction
        t=self.timing
        pend=getattr(t,'pending_direction',None) if t is not None else None
        bad={x.opposite for x in (state.direction,pend) if x is not None}
        if self.FLOW_CHAIN_FLIGHT_V18A and t is not None:
            # v18a (B3): nor the reverse of a chained key queued or still in flight
            for x in (getattr(t,'chained_direction',None),(getattr(self,'_flow_chain_flight',None) or (None,))[0]):
                if x is not None:
                    bad.add(x.opposite)
        if (dec.plan.reason or '').startswith(self._HOLD_ESCAPE) and d is state.direction and d not in bad:
            return dec              # v18: the straight key against a fatal chained turn in flight (see above)
        ch=getattr(self,'_flow_chain',None)
        if (self.FLOW_UTURN_CHAIN_V18B and pend is not None and ch is not None and ch[0] is d
                and (dec.reason or '').startswith('Chained')):
            # v18.1 follow-up 5 (routing.md M1): the core's chained second key lands after the first turn, so the
            # heading the server has then is the pending turn's, not the drawn one: a U-turn pair (l, then u, then r)
            # is not a reversal. The game client queues it; if the first key was lost
            # the client drops it as a reversal, harmlessly. The real protection stays: never the reverse of the
            # pending turn, nor a key equal to it.
            if d in (pend,pend.opposite):
                self.flow_reverse_blocked=getattr(self,'flow_reverse_blocked',0)+1
                return Decision(None,'No key: it would reverse the heading or the turn in flight',dec.changed)
            self.flow_uturn_chains=getattr(self,'flow_uturn_chains',0)+(d is state.direction.opposite)
            return dec
        if self.FLOW_KEY_SANITY_V18 and state.snake:
            # v18: our own turn was seen in this corner cell (turn_seen ack): the snake already moves that way, so
            # the same key is a no-op the client drops (graded as a bogus early landing) and the opposite one a
            # reversal the client drops too (the bot then waits for an acknowledgement that never comes)
            kept=getattr(self,'_flow_ts_kept',None)
            if kept is not None and kept[1]==state.snake[0] and d in (kept[0],kept[0].opposite):
                self.flow_key_sanity_blocked=getattr(self,'flow_key_sanity_blocked',0)+1
                return Decision(None,'No key: the snake already turned in this cell',dec.changed)
        if (self.FLOW_STALE_KEY_V18 and pend is None and d==state.direction
                and not (dec.plan.reason or '').startswith('Chained')):
            self.flow_stale_key_blocked=getattr(self,'flow_stale_key_blocked',0)+1
            return Decision(None,'No key: the snake already heads that way',dec.changed)
        if d not in bad:
            return dec
        self.flow_reverse_blocked=getattr(self,'flow_reverse_blocked',0)+1
        return Decision(None,'No key: it would reverse the heading or the turn in flight',dec.changed)

    def _flow_key_gate(self,state,forecast,heading,plan,items):
        """v16 checks on a turn key about to be timed: (reason to go straight instead, or '', the plan to send)."""
        if self._flow_target_first(getattr(self,'_now',None) or 0.0) and self._flow_target_hold(state,forecast,heading,
                                                                                             items,turn=plan.direction):
            self.flow_target_holds=getattr(self,'flow_target_holds',0)+1
            return 'the target ahead is not eaten yet; the next turn waits',plan
        if self._flow_core() is not None:
            # v17: robustness is part of the core's route choice, except while the tick phase is not known (round
            # or level start, a recreated controller, after a stall) or the timing is suspect: then a key can land
            # on the current cell, and a turn whose early landing is fatal waits while going straight is safe
            # (FLOW_CORE_EARLY_GUARD). With straight unsafe the core's key goes, aimed by the early margin. As with
            # v16c's FLOW_ROBUST_ONCE (the 125200 loop came from refusing the same turn again and again), a target's
            # turn is held at one landing cell only, and not at all while the stalemate relaxation is active.
            if (self.FLOW_CORE_EARLY_GUARD and plan.direction is not None
                    and self._flow_core_early_unsafe(state,forecast,heading,plan.direction)
                    and (self._flow_seeded() or self._flow_timing_suspect(getattr(self,'_now',None) or 0.0))
                    and self._flow_straight_ok(forecast,heading,self._flow_p0())):
                tgt=tuple(plan.path[-1]) if plan.path else None
                held=self._core_early_held.setdefault(tgt,set())
                head=forecast.snake[0]
                if self.FLOW_EARLY_POCKET_V18I and self._flow_hold_pocket(forecast,heading):
                    self.flow_core_early_pocket=getattr(self,'flow_core_early_pocket',0)+1
                    return '',plan
                if (held and head not in held) or getattr(self,'flow_stalemate',0):
                    self.flow_core_early_released=getattr(self,'flow_core_early_released',0)+1
                    return '',plan
                held.add(head)
                self.flow_core_early_holds=getattr(self,'flow_core_early_holds',0)+1
                return 'tick phase not known: an early landing of the turn would be fatal',plan
            return '',plan
        if (self.FLOW_ROBUST_KEYS and not self._flow_robust_relaxed(state,forecast,plan)
                and not self._flow_robust_ok(forecast,heading,plan.direction,self._flow_p0())):
            alt=self._flow_robust_alt(forecast,heading,plan.direction)
            if alt=='straight':
                self.flow_robust_straight=getattr(self,'flow_robust_straight',0)+1
                if self.FLOW_ROBUST_ONCE:
                    tgt=tuple(plan.path[-1]) if plan.path else None
                    self._flow_robust_refused.setdefault(tgt,set()).add(forecast.snake[0])
                return 'the turn is unsafe if it lands a cell early or late',plan
            if alt is not None and not self.FLOW_ROBUST_NO_OTHER:
                self.flow_robust_alt=getattr(self,'flow_robust_alt',0)+1
                return '',replace(plan,direction=alt,path=(),
                                  reason='robust key: the planned turn is unsafe a cell early or late · '+plan.reason)
            self.flow_robust_none=getattr(self,'flow_robust_none',0)+1
        return '',plan

    # v16c: live v16 125200 (L2, length 3): the food (13,1) sat between the top wall and the bar (12,1)-(12,3). At
    # (11,0) heading up the only approach is "right" along the wall; it fails the early landing (one cell early it
    # turns into the bar) and going straight is the wall, so v16 sent the other turn ("left") instead, and the
    # planner came back to the same approach: ~900 frames of circling. Now:
    # - FLOW_ROBUST_NO_OTHER: the robust check never swaps the planned turn for the other one (that abandons the
    #   target); with no safe straight move the planned key goes, timed by the early-margin aim as in v15;
    # - FLOW_ROBUST_ONCE: the robust check defers the turn for a target at one landing cell only; after that the
    #   planned key goes as in v15 (a target the planner commits to is never blocked again until it is eaten);
    # - the robust check is off while the stalemate relaxation is active (food not eaten for 6 s).
    FLOW_ROBUST_NO_OTHER=True
    FLOW_ROBUST_ONCE=True

    def _flow_robust_relaxed(self,state,forecast,plan):
        if self.FLOW_STALEMATE and getattr(self,'flow_stalemate',0)>=1:
            return True
        if not self.FLOW_ROBUST_ONCE:
            return False
        food=frozenset(state.food)
        if getattr(self,'_flow_robust_food',None)!=food:
            self._flow_robust_food=food
            self._flow_robust_refused={}
        tgt=tuple(plan.path[-1]) if plan.path else None
        seen=self._flow_robust_refused.get(tgt)
        if seen and forecast.snake[0] not in seen:
            self.flow_robust_released=getattr(self,'flow_robust_released',0)+1
            return True
        return False

    # v18a (E7): the target-first hold (a turn whose landing cell is the uneaten target waits) guards against a key
    # landing a cell early; with the timing steady (early landings ~1 % with the lead aim) it only delays the next
    # turn and breaks chained pairs (3 % of the after-ack second keys in the simulator). It applies only while the
    # timing is suspect (FLOW_TIMING_SUSPECT: recent off landings, an unsteady tick, a stall) or not yet learned
    # (the first LEVEL_START_SAMPLES tick samples of a round or level).
    # OFF: with it (and FLOW_CORE_PAIR_V18A) the simulator's L2+ deaths were 0.060/min against 0.049 without (n.s.)
    FLOW_TARGET_SUSPECT_V18A=False

    def _flow_target_first(self,now):
        if not self.FLOW_TARGET_FIRST:
            return False
        if not self.FLOW_TARGET_SUSPECT_V18A:
            return True
        return self._flow_seeded() or self._flow_timing_suspect(now)

    def _flow_target_hold(self,state,forecast,heading,items,turn=None,chained=False):
        if not forecast.snake or not state.snake:
            return False
        head=forecast.snake[0]
        if head==state.snake[0] or head in state.snake:
            return False
        targets=set(state.food)|{c for c,k in (items or {}).items() if c not in state.obstacles and k!='unknown'}
        if head not in targets:
            return False
        if not self._flow_straight_ok(forecast,heading,self._flow_p0()):
            return False
        if (self.FLOW_EXIT_TURN_V18D and turn is not None
                and self._flow_exit_exempt(state,forecast,heading,turn,items,chained)):
            self.flow_exit_exempt=getattr(self,'flow_exit_exempt',0)+1
            return False
        return True

    def _flow_exit_exempt(self,state,forecast,heading,turn,items,chained):
        """v18.3 (item 4): the turn out of the target at the forecast head needs no target-first hold: not a triple, and
        a chained key (it cannot act before the target cell) or an early landing that is safe (the core's
        exit_move.early_safe for this turn at this cell, else the controller's early check)."""
        head=forecast.snake[0]
        kind=(items or {}).get(head) or ('food' if head in state.food else None)
        if kind=='triple' or turn in (heading,heading.opposite):
            return False
        if chained:
            return True
        em=getattr(getattr(self,'flow_core_dec',None),'exit_move',None)
        try:
            if isinstance(em,dict) and tuple(em.get('cell') or ())==tuple(head) and \
                    self._CORE_DIR.get(em.get('dir'))==turn:
                return bool(em.get('early_safe'))
        except Exception:
            pass
        return not self._flow_core_early_unsafe(state,forecast,heading,turn)

    def _flow_exit_capture(self,forecast,d):
        """v18.3 (item 4): the core's exit move when the key ``d`` sent now at the forecast head is the turn into the
        target: (d, exit direction, target cell), else None."""
        if not self.FLOW_EXIT_TURN_V18D or forecast is None or not forecast.snake or d is None:
            return None
        em=getattr(getattr(self,'flow_core_dec',None),'exit_move',None)
        try:
            if not isinstance(em,dict) or not em.get('chained') or not em.get('late_safe',True):
                return None
            cell=tuple(em.get('cell') or ());ed=self._CORE_DIR.get(em.get('dir'))
            if ed is None or ed in (d,d.opposite) or forecast.neighbor(forecast.snake[0],d)!=cell:
                return None
            return (d,ed,cell)
        except Exception:
            return None

    def _flow_exit_key(self,fc,d1):
        """v18.3 (item 4): the captured exit direction as the chained key from the chain forecast ``fc``, or None."""
        ep=getattr(self,'_flow_exit_pend',None)
        if not self.FLOW_EXIT_TURN_V18D or ep is None or fc is None or not fc.snake or ep[0] is not d1:
            return None
        if fc.snake[0]!=ep[2] or fc.direction is not d1:
            return None
        c=fc.neighbor(fc.snake[0],ep[1])
        if c is None or c in fc.obstacles or c in fc.snake[:-1]:
            return None
        return ep[1]

    # v16: a key acts one cell early, on time or one cell late (6-9 % of the turns land off, 19 % under the
    # lightning). Every turn key must leave the tail reachable, with the planner's own test (the time-aware BFS
    # reaches a vacated body cell), for all three landings. When the planned key fails one, going straight (the
    # turn is planned again a cell later) or the other turn is taken if it passes; if none passes the planned key
    # goes as before. The check sits after the item choice, so a triple must-take path gets it too (live v14
    # 121115 at 225.9 s: the triple exit was a one-wide U, the "down" landed late and the snake died in it).
    FLOW_ROBUST_KEYS=True

    def _flow_p0(self):
        return int(getattr(self,'flow_hidden_tail',0) or 0)

    @staticmethod
    def _flow_tail_ok(grid,body,pend,food,d):
        from .planner import _advance,_explore
        r=_advance(grid,tuple(body),pend,frozenset(food),d,1)
        if r is None:
            return False
        b1,p1,ate=r
        ex=_explore(grid,b1,p1,frozenset(food)-{b1[0]} if ate else frozenset(food),growth=1)
        return len(ex.dist)>=3 if len(b1)==1 else ex.reached_body

    @classmethod
    def _flow_straight_ok(cls,fc,heading,pend=0):
        from .planner import _grid_of
        if not fc.snake or heading is None:
            return False
        return cls._flow_tail_ok(_grid_of(fc),fc.snake,pend,fc.food,heading)

    @classmethod
    def _flow_robust_ok(cls,fc,heading,turn,pend=0):
        """``turn`` keeps the tail reachable whether it lands one cell early, on time or one cell late."""
        from .planner import _advance,_grid_of
        if not fc.snake or heading is None or turn is None or turn in (heading,heading.opposite):
            return True
        grid=_grid_of(fc)
        body=tuple(fc.snake)
        food=frozenset(fc.food)
        if not cls._flow_tail_ok(grid,body,pend,food,turn):
            return False
        # late: one more cell along the heading first (if that cell is fatal the key is the only chance anyway)
        r=_advance(grid,body,pend,food,heading,1)
        if r is not None and not cls._flow_tail_ok(grid,r[0],r[1],food-{r[0][0]} if r[2] else food,turn):
            return False
        # early: from the cell before (only when the forecast head was reached straight along the heading)
        if len(body)>=3 and fc.neighbor(body[1],heading)==body[0]:
            if not cls._flow_tail_ok(grid,body[1:],pend+1,food,turn):
                return False
        return True

    def _flow_robust_alt(self,fc,heading,turn):
        """'straight', the other turn, or None (no robust alternative: keep the planned key)."""
        p0=self._flow_p0()
        if self._flow_straight_ok(fc,heading,p0):
            from .planner import advance as _adv
            res=_adv(fc,heading,growth=1)
            if res is not None:
                nxt=replace(fc,snake=res[0],food=fc.food-{res[0][0]} if res[2] else fc.food)
                alt=self._choose_flow(nxt)
                if alt.direction is not None and 'no legal' not in (alt.reason or '') and \
                        'max area' not in (alt.reason or ''):
                    return 'straight'
        from .planner import _grid_of
        other=turn.opposite
        if self._flow_tail_ok(_grid_of(fc),fc.snake,p0,fc.food,other) and self._flow_robust_ok(fc,heading,other,p0):
            return other
        return None

    # v9: a turn that lands one cell early (the cell before the planned one) into a barrier, wall or the body
    # kills; aim the key later then. Sim, level 2: all traced barrier deaths were turns landing one cell early.
    # Off by default: the live v8 rounds had no barrier death and early landings are ~1 % of turns (late ones
    # ~7-13 %), so the evidence is the simulator's only.
    # v13: on. Live v9 073621: L2, 1.1 s into the level, a turn landed one cell early into a bar; 072832 probably the
    # same into the body. Early landings stay rare (0.7-1.4 % of turns), so the cost is small.
    FLOW_EARLY_MARGIN=True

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
        core=self._flow_core()
        if core is not None:
            try:
                return self._choose_flow_core(core,state)
            except Exception:
                self.flow_planner_errors+=1
                self.flow_core_errors=getattr(self,'flow_core_errors',0)+1
        if fp is not None:
            try:
                fp.hidden_tail=self._flow_hidden() if self.FLOW_HIDDEN else 0
                if self.FLOW_LENGTH_EST:
                    fp.hidden_tail=max(fp.hidden_tail,getattr(self,'flow_length_gap',0))
                if self.FLOW_VANISHED_GROWTH:
                    fp.hidden_tail+=getattr(self,'flow_vanished_pending',0) or 0
                self.flow_hidden_tail=fp.hidden_tail
                fp.speed_mode=self._flow_speed_active(getattr(self,'_now',None) or 0.0)
                fp.stalemate=getattr(self,'flow_stalemate',0) if self.FLOW_STALEMATE else 0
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
                fp.speed_mode=False
                fp.stalemate=0
        return choose_move(state)

    # v17: the decision core (arena_bot.flow_core.FlowCore) is the single source of the turn choice: a committed,
    # execution-robust route to the target (time-aware body, growth from the pickup cell, every key checked against a
    # late and an early landing, chained double turns, the target tiers, an anti-loop progress monitor). The rules
    # that re-pick a turn in the controller are bypassed while it is on: the v16 robust-key gate (FLOW_ROBUST_KEYS),
    # the deferrals of _flow_defer (late-fatal, level start, unsteady timing), the item detour (_choose_flow_item)
    # and the chain vetoes (FLOW_CHAIN_EARLY/LATE). The controller keeps the execution: timing and the early aim of
    # wall-ahead keys, the target-first hold, tail-ghost removal, the acknowledgement timeout, no-reverse, the stall
    # handling (no chained key while the timing is unreliable) and the snowflake freeze.
    # Plug-in point for offline tuning and simulators (point its tree and
    # drop the monkeypatch): FLOW_CORE_PARAMS = CoreParams overrides (dict); FLOW_CORE_FACTORY = callable(params)
    # returning a core with FlowCore.decide's signature (a wrapped or instrumented core). Read per controller: the
    # core is c.flow_planner.core17 (its .stats), the last decision c.flow_core_dec, counters flow_core_chains and
    # flow_core_errors.
    FLOW_CORE_V17=True
    # v17: closed-loop replay of live 112034 (311-341 s, a fresh controller with no tick phase): the core's first key
    # landed on the current cell, into the body. See _flow_key_gate.
    FLOW_CORE_EARLY_GUARD=True
    # v18.7 (run1.md section 3, the 143.5 s death): the early guard does not hold a turn when going straight one more
    # cell puts the head where straight is fatal (a wall, bar or body cell right after it): the held turn can then
    # only be taken as a two-turn corner pocket, which one stall kills
    FLOW_EARLY_POCKET_V18I=True

    @staticmethod
    def _flow_hold_pocket(fc,heading):
        if not fc.snake or heading is None:
            return False
        body=set(fc.snake[:-1])
        c1=fc.neighbor(fc.snake[0],heading)
        if c1 is None or c1 in fc.obstacles or c1 in body:
            return False            # straight is not an option anyway (the guard needs it safe)
        c2=fc.neighbor(c1,heading)
        return c2 is None or c2 in fc.obstacles or c2 in body
    _core_early_held={}             # replaced per controller in __init__: target -> landing cells held
    FLOW_CORE_PARAMS=None
    FLOW_CORE_FACTORY=None
    flow_core_dec=None

    def _flow_core(self):
        if not self.FLOW_CORE_V17:
            return None
        return getattr(self.flow_planner,'core17',None) if self.flow_planner is not None else None

    _CORE_DIR={'u':Direction.UP,'r':Direction.RIGHT,'d':Direction.DOWN,'l':Direction.LEFT}
    _CORE_HD={Direction.UP:'u',Direction.RIGHT:'r',Direction.DOWN:'d',Direction.LEFT:'l'}
    _CORE_NAME={'u':'up','r':'right','d':'down','l':'left'}

    def _choose_flow_core(self,core,state):
        now=getattr(self,'_now',None) or 0.0
        items=getattr(self,'flow_items_seen',None) if self.FLOW_ITEMS else None
        tr=getattr(self,'flow_item_tracker',None)
        its={}
        for c,k in (items or {}).items():
            try:
                rem=tr.remaining(c,now) if tr is not None else None
            except Exception:
                rem=None
            its[c]=(k,rem)
        pend=self._flow_hidden() if self.FLOW_HIDDEN else 0
        if self.FLOW_LENGTH_EST:
            pend=max(pend,getattr(self,'flow_length_gap',0) or 0)
        if self.FLOW_VANISHED_GROWTH:
            pend+=getattr(self,'flow_vanished_pending',0) or 0
        self.flow_hidden_tail=pend
        t=self.timing
        unrel=bool(t is not None and hasattr(t,'unreliable') and t.unreliable(now))
        stall=unrel and not getattr(self,'_core_unrel',False)     # the stall event: once, when it starts
        self._core_unrel=unrel
        hint=getattr(self,'flow_hud_hint',None)
        level=hint.get('level') if isinstance(hint,dict) else None
        tick=((getattr(t,'tick_ms',None) if t is not None else None) or 190.0)/1000.0
        kw={}
        if getattr(core,'combo_inputs',False):
            # v18.2 (flow_core.COMBO_ROUND_V18C): the round's combo state reads the HUD score alone (None while the
            # HUD is blank, e.g. at a level change: _flow_score() is then this controller's own estimate) and the
            # item tracker's pickups
            kw=dict(hud_score=hint.get('score') if isinstance(hint,dict) else None,
                    taken=tuple(getattr(tr,'taken',None) or ())[-8:] if tr is not None else ())
        if getattr(core,'timing_inputs',False):
            # v18.3 B (flow_core.SPEED_GATE_V18D, MEAL_GUARD_V18D): learned latency, per-cell jitter and un-boosted
            # tick for the lightning gate; the HUD level clock for the level-end meal guard
            kw['timing']=core.timing_dict(t)
            kw['time_left']=hint.get('time_left') if isinstance(hint,dict) else None
        dec=core.decide(state.width,state.height,list(state.snake),self._CORE_HD[state.direction],
                        obstacles=state.obstacles,food=state.food,items=its,pending=pend,score=self._flow_score(),
                        level=level,tick_s=tick,now=now,stall=stall,**kw)
        self.flow_core_dec=dec
        self._flow_core_dec_t=now
        core.last_candidates=([[self._CORE_NAME[dec.direction],[len(dec.path),dec.level,dec.stage],dec.mode+' *']]
                              if dec.direction else [])
        tgt=dec.target if dec.kind not in (None,'food') else None
        self.flow_item_target=(tgt,dec.kind) if tgt is not None else None
        if tr is not None:
            try:
                tr.target=tgt
            except Exception:
                pass
        if dec.direction is None:
            return Plan(None,(),dec.reason)
        return Plan(self._CORE_DIR[dec.direction],tuple(dec.path),dec.reason)

    # v18a (A8): the core's route had the second turn on the cell after the first when the first key went out
    # (CoreDecision.chain, both landings checked), but the decision made again from the chain forecast had no turn
    # there (sim, v18 base: 10 % of the after-ack second keys, 86 % of them late). The planned pair is kept: the
    # second key is chained when the chain forecast is the pair's turn cell + 1 and the cell after the second turn is
    # free there.
    FLOW_CORE_PAIR_V18A=False   # OFF: see FLOW_TARGET_SUSPECT_V18A (sim deaths 0.060 vs 0.049/min, n.s.)

    def _flow_pair_key(self,fc,d1):
        pair=getattr(self,'_flow_pair',None)
        t=self.timing
        if (not self.FLOW_CORE_PAIR_V18A or pair is None or fc is None or pair[0] is not d1
                or getattr(t,'_planned',None)!=pair[2]):
            return None
        d2=pair[1]
        if d2 in (d1,d1.opposite) or fc.direction is not d1:
            return None
        c=fc.neighbor(fc.snake[0],d2)
        if c is None or c in fc.obstacles or c in fc.snake[:-1]:
            return None
        return d2

    def _flow_core_chain_ok(self,plan,d1):
        """v17: the chained key is the core route's next turn (both landings of the pair were checked)."""
        dec=self.flow_core_dec
        return dec is not None and plan.direction is not None and plan.direction not in (d1,d1.opposite)

    # v15: live v14 112034 (L4): the food (2,11) in a pocket between the left wall and a bar stayed 41 s; each
    # approach needed turns on consecutive cells, late landings broke them, and the runway / tight-turn rules then
    # picked a longer approach, round after round. With food on the board and no meal for STALEMATE_S[0] seconds the
    # planner relaxes the soft rules step by step (FlowPlanner.stalemate); only the hard checks stay (the tail is
    # reachable after the meal, and the timing guards). A meal (the food set changes) or no food resets it.
    FLOW_STALEMATE=True
    STALEMATE_S=(6.0,12.0)

    def _flow_stalemate_update(self,state,now):
        food=frozenset(state.food)
        if not food or food!=getattr(self,'_flow_stale_food',None) or getattr(self,'_flow_stale_t0',None) is None:
            self._flow_stale_food=food
            self._flow_stale_t0=now
        waited=now-self._flow_stale_t0
        level=sum(1 for x in self.STALEMATE_S if waited>=x) if food else 0
        if level>getattr(self,'flow_stalemate',0):
            self.flow_stalemate_events=getattr(self,'flow_stalemate_events',0)+1
        self.flow_stalemate=level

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

    # v15: live v14 111809 (L2, length 33, helmet on): the right turn in flight landed one cell early, the chained "up"
    # then reached the top row a tick before the plan expected, and the next key (still waiting for the first turn to
    # show) could not turn it away from the wrap into its own body. A chained key is sent only if, with the turn in
    # flight acting one cell early, the head can take the chained direction and then go straight one more cell
    # safely, with the tail still reachable. Otherwise the controller waits and plans from the real position.
    FLOW_CHAIN_EARLY=True

    # v15: live v14 113053 (L3): just after a scissors pickup the plan chained "right" for (6,2); it acted one cell late
    # at (6,3) and turned into the bar at (7,3). A chained key whose late landing (one more cell along the turn in
    # flight, then the chained direction) is fatal is not sent while going on one more cell is safe; the controller
    # waits and the normal late-landing deferral applies to the next key.
    FLOW_CHAIN_LATE=True

    def _flow_chain_allowed(self,state,d1,planned,d2,fc=None):
        if self.FLOW_CHAIN_EARLY and not self._flow_chain_early_ok(state,d1,planned,d2):
            return False
        if self.FLOW_CHAIN_LATE and fc is not None and not self._flow_chain_late_safe(fc,d1,d2):
            return False
        return True

    @staticmethod
    def _flow_pair_late_ok(fc,d1,d2,h0=None):
        """v18.6 (FLOW_CORE_PAIR_LATE_V18H): the pair shifted as a block, i.e. the first turn ``d1`` one cell late (one
        more cell along the heading ``h0`` before it) and then the chained ``d2``, does not end in a wall, an obstacle
        or the body. ``fc`` is the chain forecast: its head is one cell after the planned turn cell ``fc.snake[1]``.
        A late first landing that cannot happen (the cell along ``h0`` is fatal: the server holds the move) or that is
        fatal by itself (a matter for the first key's own checks) passes."""
        if not fc.snake or len(fc.snake)<2 or d1 is None or d2 is None or d2 in (d1,d1.opposite):
            return True
        T=fc.snake[1]
        if h0 is None and len(fc.snake)>=3:
            for d in (Direction.UP,Direction.DOWN,Direction.LEFT,Direction.RIGHT):
                if fc.neighbor(fc.snake[2],d)==T:
                    h0=d
                    break
        if h0 is None or h0 in (d1,d1.opposite):
            return True
        bt=fc.snake[1:]             # the snake with its head on the turn cell (its last cell approximated away)
        late=fc.neighbor(T,h0)
        if late is None or late in fc.obstacles or late in bt[:-1]:
            return True
        c1=fc.neighbor(late,d1)
        if c1 is None or c1 in fc.obstacles or c1 in bt[:-2]:
            return True
        c2=fc.neighbor(c1,d2)
        body=(c1,late)+tuple(bt[:-2])
        return c2 is not None and c2 not in fc.obstacles and c2 not in body[:-1]

    @staticmethod
    def _flow_chain_late_safe(fc,d1,d2):
        """The chained ``d2`` acting one cell late (one more cell along ``d1``) is not fatal, or going on is.

        v18.6 (FLOW_CORE_PAIR_LATE_V18H): when going on is fatal (a wall, obstacle or the body beyond the turn), the
        server holds that move until the chained key arrives, so the chained key itself cannot land late; what can
        still kill is the first key landing late with the pair shifted as a block (:meth:`_flow_pair_late_ok`)."""
        if not fc.snake or d2 is None or d2==d1:
            return True
        ahead=fc.neighbor(fc.snake[0],d1)
        if ahead is None or ahead in fc.obstacles or ahead in fc.snake[:-1]:
            if FLOW_CORE_PAIR_LATE_V18H:
                return Controller._flow_pair_late_ok(fc,d1,d2)
            return True             # going on is fatal anyway: the chained key is the only chance
        nxt=fc.neighbor(ahead,d2)
        return nxt is not None and nxt not in fc.obstacles and nxt not in fc.snake[:-2]

    @staticmethod
    def _flow_chain_early_ok(state,d1,planned,d2):
        from .planner import advance as _adv,_explore,_grid_of
        if not state.snake or planned is None or state.direction is None or d1 is None:
            return True
        h0=state.direction
        dx,dy=h0.delta
        early=(planned[0]-dx,planned[1]-dy)
        if state.wrap:
            early=(early[0]%state.width,early[1]%state.height)
        cur=state
        for _ in range(4):
            if cur.snake[0]==early:
                break
            if cur.snake[0]==planned:
                return True             # the turn can no longer act early
            res=_adv(cur,h0,growth=1)
            if res is None:
                return True             # not this check's business (the plain look-ahead handles it)
            cur=replace(cur,snake=res[0],direction=h0)
        else:
            return True
        pend=0
        for d in (d1,d2,d2):
            res=_adv(cur,d,growth=1,pending=pend)
            if res is None:
                return False
            body,pend,_ate=res
            cur=replace(cur,snake=body,direction=d,food=cur.food-{body[0]})
        ex=_explore(_grid_of(cur),tuple(cur.snake),pend,frozenset(),growth=1)
        return len(cur.snake)<2 or ex.reached_body

    @staticmethod
    def _flow_chain_late_ok(fc,d1):
        """A chained key that lands one tick late leaves the head one more cell along ``d1``: that cell must be free."""
        ahead=fc.neighbor(fc.snake[0],d1)
        return ahead is not None and ahead not in fc.obstacles and ahead not in fc.snake[:-1]

    # v12: tracked length lags the real one (a false shrink, then +5/+6 in one frame when the body is found again: 68
    # jumps of 3+ in 36 v8-v11 rounds, 3 of 7 trapped deaths). Keep a length estimate (+1 per food reached, halved by
    # the shrink item, raised to any longer body seen) and plan with the missing segments as hidden tail.
    FLOW_LENGTH_EST=True
    FLOW_LENGTH_DECAY_S=3.0
    # LEN_CONFIRM_V196: a one-frame tail-draw lag (or food beside the
    # tail read as the tail) shows the body one cell longer; the estimate took it at once and held it for 3 s, so the
    # planner saw a phantom cell and chose a pocket. A +1 without a meal is accepted only when the previous frame
    # showed it too (2 consecutive frames). Real growth is then taken one frame later.
    LEN_CONFIRM_V196=True
    FLOW_SCISSORS_LEN=True      # v13: after scissors the estimate is ceil(L/2) and is not dropped for 2 s     # a deficit that lasts this long is believed (the estimate drops to what is seen)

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
            # v13: the game keeps ceil(L/2) (the head plus half); live 072203: 22 -> true 11, tracked 4
            est=max(1,(est+1)//2 if self.FLOW_SCISSORS_LEN else est//2)
            self._flow_len_scissors_t=now
        prev_n,self._v196_len_prev_n=getattr(self,'_v196_len_prev_n',None),n
        if (self.LEN_CONFIRM_V196 and n==est+1 and not ate and est>1
                and (prev_n is None or prev_n<n)):
            # v19.6: an unconfirmed +1 (seen on this frame only): keep the estimate until the next frame shows it
            self._v196_len_unconf=getattr(self,'_v196_len_unconf',0)+1
        elif n>=est:
            est=n
            self._flow_len_short_since=None
        else:
            since=getattr(self,'_flow_len_short_since',None)
            if since is None:
                self._flow_len_short_since=since=now
            hold=self.FLOW_LENGTH_DECAY_S
            if self.FLOW_SCISSORS_LEN and now-getattr(self,'_flow_len_scissors_t',-1e9)<2.0:
                hold=float('inf')       # the 2 s after scissors: a short body is a tracking catch-up
            if now-since>hold:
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

    # v18.3 integration: never the lightning in L5 (user rule, firm), and from flow_core.SPEED_NEVER_LEVEL_V18D (4) while
    # the core's gate is on, also on a tick where the legacy planner decides (the core raised)
    FLOW_SPEED_NEVER_L5_V18D=True

    def _flow_speed_banned(self):
        if not self.FLOW_SPEED_NEVER_L5_V18D:
            return False
        hint=getattr(self,'flow_hud_hint',None)
        lv=hint.get('level') if isinstance(hint,dict) else None
        if lv is None:
            lv=getattr(self.timing,'level',None) if self.timing is not None else None
        if not isinstance(lv,int) or isinstance(lv,bool):
            return False
        from . import flow_core as _fc
        never=5
        if getattr(_fc,'SPEED_GATE_V18D',False):
            never=min(never,int(getattr(_fc,'SPEED_NEVER_LEVEL_V18D',5) or 5))
        return lv>=never

    def _choose_flow_item(self,fp,state,items):
        """Detour to a bonus item when its points per move beat the food and the path is tail-safe."""
        from dataclasses import replace as _replace
        from .flow_items import choose_target
        from . import flow_items as _fi0
        if _fi0.ITEMS_V13:
            # v13: the planner's time-aware distance (the body frees as the snake moves); the static one overestimated
            # around the body and rejected items as "gone before we get there"
            from .planner import _explore,_grid_of
            dist=dict(_explore(_grid_of(state),tuple(state.snake),getattr(fp,'_p0',0),frozenset(),growth=1).dist)
            dist.pop(state.snake[0],None)
            dist[state.snake[0]]=0
        else:
            dist=_bfs_dist(state)
        tick=(self.timing.tick_ms or 190.0)/1000.0 if self.timing is not None else 0.19
        tgt=choose_target(state,items,getattr(self,'flow_item_tracker',None),self._now or 0.0,tick,dist.get,
                          score=self._flow_score())
        tr0=getattr(self,'flow_item_tracker',None)
        if tr0 is not None:
            tr0.target=None
        if tgt is None:
            return None
        cell,kind,value,moves=tgt
        if kind=='speed' and self._flow_speed_banned():
            return None             # v18.3: the core's lightning rule also holds on a legacy-planner tick
        item_plan=getattr(fp,'choose_item',None)
        from . import flow_items as _fi1
        tiers=_fi1.ITEMS_V14 and _fi1.ITEM_TIERS
        must14=(kind=='triple' and _fi1.TRIPLE_V14 and _fi1.TRIPLE_MUST_TAKE) or (tiers and _fi1.TIERS.get(kind)==1)
        if item_plan is not None and must14:
            plan=item_plan(state,cell,must=True)    # v14: only the tail route after the pickup gates a score item
        elif item_plan is not None:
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
        tiered=_fi.ITEMS_V14 and _fi.ITEM_TIERS and kind in _fi.TIERS     # v14: no route-back gate for tier 1-2
        if self.FLOW_ITEM_ROUTE_BACK and not must and not tiered and not self._flow_route_back(fp,state,cell,plan):
            return None
        self.flow_item_target=(cell,kind)
        tr=getattr(self,'flow_item_tracker',None)
        if tr is not None:
            tr.target=cell
        return _replace(plan,reason=f'item {kind} at {cell} ({moves} moves, value {value:g}) · '+plan.reason)

    def _flow_score_update(self,state):
        """Running score estimate (used when the HUD has no reading): +1 per food, item values, x3 triple."""
        prev=getattr(self,'_flow_prev_food',None)
        est=getattr(self,'flow_score_est',0) or 0
        if prev and state.snake and state.snake[0] in prev:
            est+=1
        if prev and state.food and frozenset(state.food)!=prev:
            # v19.6 POSTMEAL_MARGIN_V196: the food moved = a meal (the server respawns it at the pickup tick, while the
            # drawn head reaches the old cell up to ~1.3 ticks later: 134239, 179.994 against 180.094)
            self._v196_meal_t=getattr(self,'_now',None)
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
        hold0=getattr(fp,'_hold',None)
        try:
            back=fp.choose(after)
            ok=back.direction is not None and getattr(fp,'last_mode',None) in ('food','ham','ham_shortcut')
        finally:
            fp.last_mode,fp.last_detail,fp.last_candidates=mode0,detail0,cands0
            if hasattr(fp,'_hold'):
                fp._hold=hold0          # v15: a look-ahead plan is not the plan to hold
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
    CHAIN_REQUIRE_ACK=True      # v19.5m3: on (v16.12; m2 live: 1/1 speed chain stalled). kill switch: no chain key before K1 can have acted (unless K1 visibly acted)
    STUCK_WATCHDOG=True         # v19.5m3: on (v16.12; m2 live: 3 frozen stops in 2.1 min). kill switch: parked + unacknowledged key -> resend, then next-best legal direction
    # v19b FAST_RETRY_V19B (39 of 46 visible wall stops had no key
    # for 0.3 s; the dropped-key bound max(delay, samples) + tick + 50 ms is ~0.55 s after the send): the FIRST retry
    # at a cell (retry budget left) of a pending key that is legal here, while the player is visibly stopped at a
    # wall, comes once the player has stood there one tick + FAST_RETRY_MARGIN_S and the key is at least
    # delay_ms + FAST_RETRY_MARGIN_S old (a visible turn is due by then). The retry is the SAME direction (no double
    # turn: if the first copy acts, the second is a no-op on the new heading); one per cell (retry budget), and the
    # watchdog's next-best guess keeps the full bound. Not while the player is a blind estimate (BLIND_V19B).
    FAST_RETRY_V19B=True
    FAST_RETRY_MARGIN_S=0.05
    # v19b BLIND_V19B (with iqos_maze BLIND_DR_V19B): every key sent tells the recogniser (set_motion_hint) when it can
    # act and the measured cell time, so a player hidden under the effect label / score popup is dead-reckoned with
    # it. While this frame's player is that estimate: no timing samples are learned from it (MazeInputTiming.no_learn),
    # no fast retry and no watchdog "next-best legal" guess (live: 27 of 27 watchdog guesses came while blind there);
    # the planner plans and sends the turn from the estimate. HINT_ACT: the key's visible step comes from
    # send + delay_ms - HINT_ACT_TICKS * tick (offline fit on a live capture).
    BLIND_V19B=True
    HINT_ACT_TICKS=0.5
    # v19b FLAME_HOLD_V19B (16:02 game, L3 +4.5 s death: a flame walked under the "+250" popup, vision dropped it and
    # the bot ran into it): a lethal flame that vanishes on or next to the label / popup cells stays a lethal enemy at
    # its extrapolated cell (straight on along its heading, one cell per FLAME_CELL_TICKS ticks, never out of the
    # covered cells, stopping at walls) for FLAME_HOLD_S, unless a flame is seen within 2 cells of it again.
    FLAME_HOLD_V19B=True
    FLAME_HOLD_S=1.0
    FLAME_CELL_TICKS=1.1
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
            if not self._fast_lost(now,sent,tick,follow):
                return False
            if getattr(self,'_fast_sent',None)!=sent:
                self._fast_sent=sent
                self.fast_retries=getattr(self,'fast_retries',0)+1
            return True
        return follow is None or self._moot_pipelined(state,now,follow,bound)

    def _blind_active(self):
        """v19b BLIND_V19B: this frame's player is the recogniser's dead-reckoned estimate (hidden under a label)."""
        return bool(self.BLIND_V19B and getattr(self,'_blind_frame',False))

    def _motion_hint(self,direction,now):
        """v19b BLIND_V19B: tell the recogniser the key just sent (it dead-reckons a hidden player with it)."""
        if not self.BLIND_V19B or self.kind!='maze' or self.timing is None:
            return
        fn=getattr(self.tracker,'set_motion_hint',None)
        if fn is None:
            return
        tick=self.timing.tick_ms
        if not tick:
            return
        act=now+max(0.0,self.timing.delay_ms-self.HINT_ACT_TICKS*tick)/1000.0
        try:
            fn(direction,act,tick/1000.0)
        except Exception:
            pass

    def _flame_hold(self,state,now):
        """v19b FLAME_HOLD_V19B: keep flames that vanished under / beside the label or popup (see the switch)."""
        cover=frozenset(getattr(self.tracker,'last_covered_cells',None) or ())
        prev=getattr(self,'_fh_prev',None)            # (lethal cells, heading by cell, covered) of the last frame
        ghosts=getattr(self,'_fh_ghosts',None) or []
        lethal=frozenset(state.enemies)
        # any flame still drawn (an edible flame flickering back to its lethal look, a frozen one) is not a vanish
        seen=lethal|frozenset(getattr(state,'edible_enemies',None) or ())|state.frozen_enemies|state.hazards
        heads={}
        for tr in getattr(state,'motion_tracks',()) or ():
            for c in tr.cells:
                heads[c]=tr.heading
        tick=(self.timing.tick_ms if self.timing is not None and self.timing.tick_ms else 160.0)/1000.0
        cell_s=max(0.05,self.FLAME_CELL_TICKS*tick)

        def dist(a,b):
            dx=abs(a[0]-b[0]);dy=abs(a[1]-b[1])
            if state.wrap:
                dx=min(dx,state.width-dx)
            return dx+dy

        def zone(cells):
            out=set(cells)
            for c in cells:
                for d in Direction:
                    n=state.neighbor(c,d)
                    if n is not None:
                        out.add(n)
            return out
        if prev is not None and (prev[2] or cover):
            near=zone(prev[2]|cover)
            for c in prev[0]-lethal:
                if c not in near or any(dist(c,e)<=2 for e in seen):
                    continue
                if any(dist(c,g['cell0'])<=1 for g in ghosts):
                    continue
                ghosts.append(dict(cell0=c,heading=prev[1].get(c),t0=prev[3],cover=frozenset(prev[2]|cover)))
                self.flame_holds=getattr(self,'flame_holds',0)+1
        keep=[];extra=set()
        for g in ghosts:
            age=now-g['t0']
            if age>self.FLAME_HOLD_S:
                continue
            cell=g['cell0'];h=g['heading']
            cov=zone(g['cover'])
            steps=int(age/cell_s)
            for _ in range(steps):
                if h is None:
                    break
                n=state.neighbor(cell,h)
                if n is None or not state.passable(n) or n not in cov:
                    break
                cell=n
            reach=max(2,steps+1)
            if any(dist(cell,e)<=2 or dist(g['cell0'],e)<=reach for e in seen):
                continue                                  # seen again (it may have turned: anywhere it can reach)
            keep.append(g)
            if cell!=state.player:
                extra.add(cell)
        self._fh_ghosts=keep
        self._fh_prev=(lethal,heads,cover,now)
        if not extra:
            return state
        self.flame_hold_frames=getattr(self,'flame_hold_frames',0)+1
        return replace(state,enemies=frozenset(state.enemies|extra))

    def _fast_lost(self,now,sent,tick,follow):
        """v19b FAST_RETRY_V19B: the visible wall stop proves the pending key late enough for one same-key retry."""
        if not self.FAST_RETRY_V19B or follow is not None or self.retry_budget<=0 or self._blind_active():
            return False
        m=self.FAST_RETRY_MARGIN_S
        if self.player_since is None or now-self.player_since<tick/1000.0+m:
            return False
        return now-sent>=self.timing.delay_ms/1000.0+m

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
            blind=self._blind_active()
            if blind:
                self.blind_no_guess=getattr(self,'blind_no_guess',0)+1
            alt=self._watchdog_alt(state,lost,now) if self.STUCK_WATCHDOG and not blind else None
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
