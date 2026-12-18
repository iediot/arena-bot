"""Worker loop pacing (Qt-free). Used by ``app.DesktopWorker.run``."""
from __future__ import annotations

import time

# speed hunt: idle wait at the end of every worker loop. 15 ms of the ~55 ms loop (capture + vision +
# decision) was spent sleeping; with the speed power-up the player crosses a cell in ~83 ms, so only ~1.8 frames
# per cell were seen (2.7 at normal speed; rec 20261207T122700077Z). While a speed effect runs the wait drops to
# 3 ms (~+25 % frames per cell); otherwise unchanged.
LOOP_IDLE_S=0.015
LOOP_IDLE_FAST_S=0.003

def loop_idle_s(ctrl):
    try:
        return LOOP_IDLE_FAST_S if getattr(getattr(ctrl,'timing',None),'speed_factor',1.0)>1.0 else LOOP_IDLE_S
    except Exception:
        return LOOP_IDLE_S


class LoopPacer:
    """worker loop pacing by capture-to-capture PERIOD instead of a fixed idle wait.

    v16.5 slept a fixed 15 ms after every loop (3 ms during a speed effect), so any saving in capture/CV time
    only raised the frame rate (more CPU, same frames per cell needed). With ``LOOP_PACE`` the normal-speed loop
    keeps v16.5's measured live period (``LOOP_TARGET_S``, v16.4/v16.5 recordings p50 55-56 ms, 2.8-2.9 frames
    per cell) and the time the faster capture conversion saves is not spent on extra frames; during a speed
    effect the loop runs as fast as before (``LOOP_IDLE_FAST_S`` minimum idle). Never waits less than v16.5
    in any state that needs reaction (``LOOP_IDLE_FAST_S`` floor).

    ``RECOVERY_THROTTLE``: after ``RECOVERY_SLOW_AFTER_S`` of uninterrupted recovery with no recognised board
    (live rec 20261209T081509865Z: 13.5 min of a paused game at full capture rate; level transitions take
    ~8.2 s, so they never reach the threshold) the loop runs at ``RECOVERY_PERIOD_S`` and the full-display
    board search every ``RECOVERY_LOCATE_S`` instead of 1.5 s. Any recognised board, countdown pre-key,
    restart click or focus pause resets it (full rate from the next loop)."""
    LOOP_PACE=True                  # kill switch: False -> v16.5 fixed idle (loop_idle_s)
    LOOP_TARGET_S=0.055
    # v18d perf (§5.5): Snake runs pace to 30 ms once vision is ~3x cheaper (iqos_flow
    # HALF_RES_V18D / LOCKED_ROI_V18D): frame staleness 29.5 -> ~15 ms on average, send quantisation +-29 -> +-15 ms.
    # Maze (and LoopPacer() without a kind) keeps LOOP_TARGET_S. False: Snake at LOOP_TARGET_S again (v18c).
    FAST_FLOW_LOOP_V18D=True
    FLOW_LOOP_TARGET_S=0.030
    RECOVERY_THROTTLE=True          # kill switch
    RECOVERY_SLOW_AFTER_S=12.0
    RECOVERY_PERIOD_S=0.10
    LOCATE_S=1.5
    RECOVERY_LOCATE_S=4.0

    def __init__(self,kind=None):
        self.kind=kind
        self.started=None           # monotonic time of this loop's capture
        self.lost_since=None        # start of the current no-board recovery stretch
        self.slow_loops=0

    def frame_start(self,now):
        self.started=now

    def reset_recovery(self):
        self.lost_since=None

    def note(self,ctrl,result=None,round_update=None,now=None):
        """Update the recovery clock after a processed frame."""
        now=time.monotonic() if now is None else now
        if (getattr(ctrl,'state',None) is not None or not getattr(ctrl,'recovering',False)
                or getattr(result,'prekey',False) or getattr(round_update,'clicked',False)):
            self.lost_since=None
        elif self.lost_since is None:
            self.lost_since=now

    def slow(self,now=None):
        if not self.RECOVERY_THROTTLE or self.lost_since is None:
            return False
        now=time.monotonic() if now is None else now
        return now-self.lost_since>=self.RECOVERY_SLOW_AFTER_S

    def target_s(self):
        """Normal-speed loop period: FLOW_LOOP_TARGET_S on Snake runs (FAST_FLOW_LOOP_V18D), else LOOP_TARGET_S."""
        if self.FAST_FLOW_LOOP_V18D and self.kind=='flow':
            return self.FLOW_LOOP_TARGET_S
        return self.LOOP_TARGET_S

    def locate_interval(self,now=None):
        return self.RECOVERY_LOCATE_S if self.slow(now) else self.LOCATE_S

    def idle_s(self,ctrl,now=None):
        now=time.monotonic() if now is None else now
        base=loop_idle_s(ctrl)
        if self.slow(now):
            self.slow_loops+=1
            target=self.RECOVERY_PERIOD_S
        elif not self.LOOP_PACE:
            return base
        elif base<LOOP_IDLE_S:      # speed effect: as fast as v16.5
            return base
        else:
            target=self.target_s()
        if self.started is None:
            return max(base,target)
        return max(LOOP_IDLE_FAST_S,target-(now-self.started))
