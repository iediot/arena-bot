"""One shared directional-dispatch rule for the app and native validation."""

# IQOS Maze client key throttle (public main.4d6e9cc4.js F3, Ye/Xe): a key sent
# less than MIN_CHANGE_S after the last ACCEPTED key is dropped by the client,
# and so is the same direction less than MIN_SAME_S after it. The client keeps
# no queue. These are the client values exactly, with no added margin.
MIN_CHANGE_S=0.070
MIN_SAME_S=0.100

def should_send(controller,decision):
    if (getattr(decision,'prekey',False) and not decision.stop and decision.plan is not None
            and decision.plan.direction is not None and getattr(controller,'recovering',False)):
        # level-start countdown pre-key (arena_bot/countdown.py): no recognised state exists yet (the board is
        # dimmed); the decision is only produced while the runtime is recovering, and is never tracked.
        return True
    if decision.stop or decision.plan is None or decision.plan.direction is None or controller.state is None:
        return False
    timing=controller.timing
    return (timing is None or timing.tick_ms is None
            or (getattr(controller,'kind','flow')=='maze' and getattr(timing,'heading',False) is None)
            or getattr(decision,'retry',False)
            or decision.plan.direction!=controller.state.direction)

def cadence_ok(last,direction,now):
    """True if a key ``direction`` tapped at ``now`` complies with the client
    throttle. ``last`` = (monotonic time right after the last SUCCESSFUL tap,
    its direction), or None before the first tap."""
    if last is None:
        return True
    gap=now-last[0]
    return gap>=MIN_CHANGE_S and (direction!=last[1] or gap>=MIN_SAME_S)

def defer_command(controller,direction,now):
    """Tell the controller that its returned ``direction`` was NOT sent (cadence
    gate). It rolls back its issue bookkeeping so the next frame plans again
    and sends the key then, if it is still wanted. A ContinuousController
    delegates to its active controller (a plan is only returned there when
    it is not recovering). True if a rollback happened."""
    if getattr(controller,'recovering',False):
        return False
    inner=getattr(controller,'active',controller)
    fn=getattr(inner,'command_deferred',None)
    return bool(fn(direction,now)) if fn is not None else False


def _flow_key_hold_s():
    """Snake key hold in seconds (ARENA_FLOW_KEY_HOLD_MS, default 70 ms; 0 = instant tap as in v1).

    IQOS Flow reads ``key.isDown`` once per animation frame, so a key whose
    down and up arrive within one frame is never seen. Maze listens to keydown
    events and keeps the instant tap."""
    import os
    raw=os.environ.get('ARENA_FLOW_KEY_HOLD_MS','70')
    try:
        ms=float(raw)
    except ValueError:
        ms=70.0
    return max(0.0,min(250.0,ms))/1000.0

FLOW_KEY_HOLD_S=_flow_key_hold_s()

def flow_tap(io,direction,kind,hold_s=None):
    """``io.tap`` with the Snake key hold; Maze (and IO objects without ``hold``) tap as before."""
    hold=FLOW_KEY_HOLD_S if hold_s is None else hold_s
    if kind=='flow' and hold>0:
        try:
            return io.tap(direction,hold=hold)
        except TypeError:
            pass
    return io.tap(direction)


# v18.7: a timed key carries the monotonic instant at which its lead
# equals the target (Decision.post_at); the worker holds the post until then. The game buffers a key per server tick,
# so the post instant only has to fall inside the right tick window; holding to the computed instant removes the loop's
# +-15 ms send quantisation and the frame-to-key spread. A deadline further away than PRECISE_MAX_HOLD_S is not held
# (the key goes at once, as before).
PRECISE_MAX_HOLD_S = 0.08
PRECISE_SPIN_S = 0.002


def hold_until(deadline, cancel=None, clock=None, max_hold_s=PRECISE_MAX_HOLD_S, spin_s=PRECISE_SPIN_S):
    """Wait until monotonic ``deadline`` (a coarse wait, then a short spin for the last ``spin_s``). Returns the
    seconds held (0.0: no hold: past, None, or more than ``max_hold_s`` away). ``cancel``: an Event that ends it."""
    import time
    clock = time.monotonic if clock is None else clock
    if deadline is None:
        return 0.0
    t0 = clock()
    rem = deadline - t0
    if rem <= 0.0 or rem > max_hold_s:
        return 0.0
    if rem > spin_s:
        if cancel is not None:
            if cancel.wait(rem - spin_s):
                return clock() - t0
        else:
            time.sleep(rem - spin_s)
    while clock() < deadline:
        if cancel is not None and cancel.is_set():
            break
    return clock() - t0
