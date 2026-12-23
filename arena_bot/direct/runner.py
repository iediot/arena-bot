"""Script-mode loop: messages in, keys out. No screen capture, no OCR, no Qt (the app's worker calls ``run``)."""
from __future__ import annotations

import time
from typing import Callable, Optional

from .flow_bot import DirectFlowController
from .maze_state import MazeDirectState


class DirectRunner:
    STALE_TICKS = 1.0          # a tick older than this many tick periods (replayed, or delayed) gets no key

    def __init__(self, source, sender=None, game: str = "flow", recorder=None, clock=time.monotonic,
                 say: Callable[[str], None] = lambda s: None, restarter=None):
        self.source, self.sender, self.game = source, sender, game
        self.recorder, self.clock, self.say = recorder, clock, say
        self.restarter = restarter     # v19.11: autorestart.ScriptRestart (None: the user starts each round)
        self._verdicts_seen = 0
        self._outside_seen = 0         # v19.12
        self._notes_seen = 0           # v19.13
        self.flow = DirectFlowController(observes_outgoing=getattr(source, "observes_outgoing", False), clock=clock)
        self.maze = MazeDirectState()
        self.rounds = []           # (levels cleared, total score, won) per finished Flow round
        self.last_status = ""
        self.stale_skipped = 0

    def handle(self, ev) -> Optional[str]:
        """One source event. Returns the key letter pressed, if any."""
        if self.recorder is not None:
            self.recorder.event(ev)
        m = ev.msg
        name = str(m.get("event") or m.get("type") or "")
        if name.startswith("maze:") or self.game == "maze":
            if not ev.outgoing:
                self.maze.feed(m, ev.at)
            return None                 # Maze: state only in direct-v1 (decisions stay with the vision bot)
        before = self.flow.state.phase
        d = self.flow.on_message(m, ev.at, outgoing=ev.outgoing)
        st = self.flow.state
        if st.phase == "over" and before != "over":
            self.rounds.append((st.levels_cleared, st.total_score, st.won))
            gate = self.flow.verdict if self.flow.verdict and self.flow.verdict[0] == st.round_no else None
            ended = ("abandoned (restart gate)" if gate and gate[1] == "abandon" and not st.won
                     else "all 5 levels cleared" if st.won else f"died in level {st.level}")
            self._status(f"Round over: {ended} · score {st.total_score}")
            if self.restarter is not None:
                if (st.end_msg or {}).get("event") == "levelEnded":
                    self.restarter.round_over(ev.at, st.won)
                else:
                    self.restarter.cancel(ev.at, "session replaced")
        if self.restarter is not None and not ev.outgoing and name == "levelPrepared":
            msg = self.restarter.level_prepared(ev.at)
            if msg:
                self._status(msg)
        if self.flow.verdict_count > self._verdicts_seen:      # v19.12: a counter (verdicts keeps only the last 32)
            self._verdicts_seen = self.flow.verdict_count
            _rn, v, proj, why, gate_on = self.flow.verdicts[-1]
            if self.recorder is not None and hasattr(self.recorder, "note"):
                self.recorder.note(ev.at, "restart_gate", verdict=v, proj=proj, why=why, gate=gate_on)
            self._status(f"Restart gate: {v}{'' if gate_on else ' (gate off)'} · {why}")
        if self.flow.outside_count > self._outside_seen:       # v19.12: manual (outside) key input
            n = min(self.flow.outside_count - self._outside_seen, len(self.flow.outside_log))
            self._outside_seen = self.flow.outside_count
            for at, letter, tick in self.flow.outside_log[-n:] if n else ():
                if self.recorder is not None and hasattr(self.recorder, "note"):
                    self.recorder.note(at, "outside_input", direction=letter, tick=tick, level=st.level,
                                       total=self.flow.outside_count)
            self._status(f"Manual input detected ({self.flow.outside_log[-1][1]}): the bot plans around it; "
                         "keep hands off the arrows")
        if getattr(self.flow, "note_count", 0) > self._notes_seen:    # v19.13: loop breaks, landing vetoes, replans
            n = min(self.flow.note_count - self._notes_seen, len(self.flow.notes))
            self._notes_seen = self.flow.note_count
            for at, kind, fields in self.flow.notes[-n:] if n else ():
                if self.recorder is not None and hasattr(self.recorder, "note"):
                    self.recorder.note(at, kind, **fields)
        if d is None or d.key is None:
            return None
        now = self.clock()
        if now - ev.at > self.STALE_TICKS * st.tick_ms / 1000.0:
            self.stale_skipped += 1
            self.flow._decided_tick = -1        # decide again on the next fresh tick
            return None
        if self.sender is not None:
            self.sender.tap(d.key)
        self.flow.note_pressed(d.key, now)
        if self.recorder is not None:
            self.recorder.key(d.key, now, d.reason)
        self._status(f"L{st.level} · len {len(st.snake)} · score {st.total_score} · {d.key}: {d.reason[:60]}")
        return d.key

    def tick_restart(self, cancelled=lambda: False) -> None:
        """v19.11: let the auto restart scan / click between rounds (no-op while a round runs)."""
        if self.restarter is None:
            return
        msg = self.restarter.tick(cancelled)
        if msg:
            self._status(msg)

    def _status(self, text):
        if text != self.last_status:
            self.last_status = text
            self.say(text)

    def run(self, cancel, poll_s: float = 0.02):
        """Until ``cancel`` (a threading.Event) is set."""
        while not cancel.is_set():
            for ev in self.source.poll(poll_s):
                self.handle(ev)
                if cancel.is_set():
                    break
            self.tick_restart(cancel.is_set)
