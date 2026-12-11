"""Snake (IQOS Flow) part of the decision recorder.

``decision_rec.Recorder`` calls :class:`FlowRecorder` for every decision tick of a Flow controller. It shares the
recorder's background writer, game directories, screenshot stream and runtime events (pause/resume, suspend,
new_round, loop gaps, focus changes); only the board/decision content is Flow specific.

One game = one ``FlowPlanner`` instance (a Start or a restart click builds a new controller + planner; recovery
probes keep the planner), so ``<root>/<UTC stamp>/`` holds exactly one round.

frames.jsonl (format ``flow-rec-1``), one line per tick with a recognised board:
  t, ts      recorder time / capture time (s since game start)
  c          controller instance number (changes when a recovery probe is adopted)
  wh         [cols, rows] (only when it changes and on keyframes)
  sn         snake cells head first [[x, y], ...] (only when the body changed, plus a keyframe every second)
  n          snake length          hd  heading u/d/l/r
  fd         food cells            ob  obstacle / unknown-sprite cells (only when changed or on keyframes)
  pg         head tween progress inside its cell (0..1)
  fc         head cell of the forecast state the planner used (when it differs from the observed head)
  pc, m, why, cand, pms   planner ran this tick / mode / reason / candidate scores / CPU ms
  d, dr      decided direction ('' = no key) / controller reason
  k, kt      key really sent and its time
  dly, per, tk, hz        input delay estimate ms / tick period ms / timing ms per cell / horizon cells
  cms        controller wall ms (vision excluded)
events.jsonl adds: game_start (grid, planner), geometry (grid/background change), grow (length change with the
time and cells since the previous meal), food_spawn, item_seen / item_gone (non-snake sprites with colour and
size, and whether the head reached them), speed (median ms per cell over the last moves, with length), turn
(key -> visible heading change latency), shrink, reversal, board_lost / board_back.
"""
from __future__ import annotations

import statistics
import time

FORMAT = "flow-rec-1"
KEYFRAME_S = 1.0
LEVEL_EVENTS = True        # v8: "level_change" and "barriers" events (level 2+ boards)
SPEED_EVERY = 20          # cells between "speed" events
_HD = {"up": "u", "down": "d", "left": "l", "right": "r"}
_OPP = {"up": "down", "down": "up", "left": "right", "right": "left"}

FRAME_KEYS = {
    "t": "recorder time, s since game start", "ts": "capture time, same clock", "c": "controller instance",
    "wh": "[cols, rows]", "sn": "snake head first", "n": "length", "hd": "heading u/d/l/r",
    "fd": "food cells", "ob": "obstacle / unknown sprite cells", "pg": "head tween progress",
    "fc": "forecast head used by the planner", "pc": "planner ran", "m": "planner mode", "why": "planner reason",
    "cand": "planner candidates [dir, score, note]", "pms": "planner ms", "d": "decided direction",
    "rp": "v17 core replan event", "lvl": "core route robustness level (3 late+early, 2 late, 1 early landing fatal (v18) or wall turn (v17), 0 on time)",
    "st": "v17 progress-monitor stage", "ch": "v17 chained second key", "kz": "v17 key schedule [x, y, dir, chained]",
    "dr": "controller reason", "k": "key sent", "kt": "key time", "dly": "input delay ms",
    "per": "tick period ms", "tk": "ms per cell (timing)", "hz": "forecast horizon cells", "cms": "controller ms",
    "it": "item target chosen by the planner [cell, kind] (v3)",
    "lat": "learned key-to-snapshot latency ms (v2)", "slk": "send slack ms before the landing snapshot (v2)",
    "rs": "recogniser reason when not plain ok", "cf": "recognition confidence when < 1",
}


def _dv(d):
    return getattr(d, "value", d) if d is not None else None


def _cells(s):
    return sorted([c[0], c[1]] for c in s) if s else []


class FlowRecorder:
    """Per-game Flow state. ``rec`` is the owning ``decision_rec.Recorder`` (writer, clock, events)."""

    def __init__(self, rec):
        self.rec = rec
        self.reset()

    def reset(self):
        self.prev_snake = None
        self.prev_food = None
        self.prev_obs = None
        self.prev_wh = None
        self.key_t = -1e9
        self.last_meal_t = None
        self.last_meal_cells = 0
        self.cells = 0
        self.move_log = []          # (t, cells) for speed
        self.speed_mark = 0
        self.items = {}             # cell -> dict(first_t, rgb, area)
        self.pending_turn = None    # (t_sent, direction)
        self.board_lost = None
        self.geometry_n = 0
        self.max_len = 0
        self.level = None           # v8: last HUD level seen with a recognised board
        self.barriers = None        # v8: barrier cells of the current level

    # ------------------------------------------------------------------ tick
    def tick(self, ctl, observation, now, frame, decision, cms):
        rec = self.rec
        state = getattr(observation, "state", None)
        planner = getattr(ctl, "flow_planner", None)
        key = planner if planner is not None else ctl
        if key is not rec.game and (state is not None or rec.game is None):
            rec._new_game(key, ctl, game="flow")
            self.reset()
            rec.event("game_start_flow", planner=type(planner).__name__ if planner is not None else "legacy",
                      controller_planner=getattr(ctl, "FLOW_PLANNER", None))
        core = getattr(planner, "core17", None) if getattr(ctl, "FLOW_CORE_V17", False) else None
        if core is not None:
            planner = core              # v17: the core's stats, mode and reason are the planner fields
        if rec.t0 is None:
            return
        mono = rec.now
        rec._snapshot(frame, mono)
        tracker = getattr(ctl, "tracker", None)
        geo_n = getattr(tracker, "adaptations", 0)
        if geo_n != self.geometry_n:
            self.geometry_n = geo_n
            rec.event("geometry", **{k: (list(v) if isinstance(v, tuple) else v)
                                     for k, v in (getattr(tracker, "geometry", None) or {}).items()})
        if state is None:
            if self.board_lost is None:
                self.board_lost = mono
                rec.event("board_lost", reason=(getattr(observation, "reason", "") or "")[:120],
                          last_len=len(self.prev_snake or ()), last_head=list(self.prev_snake[0]) if self.prev_snake else None)
            return
        if self.board_lost is not None:
            rec.event("board_back", gap_s=round(mono - self.board_lost, 3), n=len(state.snake))
            self.board_lost = None
        if rec.pending is not None:
            rec._emit_frame(rec.pending)
            rec.pending = None
        rec.ticks += 1
        ts = float(getattr(state, "timestamp", 0.0) or 0.0)
        r = {"t": rec.rel(mono), "ts": rec.rel(ts) if ts else None}
        cid = rec.ctl_ids.get(id(ctl))
        if cid is None:
            cid = rec.ctl_ids[id(ctl)] = len(rec.ctl_ids) + 1
        r["c"] = cid
        keyframe = mono - self.key_t >= KEYFRAME_S
        if keyframe:
            self.key_t = mono
            r["kf"] = 1
        wh = (state.width, state.height)
        if wh != self.prev_wh or keyframe:
            r["wh"] = list(wh)
        snake = tuple(state.snake)
        if snake != self.prev_snake or keyframe:
            r["sn"] = [[c[0], c[1]] for c in snake]
        r["n"] = len(snake)
        hd = _dv(getattr(state, "direction", None))
        r["hd"] = _HD.get(hd, "")
        food = frozenset(state.food)
        r["fd"] = _cells(food)
        obs = frozenset(getattr(state, "obstacles", ()) or ())
        if obs != self.prev_obs or keyframe:
            r["ob"] = _cells(obs)
        det = getattr(tracker, "last_detection", None)
        if det is not None:
            try:
                r["pg"] = round(float(det.progress), 2)
            except Exception:
                pass
        self._level_events(ctl, det, r, snake)
        reason = getattr(observation, "reason", "ok")
        if reason not in ("ok", "confirmed frame"):
            r["rs"] = str(reason)[:40]
        conf = getattr(state, "confidence", 1.0)
        if conf < 1.0:
            r["cf"] = round(conf, 2)
        self._events(state, snake, food, obs, det, frame, mono, hd)
        # ---- planner
        fc = getattr(ctl, "flow_forecast", None)
        if planner is not None:
            st = getattr(planner, "stats", None) or {}
            calls = st.get("calls")
            if calls is not None and calls != rec.planner_calls:
                if rec.planner_calls is not None or calls == 1:
                    r["pc"] = 1
                    r["m"] = getattr(planner, "last_mode", None)
                    r["why"] = (getattr(planner, "last_detail", "") or "")[:140]
                    cand = getattr(planner, "last_candidates", None)
                    if cand:
                        r["cand"] = cand
                    ms = getattr(planner, "last_ms", None)
                    if ms is not None:
                        r["pms"] = round(ms, 2)
                    if fc is not None and fc.snake and fc.snake[0] != snake[0]:
                        r["fc"] = [fc.snake[0][0], fc.snake[0][1]]
                    cd = getattr(ctl, "flow_core_dec", None) if core is not None else None
                    if cd is not None:
                        if cd.replan:
                            r["rp"] = cd.replan
                        r["lvl"] = cd.level
                        if cd.stage:
                            r["st"] = cd.stage
                        if cd.chain:
                            r["ch"] = cd.chain
                        if cd.keys:
                            r["kz"] = [[k[0][0], k[0][1], k[1], int(k[2])] for k in cd.keys[:4]]
                rec.planner_calls = calls
            err = st.get("errors", 0) or 0
            if err != rec.planner_err:
                rec.event("planner_error", n=err - rec.planner_err)
                rec.planner_err = err
        fe = getattr(ctl, "flow_planner_errors", 0)
        if fe and fe != getattr(self, "_fe", 0):
            self._fe = fe
            rec.event("planner_exception_fallback", n=fe)
        plan = getattr(decision, "plan", None)
        if plan is not None:
            r["d"] = _HD.get(_dv(plan.direction), "")
            if plan.path:
                r["route"] = [[c[0], c[1]] for c in tuple(plan.path)[:14]]
        r["dr"] = (getattr(decision, "reason", "") or "")[:100]
        r["cms"] = round(cms * 1000, 2)
        tm = getattr(ctl, "timing", None)
        if tm is not None:
            try:
                r["dly"] = round(tm.delay_ms, 1)
                tk = tm.tick_ms
                if tk:
                    r["tk"] = round(tk, 1)
                r["hz"] = tm.horizon
                snap = getattr(tm, "snapshot", None)
                if snap is not None:
                    r["lat"] = round(tm.latency_ms, 1)
                    if tm.last_slack_ms is not None:
                        r["slk"] = round(tm.last_slack_ms, 1)
                    for row in tm.new_landings:
                        rec.event("turn_landing", **row)
                    tm.new_landings.clear()
                    tc = tm.tick_changes
                    if tc != getattr(self, "_tick_changes", 0):
                        self._tick_changes = tc
                        rec.event("tick_change", tick_ms=round(tm.tick_ms or 0.0, 1), n=tc)
                    if rec.ticks % 40 == 1:
                        rec.event("timing", **snap())
            except Exception:
                pass
        it = getattr(ctl, "flow_item_tracker", None)
        if it is not None and it.new_events:
            for e in it.new_events:
                e = dict(e)
                rec.event(e.pop("ev"), **e)
            it.new_events.clear()
        tg = getattr(ctl, "flow_item_target", None)
        if tg is not None:
            r["it"] = [list(tg[0]), tg[1]]
            ctl.flow_item_target = None
        if getattr(ctl, "period", None):
            r["per"] = round(ctl.period * 1000, 1)
        rec.pending = r
        rec.cur_state = state
        self.prev_snake, self.prev_food, self.prev_obs, self.prev_wh = snake, food, obs, wh

    # ------------------------------------------------------------------ v8 levels
    def _level_events(self, ctl, det, r, snake):
        """Log a level change (HUD "Nivel" with a recognised board) and each new barrier layout. Never raises."""
        if not LEVEL_EVENTS:
            return
        rec = self.rec
        try:
            lv_fn = getattr(ctl, "_flow_level", None)
            lv = lv_fn() if callable(lv_fn) else None
            bars = tuple(sorted(tuple(c) for c in (getattr(det, "barriers", ()) or ())))
            if lv is not None and lv != self.level:
                tm = getattr(ctl, "timing", None)
                hint = getattr(ctl, "flow_hud_hint", None) or {}
                if self.level is not None and lv > self.level:     # a new round's stale HUD read is not a change
                    rec.event("level_change", frm=self.level, to=lv, score=hint.get("score"),
                              time_left=hint.get("time_left"), len=len(snake), head=list(snake[0]) if snake else None,
                              barriers=[list(c) for c in bars],
                              timing_key=getattr(tm, "board_key", None),
                              seeded_from=getattr(tm, "_seeded_from", None),
                              tick_seed=round(float(getattr(tm, "seed_tick_ms", 0) or 0), 1) or None)
                self.level = lv
                r["lv"] = lv
            if bars != self.barriers:
                if bars or self.barriers:
                    rec.event("barriers", level=self.level, cells=[list(c) for c in bars])
                self.barriers = bars
        except Exception:
            pass

    # ------------------------------------------------------------------ derived events
    def _events(self, state, snake, food, obs, det, frame, mono, hd):
        rec = self.rec
        t = rec.rel(mono)
        prev = self.prev_snake
        if prev:
            moved = 0
            if snake[0] != prev[0]:
                try:
                    moved = snake.index(prev[0]) if prev[0] in snake else 1
                except ValueError:
                    moved = 1
                moved = max(1, min(moved, 4))
                self.cells += moved
                self.move_log.append((mono, moved))
                del self.move_log[:-60]
            if len(snake) > len(prev):
                since = round(mono - self.last_meal_t, 3) if self.last_meal_t is not None else None
                rec.event("grow", frm=len(prev), to=len(snake), by=len(snake) - len(prev), head=list(snake[0]),
                          dt_s=since, cells=self.cells - self.last_meal_cells,
                          ate=[list(c) for c in (self.prev_food or ()) if c in snake[:2]])
                self.last_meal_t, self.last_meal_cells = mono, self.cells
            elif len(snake) < len(prev) - 1:
                rec.event("shrink", frm=len(prev), to=len(snake), head=list(snake[0]))
            if self.pending_turn is not None and hd and hd == self.pending_turn[1] and snake[0] != prev[0]:
                rec.event("turn", key=_HD.get(hd), latency_s=round(mono - self.pending_turn[0], 3),
                          len=len(snake))
                self.pending_turn = None
            if self.cells - self.speed_mark >= SPEED_EVERY and len(self.move_log) >= 8:
                self.speed_mark = self.cells
                gaps = [(b[0] - a[0]) / b[1] for a, b in zip(self.move_log, self.move_log[1:]) if b[1]]
                if gaps:
                    rec.event("speed", ms_per_cell=round(statistics.median(gaps) * 1000, 1),
                              mean_ms=round(sum(gaps) / len(gaps) * 1000, 1), n=len(gaps), len=len(snake),
                              cells=self.cells)
        if self.last_meal_t is None:
            self.last_meal_t, self.last_meal_cells = mono, self.cells
        self.max_len = max(self.max_len, len(snake))
        if self.prev_food is not None:
            for c in food - self.prev_food:
                rec.event("food_spawn", cell=list(c), n_food=len(food), len=len(snake))
        # non-snake sprites (unknown icons are obstacles for the planner; record what they look like)
        cur = set(obs)
        for c in cur - set(self.items):
            info = {"first_t": t}
            try:
                info.update(self._item_look(c, det, frame))
            except Exception:
                pass
            self.items[c] = info
            rec.event("item_seen", cell=list(c), **{k: v for k, v in info.items() if k != "first_t"})
            rec._schedule_flush("item", mono)
        for c in set(self.items) - cur:
            info = self.items.pop(c)
            reached = bool(prev) and (c in snake[:2] or c == snake[0])
            rec.event("item_gone", cell=list(c), visible_s=round(t - info.get("first_t", t), 2),
                      head_reached=reached, len=len(snake))

    @staticmethod
    def _item_look(cell, det, frame):
        """Mean colour / size of the unknown sprite at ``cell`` (from the recogniser's pixel boxes)."""
        out = {}
        if det is None or frame is None:
            return out
        gx0, gy0 = det.roi[0], det.roi[1]
        px, py = det.pitch
        for (bx0, by0, bx1, by1), sp in zip(det.unknown_boxes, det.unknown):
            cu, cv = int(round(sp.u)), int(round(sp.v))
            if (cu, cv) != tuple(cell):
                continue
            patch = frame[by0:by1, bx0:bx1, :3].reshape(-1, 3).astype(int)
            if patch.size:
                sat = patch.max(1) - patch.min(1)
                sel = patch[sat > 25] if (sat > 25).any() else patch
                out["rgb"] = [int(v) for v in sel.mean(0)]
            out["area_cells"] = round(sp.area / max(1e-6, px * py), 3)
            out["box_cells"] = [round((bx1 - bx0) / px, 2), round((by1 - by0) / py, 2)]
            break
        return out

    # ------------------------------------------------------------------ keys
    def sent(self, ctl, direction, now):
        rec = self.rec
        if rec.t0 is None:
            return
        t = time.monotonic() if now is None else now
        d = _dv(direction)
        if rec.pending is not None:
            rec.pending["k"] = _HD.get(d, d)
            rec.pending["kt"] = rec.rel(t)
        rec.keys += 1
        st = getattr(ctl, "state", None)
        hd = _dv(getattr(st, "direction", None)) if st is not None else None
        if hd is not None and _OPP.get(hd) == d:
            rec.event("reversal", frm=_HD.get(hd), to=_HD.get(d))
        self.pending_turn = (t, d)
        rec.last_key = (rec.rel(t), d)

    def summary(self):
        return {"max_len": self.max_len, "cells": self.cells}
