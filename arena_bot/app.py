from __future__ import annotations

import sys
import time
import threading
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QRect, QPoint, QEvent
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QPushButton,QComboBox,
    QSpinBox,QDoubleSpinBox,QCheckBox,QHBoxLayout,QVBoxLayout,QFormLayout,QGroupBox,
    QFileDialog,QMessageBox,QPlainTextEdit,QSplitter,QScrollArea)
from .lab import LocalGame
from .profile import Profile, apply_maze_platform_flags, maze_platform_flags
from .controller import Controller
from .dispatch import should_send,cadence_ok,defer_command,flow_tap,hold_until
from .vision import VisionConfig, VisionTracker
from .native import (InvalidPointError, InvalidROIError, NativeError, NativePermissionError,
                     NativeUnavailableError)
from .platform import DesktopIO     # this OS's backend class (macOS: native.DesktopIO)

ROOT=Path(__file__).resolve().parent.parent
_NO_OVERLAY=object()        # publish(): "no overlay update" (display off or non-Maze)

def qimage(rgb):
    rgb=np.ascontiguousarray(rgb,dtype=np.uint8)
    return QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()

def native_rect(rect):
    """Qt global logical rect (x, y, w, h) -> desktop units of the I/O backend, as ints.

    macOS: identical (Qt and Quartz both use points). Windows/X11: the backends use physical pixels while Qt
    scales each screen by its devicePixelRatio around the screen's top-left corner (which Qt keeps at its
    native position), so native = origin + (logical - origin) * ratio."""
    x,y,w,h=(float(v) for v in rect)
    if sys.platform=='darwin':
        return (int(round(x)),int(round(y)),int(round(w)),int(round(h)))
    try:
        from PySide6.QtGui import QGuiApplication
        screen=QGuiApplication.screenAt(QPoint(int(x+w/2),int(y+h/2))) or QGuiApplication.primaryScreen()
        d=float(screen.devicePixelRatio())
        g=screen.geometry()
        ox,oy=float(g.x()),float(g.y())
    except Exception:
        d,ox,oy=1.0,0.0,0.0
    return (int(round(ox+(x-ox)*d)),int(round(oy+(y-oy)*d)),int(round(w*d)),int(round(h*d)))

def begin_activity(reason='Arena Vision Bot is playing'):
    """Keep the running bot responsive while it plays: macOS opts out of App Nap/timer throttling (only once
    the native layer has loaded Foundation, never a cold PyObjC import), Windows keeps the system and display
    awake with 1 ms timers and no power throttling. Returns an opaque token for end_activity(), or None where
    unavailable. Never focuses or changes windows. See ``platform.begin_activity``."""
    from .platform import begin_activity as platform_begin
    return platform_begin(reason)

def end_activity(token):
    if token is not None:
        from .platform import end_activity as platform_end
        platform_end(token)

def maze_roi(board,bounds):
    """Capture ROI for a located Maze board (global points): the CV-owned padded
    region (adapters.maze_capture_roi), so a later stage whose board grows stays
    fully inside the capture. Falls back to the tight rect if unavailable."""
    try:
        from .adapters import maze_capture_roi
    except ImportError:
        return list(board)
    return [int(v) for v in maze_capture_roi(board,bounds)]

# speed hunt idle wait + loop pacing: Qt-free module (unit tests import it without PySide6).
from .pacing import LOOP_IDLE_S, LOOP_IDLE_FAST_S, loop_idle_s, LoopPacer  # noqa: F401

def mask_rects(image,bounds,rects,keep=None,fill=200):
    """Blank ``rects`` (global logical points) inside a capture of ``bounds``.

    Used before full-display board relocation so the bot's own windows can never
    be located as the game board. ``keep`` (the current board ROI) is restored:
    relocation only runs while Chrome is frontmost, so the part of a bot window
    overlapping the board is behind Chrome and shows the real game."""
    bx,by,bw,bh=bounds
    if image is None or not rects or bw<=0 or bh<=0:
        return image
    sx,sy=image.shape[1]/bw,image.shape[0]/bh
    def span(r):
        x0,y0=max(r[0],bx),max(r[1],by)
        x1,y1=min(r[0]+r[2],bx+bw),min(r[1]+r[3],by+bh)
        if x1<=x0 or y1<=y0:
            return None
        return (round((y0-by)*sy),round((y1-by)*sy),round((x0-bx)*sx),round((x1-bx)*sx))
    spans=[s for s in map(span,rects) if s]
    if not spans:
        return image
    out=image.copy()
    for y0,y1,x0,x1 in spans:
        out[y0:y1,x0:x1]=fill
    k=span(keep) if keep is not None and len(keep)==4 else None
    if k:
        y0,y1,x0,x1=k
        out[y0:y1,x0:x1]=image[y0:y1,x0:x1]
    return out

TARGET_WINDOW_MIN=(300,200)   # smaller Chrome windows are child bubbles/popups, never the board window
TARGET_NAME='Chrome/IQOS CLUB'   # the game may run in a Chrome tab or in the installed IQOS CLUB web app
WINDOW_TOLERANCE_PX=2         # runtime: rect jitter (Retina rounding, toolbar animation) is not a move

def target_window(io,window_id=None):
    """``(window_id, rect)`` of the frontmost target (Chrome) window that holds the board, else None.
    Read-only (no focus/input).

    Walks the on-screen layer-0 windows front to back like the strict frontmost guard; any other app's
    window first means None. Small Chrome-owned windows (status bubble, omnibox/autofill popups, find bar)
    are skipped. runtime: with ``window_id`` (the board's window, ``kCGWindowNumber``) that window is
    returned even when a larger Chrome popup/bubble (download, translate, permission prompt) sits above it,
    so such a popup no longer reads as "Chrome window moved"; if the board window is gone the first
    candidate is returned (its id differs: the tracker treats it as a real change). Fakes may provide
    ``io.target_window_bounds()`` (no window ids) instead.

    (IQOS CLUB app): the frontmost target may be a Chrome web app SHIM; it owns the PWA window, so the
    walk follows the frontmost PID as before (the PWA window when the PWA is in front). Windows of other
    target processes (``io.is_target_pid``: Chrome <-> its shims) also count, in window-list order, so the
    window picked is the top target window, the one keys go to (``DesktopIO._frontmost_pid``)."""
    own=getattr(io,'target_window_bounds',None)
    if own is not None:
        rect=own()
        return (None,tuple(int(round(v)) for v in rect)) if rect else None
    finder=getattr(io,'find_target_window',None)
    if callable(finder):              # every desktop backend (platform/*.py) implements it
        try:
            return finder(window_id,min_size=TARGET_WINDOW_MIN)
        except Exception:
            return None
    from .platform.macos import quartz_target_window
    return quartz_target_window(io,window_id,TARGET_WINDOW_MIN)

def front_target_window(io):
    """Global rect (x, y, w, h, points) of the frontmost target (Chrome) window that can hold the board,
    else None (see ``target_window``)."""
    got=target_window(io)
    return None if got is None else got[1]


class WindowTracker:
    """Follows the target window's geometry so a dragged/resized/restored
    Chrome window is noticed BEFORE a stale-coordinate frame can drive a key.

    ``poll()`` -> 'steady' (unchanged since the last commit), 'moving' (changed,
    not yet stable), 'settled' (changed and stable for ``settle_s``: relocate,
    then ``commit()``), or 'unknown' (geometry unavailable: no gating).

    runtime (false "Paused: Chrome window moved"): rects within ``tolerance`` px are the same
    geometry; with ``locate`` (``window_id -> (window_id, rect) | None``) the board's own window is
    followed by id instead of "the first Chrome window", and a different window id is a real change;
    ``unchanged()`` treats unavailable geometry as unchanged, like ``poll()`` ('unknown')."""
    def __init__(self,read,settle_s=.25,clock=time.monotonic,tolerance=WINDOW_TOLERANCE_PX,locate=None):
        self.read,self.settle_s,self.clock=read,settle_s,clock
        self.tolerance=tolerance
        self.locate=locate
        self.anchor=None          # window rect the current board ROI belongs to
        self.anchor_id=None       # its window id (None: unknown / fake io)
        self.pending=None         # latest differing rect while moving/settling
        self.pending_id=None
        self.since=0.0
    def _geom(self):
        if self.locate is not None:
            return self.locate(self.anchor_id)
        rect=self.read()
        return None if rect is None else (None,tuple(rect))
    def same(self,a,b):
        return (a is not None and b is not None and len(a)==len(b)
                and all(abs(x-y)<=self.tolerance for x,y in zip(a,b)))
    @staticmethod
    def _same_id(a,b):
        return a is None or b is None or a==b
    def poll(self):
        g=self._geom()
        if g is None:
            return 'unknown'
        wid,rect=g
        now=self.clock()
        if self.anchor is None:
            self.anchor,self.anchor_id=rect,wid
            return 'steady'
        if self.pending is None:
            if self.same(rect,self.anchor) and self._same_id(wid,self.anchor_id):
                if self.anchor_id is None:
                    self.anchor_id=wid
                return 'steady'
            self.pending,self.pending_id,self.since=rect,wid,now
            return 'moving'
        if not (self.same(rect,self.pending) and self._same_id(wid,self.pending_id)):
            self.pending,self.pending_id,self.since=rect,wid,now
            return 'moving'
        return 'settled' if now-self.since>=self.settle_s else 'moving'
    def commit(self,rect=None):
        if rect is not None and rect!=self.pending:
            self.anchor,self.anchor_id=rect,(self.pending_id if self.same(rect,self.pending) else None)
        else:
            self.anchor,self.anchor_id=self.pending,self.pending_id
        self.pending=self.pending_id=None
    def unchanged(self,strict=False):
        """Fresh read right before an input: True unless the window is provably not at the committed
        anchor (beyond the tolerance, or another window) or is still settling. Unavailable geometry is
        'unknown' as in ``poll()``: unchanged, except with ``strict`` (restart clicks), where only a
        readable, matching geometry passes."""
        if self.anchor is None:
            return True
        g=self._geom()
        if g is None:
            return not strict
        if self.pending is not None:
            return False
        wid,rect=g
        return self.same(rect,self.anchor) and self._same_id(wid,self.anchor_id)
    def hold(self):
        """Treat the current geometry as unsettled for ``settle_s`` (focus regain,
        un-minimise: restore animations/Space switches show transitional pixels)."""
        if self.anchor is not None:
            g=self._geom()
            self.pending,self.pending_id=(g[1],g[0]) if g is not None else (self.anchor,self.anchor_id)
            self.since=self.clock()

class _WindowGuardIO:
    """``io`` for the restart automation: a click is only sent while the target
    window is still where the scanned click point was computed."""
    def __init__(self,io,ok):
        self._io,self._ok=io,ok
    def __getattr__(self,name):
        return getattr(self._io,name)
    def click(self,*args,**kwargs):
        if not self._ok():
            return False
        return self._io.click(*args,**kwargs)

def shifted_roi(roi,old,new,displays):
    """``roi`` translated with its window (same size only), kept inside the
    display that holds the moved window's centre; None if not applicable."""
    if old is None or new is None or tuple(old[2:])!=tuple(new[2:]):
        return None
    dx,dy=new[0]-old[0],new[1]-old[1]
    x,y,w,h=roi[0]+dx,roi[1]+dy,roi[2],roi[3]
    cx,cy=new[0]+new[2]/2,new[1]+new[3]/2
    for d in displays:
        if d.x<=cx<d.x+d.width and d.y<=cy<d.y+d.height:
            x0,y0=max(x,int(d.x)),max(y,int(d.y))
            x1,y1=min(x+w,int(d.x+d.width)),min(y+h,int(d.y+d.height))
            if x1-x0>=40 and y1-y0>=40:
                return [x0,y0,x1-x0,y1-y0]
    return None

def transient_cause(exc):
    """Short pause reason when ``exc`` is a transient desktop condition that the
    continuous loop waits out, else None (fatal: stop).

    Transient: no active display (asleep, locked, lid closed, reconfigured), a
    capture region or click point no longer on a display (monitor removed,
    Chrome moved), a failed screen capture or nil Quartz event. Fatal: missing
    Screen Recording/Accessibility permission, missing PyObjC/macOS, and any
    other exception (a programming error)."""
    if isinstance(exc,(NativePermissionError,NativeUnavailableError)):
        return None
    text=str(exc)
    if isinstance(exc,(InvalidROIError,InvalidPointError)):
        if 'no active display' in text:
            return 'no active display (asleep, locked or changed)'
        if isinstance(exc,InvalidROIError):
            return 'board region off-screen · finding the board'
        return 'game button off-screen · waiting' if 'not on any active display' in text else None
    if isinstance(exc,NativeError):
        if 'captur' in text:
            return 'screen capture failed · retrying'
        if 'DisplayList' in text:
            return 'no active display (asleep, locked or changed)'
        return 'desktop input/output failed · retrying'
    return None

def feed_hud(hud,ctrl,frame,now=None):
    """Offer the captured frame to the HUD reader and push its hints to the planner(s). Never raises."""
    try:
        from .hud import apply_hints,board_geometry
        hud.offer(frame,board_geometry(ctrl),now)
        hints=hud.hints(now)
        apply_hints(ctrl,hints)
        key=(hints.get('lives'),hud.reads//10)
        if key!=getattr(hud,'_logged',None):      # recorder: lives changes + one row per ~10 readings
            hud._logged=key
            from . import decision_rec
            rec=decision_rec.recorder()
            if rec is not None and rec.t0 is not None:
                rec.event('hud',lives=hints.get('lives'),time_left=hints.get('time_left'),
                          score=hints.get('score'),raw=dict(hud.last_raw),text=list(getattr(hud,'last_text',[]) or []),
                          reads=hud.reads,errors=hud.errors)
    except Exception:
        hud.errors+=1

def vision_config(profile):
    # The Snake recognizer has exactly five semantic classes. Maze adds enemies.
    palette={k:v for k,v in profile.palette.items() if k != "enemy"}
    cfg=VisionConfig(cols=profile.cols,rows=profile.rows,palette=palette,tolerance=profile.tolerance,wrap=profile.wrap)
    return cfg

# Maze goal kinds shown in the board overlay and status line. Controller notes
# ("Pipelined: ", "Escape (...): ", "Parked re-plan: ", "rejected ...: ") prefix
# planner reasons and planner notes (e.g. exit timing) follow them, so the goal
# is the FIRST planner phrase found in the reason.
GOAL_STYLE={'blue':('#36c5ff',4,'eat blue flame'),'powerup':('#55e2af',3,'power-up'),
            'escape':('#ff9d5c',3,'escape flames'),'orb':('#9db7d8',2,'required blue orb'),
            'dots':('#9db7d8',2,'dots')}
_GOAL_PHRASES=(('eat blue flame','blue'),('power-up in','powerup'),('blue orb in','orb'),
               ('bonus in','orb'),('pellet in','dots'),('flee','escape'),('cornered','escape'),
               ('trapped','escape'),('caught','escape'))

def plan_goal(plan):
    """'blue' | 'powerup' | 'orb' | 'dots' | 'escape' for a plan with a route, else None.

    'orb' = a required blue orb (mandatory collectible like a dot, never a power-up
    and never the edible-flame hunt). Unknown reasons fall back to 'dots', or to
    'escape' for a controller escape forecast."""
    if plan is None or not getattr(plan,'path',None):
        return None
    reason=plan.reason or ''
    found=[(reason.find(phrase),goal) for phrase,goal in _GOAL_PHRASES if phrase in reason]
    if found:
        return min(found)[1]
    return 'escape' if 'Escape (' in reason else 'dots'

def maze_summary(state,plan=None):
    """Status-line counts.

    Required collectibles = white dots + blue orbs (``pellets``; ``bonuses`` is the
    blue-orb subset kept for compatibility). Power-ups = effect icons only (with
    their kinds when the recogniser reports ``powerup_kinds``). Dangerous and
    edible (blue) flames are counted separately; a cell reported as both is
    dangerous (danger wins)."""
    orbs=frozenset(getattr(state,'bonuses',None) or ())
    required=state.pellets|orbs
    danger=state.enemies|state.frozen_enemies|state.hazards
    edible=frozenset(getattr(state,'edible_enemies',None) or ())-danger
    frozen=state.frozen_enemies-state.hazards
    dangerous=len(state.enemies-frozen-state.hazards)
    parts=[f'{len(required)} required ({len(orbs & required)} blue orbs)',
           f'{dangerous} dangerous flame'+('' if dangerous==1 else 's'),
           f'{len(edible)} blue flame'+('' if len(edible)==1 else 's')+' (edible)']
    if frozen:
        parts.append(f'{len(frozen)} frozen (blocked)')
    power=f'{len(state.powerups)} power-up'+('' if len(state.powerups)==1 else 's')
    kinds=sorted(k for c,k in (getattr(state,'powerup_kinds',None) or ()) if c in state.powerups)
    if kinds:
        names={'utility':'heart'}
        power+=' ('+', '.join(f'{kinds.count(k)} {names.get(k,k)}' for k in sorted(set(kinds)))+')'
    parts.append(power)
    if state.hazards:
        parts.append(f'{len(state.hazards)} unknown hazards')
    goal=plan_goal(plan)
    if goal:
        parts.append('goal: '+GOAL_STYLE[goal][2])
    return ' · '+' · '.join(parts)

class BoardView(QWidget):
    sampled=Signal(int,int)
    # Live Chrome frames are drawn under this translucent tint so the bot's own
    # diagnostic copy of the board never looks like a gray IQOS wall lattice to a
    # full-display board relocation.
    TINT=QColor(24,96,220,165)
    def __init__(self):
        super().__init__()
        self.rgb=None
        self.image=None        # QImage converted lazily, once per frame, on first paint
        self.tint=False
        self.plan=None
        self.overlay=None      # Maze: {'edible': cells, 'plan': recent route} from the worker
        self.cols=self.rows=20
        self.empty_text='Choose a local game or capture a board'
        self.rect=QRect()
        self.setMinimumSize(420,420)
    def set_frame(self,rgb,plan=None,cols=20,rows=20):
        self.rgb=rgb
        self.image=None
        self.plan=plan
        self.cols,self.rows=cols,rows
        if rgb is None:
            self.overlay=None
        self.update()
    def set_overlay(self,overlay):
        self.overlay=overlay
        self.update()
    def shown_plan(self):
        """The decision's own plan, else the worker's recent route (kept briefly
        between keys so a hunt/route does not flicker)."""
        if self.plan is not None and self.plan.path:
            return self.plan
        return (self.overlay or {}).get('plan')
    def paintEvent(self,event):
        p=QPainter(self)
        p.fillRect(self.contentsRect(),QColor('#111923'))
        if self.rgb is None:
            p.setPen(QColor('#a1b5ca'))
            p.drawText(self.contentsRect(),Qt.AlignmentFlag.AlignCenter,self.empty_text)
            return
        if self.image is None:
            self.image=qimage(self.rgb)
        im=self.image
        scale=min(self.width()/im.width(),self.height()/im.height())
        w,h=round(im.width()*scale),round(im.height()*scale)
        self.rect=QRect((self.width()-w)//2,(self.height()-h)//2,w,h)
        p.drawImage(self.rect,im)
        if self.tint:
            p.fillRect(self.rect,self.TINT)
        p.setPen(QPen(QColor(160,180,210,35),1))
        for x in range(1,self.cols):
            px=self.rect.x()+x*w/self.cols
            p.drawLine(round(px),self.rect.y(),round(px),self.rect.bottom())
        for y in range(1,self.rows):
            py=self.rect.y()+y*h/self.rows
            p.drawLine(self.rect.x(),round(py),self.rect.right(),round(py))
        cell=min(w/self.cols,h/self.rows)
        def center(c):
            return QPoint(round(self.rect.x()+(c[0]+.5)*w/self.cols),round(self.rect.y()+(c[1]+.5)*h/self.rows))
        edible=(self.overlay or {}).get('edible') or ()
        if edible:
            # Dashed cyan rings: positively recognised blue (edible) flames.
            pen=QPen(QColor('#7fe9ff'),2,Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            r=max(5,round(cell*.48))
            for c in edible:
                p.drawEllipse(center(c),r,r)
        plan=self.shown_plan()
        if plan is not None:
            goal=plan_goal(plan) or 'dots'
            hexcolor,width,_=GOAL_STYLE[goal]
            color=QColor(hexcolor)
            p.setPen(QPen(color,width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            points=[center(c) for c in plan.path]
            for a,b in zip(points,points[1:]):
                if abs(a.x()-b.x())<w/2 and abs(a.y()-b.y())<h/2:
                    p.drawLine(a,b)
            # One-cell plans still need a visible marker. The ring marks the
            # current destination: cyan = blue-flame hunt (filled target),
            # green = power-up, orange = escape, grey-blue = dots.
            radius=max(4,round(cell*.28))
            if goal=='blue':
                p.setBrush(QColor(54,197,255,110))
                radius=max(5,round(cell*.4))
            p.drawEllipse(points[-1],radius,radius)
            p.setBrush(color)
            p.drawEllipse(points[0],3,3)
    def mousePressEvent(self,event):
        pos=event.position().toPoint()
        if self.rgb is not None and self.rect.contains(pos):
            x=min(self.rgb.shape[1]-1,int((pos.x()-self.rect.x())*self.rgb.shape[1]/self.rect.width()))
            y=min(self.rgb.shape[0]-1,int((pos.y()-self.rect.y())*self.rgb.shape[0]/self.rect.height()))
            self.sampled.emit(x,y)

class RegionPicker(QWidget):
    chosen=Signal(object)
    def __init__(self,rgb,geometry):
        super().__init__(None,Qt.WindowType.FramelessWindowHint|Qt.WindowType.WindowStaysOnTopHint)
        self.image=qimage(rgb)
        self.origin=None
        self.selection=QRect()
        self.setGeometry(geometry)
        self.setCursor(Qt.CursorShape.CrossCursor)
    def paintEvent(self,event):
        p=QPainter(self)
        p.drawImage(self.contentsRect(),self.image)
        p.fillRect(self.contentsRect(),QColor(0,0,0,60))
        p.setPen(QPen(QColor('#42d4c6'),2))
        if self.selection.isValid():
            p.drawRect(self.selection)
        p.setPen(Qt.GlobalColor.white)
        p.drawText(24,32,'Drag around the board interior. Exclude its border and scoreboard. Esc cancels.')
    def mousePressEvent(self,event):
        self.origin=event.position().toPoint()
    def mouseMoveEvent(self,event):
        if self.origin is not None:
            self.selection=QRect(self.origin,event.position().toPoint()).normalized()
            self.update()
    def mouseReleaseEvent(self,event):
        if self.origin is None:
            self.chosen.emit(None)
            self.close()
            return
        self.selection=QRect(self.origin,event.position().toPoint()).normalized()
        r=self.selection
        if r.width()>=40 and r.height()>=40:
            self.chosen.emit([self.x()+r.x(),self.y()+r.y(),r.width(),r.height()])
        else:
            self.chosen.emit(None)
        self.close()
    def keyPressEvent(self,event):
        if event.key()==Qt.Key.Key_Escape:
            self.chosen.emit(None)
            self.close()

def _capture_event(ev,**kw):
    """v18a (C4): capture_timeout / capture_restart / capture_back into the recording. Never raises."""
    try:
        from . import decision_rec
        rec=decision_rec.recorder()
        if rec is not None and rec.t0 is not None:
            rec.event(ev,**kw)
    except Exception:
        pass

def _set_capture_frozen(ctrl,stuck_s):
    """v18a (C4): tell the Snake controller(s) how long the capture has been stuck (0 = frames come)."""
    for c in (ctrl,getattr(ctrl,'active',None),getattr(ctrl,'probe',None)):
        if c is not None and getattr(c,'kind',None)=='flow':
            c.capture_frozen_s=stuck_s

class DesktopWorker(QThread):
    """Capture -> recognise -> plan -> key loop, independent of the bot's widgets.

    Capture uses only ``profile.roi`` (global screen points) at native pixels.
    GUI output is optional: with ``display`` off no frame, plan overlay or
    route bookkeeping is produced for the GUI, only the status text. In a real
    thread, published items are coalesced into a one-slot mailbox: at most one
    wake-up signal is queued and the GUI drains the newest item with
    ``take_latest()``, so a blocked GUI thread (live resize, modal loop) cannot
    build a backlog of frames. When ``run()`` is called synchronously (tests),
    every item is emitted directly, in order."""
    update_frame=Signal(object,object,str)
    update_overlay=Signal(object)     # Maze board overlay, emitted just before update_frame (display on)
    OVERLAY_HOLD_S=0.6                # keep the last route visible between decisions
    CAPTURE_DEADLINE=True             # v18a (C4): Snake capture on a worker thread, waited for at most ...
    CAPTURE_DEADLINE_S=0.25           # ... this long (live: one CGWindowListCreateImage call hung 30 s)
    CAPTURE_DEADLINE_BACKENDS=('macos',)  # only the Quartz capture is wrapped; Windows/Linux capture directly
    TRANSIENT_POLL_S=0.5              # poll interval (<= 2 Hz) while paused on a transient screen error
    # v18d perf, Snake runs only (Maze unchanged):
    FAST_OS_CHECKS_V18D=True          # DesktopIO.fast_checks: cached TCC grants, one focus check per key (native.py)
    HUD_AFTER_KEY_V18D=True           # the 1 Hz HUD strip capture runs after the key, not between frame and key
    PRECISE_POST_V18I=True            # v18.7: a timed Snake key is held to its Decision.post_at (Maze never has one)
    WORKER_PRIORITY_V18D=True         # worker thread QoS USER_INTERACTIVE + sys.setswitchinterval(below)
    WORKER_SWITCH_INTERVAL_S=0.001    # GIL hand-off interval while a Snake run is active (restored at the end)
    stopped=Signal(str)
    COUNTDOWN_S=3
    def __init__(self,profile,kind,send_keys,display=True,auto=False,countdown_s=None,source='vision',
                 transport='extension'):
        super().__init__()
        self.profile,self.kind,self.send_keys=profile,kind,send_keys
        # direct-v1: 'script' reads the game's WebSocket (arena_bot/direct) instead of the screen; Snake only
        from .appinfo import effective_source
        self.source=effective_source(source,kind)
        self.transport=transport
        # v15 Auto mode: the worker plays ``kind``; when the other game is clearly open (game_detect.AutoGame, only
        # while this game's recogniser has no board) it stops with ``switch_to`` set and the window restarts it
        # with that game's preset.
        self.auto=bool(auto)
        self.switch_to=None
        self.countdown_s=self.COUNTDOWN_S if countdown_s is None else int(countdown_s)
        self.cancel=threading.Event()
        self._display=threading.Event()
        if display:
            self._display.set()
        self._owner=threading.get_ident()
        self._mail_lock=threading.Lock()
        self._mail=None
        self._mail_pending=False
        self._excluded=()
        self.published=0              # items produced by the loop
        self.signals=0                # update_frame emissions (wake-ups when threaded)
        self.loops=0                  # captured frames processed
        self.precise_holds=0          # v18.7: timed Snake keys held to their exact instant
        self.precise_hold_s=0.0
        self.window_relocations=0     # Chrome window moves/resizes followed
        self.transient_errors=0       # transient screen errors waited out (continuous only)
        self.transient_pauses=0       # distinct transient pause episodes
    @property
    def display(self):
        return self._display.is_set()
    def set_display(self,on):
        """Thread-safe: turn GUI frame/overlay production on or off mid-run."""
        (self._display.set if on else self._display.clear)()
    def set_excluded_rects(self,rects):
        """The bot's own visible windows (x, y, w, h in global points)."""
        self._excluded=tuple(tuple(int(round(v)) for v in r) for r in rects or ())
    def publish(self,frame,plan,text,overlay=_NO_OVERLAY):
        if not self._display.is_set():
            frame,overlay=None,_NO_OVERLAY
        self.published+=1
        if threading.get_ident()==self._owner:      # synchronous run(): direct, ordered delivery
            if overlay is not _NO_OVERLAY:
                self.update_overlay.emit(overlay)
            self.signals+=1
            self.update_frame.emit(frame,plan,text)
            return
        with self._mail_lock:
            self._mail=(frame,plan,text,overlay)
            if self._mail_pending:
                return                               # GUI has not drained yet: newest replaces
            self._mail_pending=True
        self.signals+=1
        self.update_frame.emit(frame,plan,text)
    def take_latest(self):
        """Newest published (frame, plan, text, overlay) or None; re-arms the wake-up."""
        with self._mail_lock:
            item,self._mail=self._mail,None
            self._mail_pending=False
        return item
    def locate_board(self,io,window=None):
        """Find the board with the production locator and set ``profile.roi``.

        ``window``: the verified frontmost target-window rect. It is searched
        first (its whole area is visible because the target is frontmost, so
        own windows are masked only outside it), then every display."""
        regions=[]
        displays=list(getattr(io,'displays',lambda:[])())
        if window is not None:
            for d in displays:
                x0,y0=max(window[0],round(d.x)),max(window[1],round(d.y))
                x1=min(window[0]+window[2],round(d.x+d.width));y1=min(window[1]+window[3],round(d.y+d.height))
                if x1-x0>=40 and y1-y0>=40:
                    regions.append(((x0,y0,x1-x0,y1-y0),tuple(window),(round(d.x),round(d.y),round(d.width),round(d.height))))
        for d in displays:
            bounds=tuple(round(v) for v in (d.x,d.y,d.width,d.height))
            regions.append((bounds,self.profile.roi,bounds))
        for bounds,keep,clip in regions:
            try:
                image=mask_rects(io.capture(bounds),bounds,self._excluded,keep=keep)
            except ValueError:          # InvalidROIError: display changed meanwhile
                continue
            try:
                if self.kind=='maze':
                    from .adapters import locate_iqos_maze
                    roi=locate_iqos_maze(image)
                else:
                    from .geometry import detect_flow_board
                    roi=detect_flow_board(image)
            except ValueError:
                continue
            if roi:
                found=[roi[0]+bounds[0],roi[1]+bounds[1],roi[2],roi[3]]
                if self.kind=='maze':
                    found=maze_roi(found,clip)
                changed=found!=self.profile.roi
                self.profile.roi=found
                return True,changed
        return False,False
    def run(self):
        if self.source=='script':
            return self._run_script()
        self._run_vision()
        self.stopped.emit(self._vision_reason)
    def _run_vision(self,resume=None,countdown=True):
        """The vision loop. Sets ``_vision_reason`` (and returns it). maze-script: ``resume`` (Maze script mode's
        fallback): a callable polled every loop; when it returns True the loop ends with
        direct.maze_bot.RESUME_REASON so script play takes over again. ``countdown`` False: no 'Focus ... 3 2 1'."""
        io=None
        reason='Stopped'
        activity=None
        prev_switch=None
        capture=None
        self._vision_reason=reason
        try:
            if resume is None and self.kind=='maze':
                # maze-script: an ordinary vision game also records the game socket (extension + bridge, read-only)
                try:
                    from .appinfo import maze_capture_enabled
                    if maze_capture_enabled():
                        from .direct.maze_bot import PassiveCapture
                        capture=PassiveCapture.start()
                except Exception:
                    capture=None
            if self.kind=='flow' and self.WORKER_PRIORITY_V18D:
                # v18d (B3): this thread at QoS USER_INTERACTIVE (no-op off macOS / on failure) and 1 ms GIL
                # hand-offs between the worker, capture, recorder and HUD threads
                from .native import set_thread_qos_interactive
                set_thread_qos_interactive()
                try:
                    prev_switch=sys.getswitchinterval()
                    sys.setswitchinterval(self.WORKER_SWITCH_INTERVAL_S)
                except Exception:
                    prev_switch=None
            io=DesktopIO()
            if self.kind=='flow' and self.FAST_OS_CHECKS_V18D:
                try:
                    io.fast_checks=True       # v18d (B1/B2)
                except Exception:
                    pass
            restart=None
            if self.profile.engine in ('iqos-flow','iqos-maze'):
                from .restart import RestartAutomation
                restart=RestartAutomation(enabled=self.send_keys,game=self.kind)
            for n in range(self.countdown_s if countdown else 0,0,-1):
                self.publish(None,None,f'Focus {TARGET_NAME} and the game canvas · {n}')
                if self.cancel.wait(1):
                    return reason
            focus=getattr(io,'focus_target',None)
            if focus is not None:
                focus()
                for _ in range(20):
                    if io.frontmost():
                        break
                    if self.cancel.wait(.025):
                        return reason
            continuous=self.profile.engine in ('iqos-flow','iqos-maze')
            def controller_factory():
                cfg=vision_config(self.profile)
                if self.kind=='maze':
                    cfg.palette['enemy']=self.profile.palette['enemy']
                tracker=None
                if self.profile.engine=='iqos-flow' and self.kind=='flow':
                    from .iqos_flow import AdaptiveFlowTracker
                    tracker=AdaptiveFlowTracker()
                elif self.profile.engine=='iqos-maze' and self.kind=='maze':
                    from .adapters import AdaptiveMazeTracker
                    tracker=AdaptiveMazeTracker(wrap=self.profile.wrap)
                ctrl_=Controller(cfg,kind=self.kind,tracker=tracker,
                                 input_delay_ms=self.profile.input_delay_ms if continuous else None,
                                 transient_grace_ms=90 if self.profile.engine=='iqos-flow' else 200 if self.profile.engine=='iqos-maze' else 0,
                                 max_missed_steps=2 if continuous else 1,
                                 motion_tracking=self.kind=='maze' and continuous)
                if self.kind=='maze':
                    apply_maze_platform_flags(ctrl_,tracker,maze_platform_flags(self.profile,io))
                return ctrl_
            if continuous:
                from .runtime import ContinuousController
                ctrl=ContinuousController(controller_factory)
                ctrl.suspend('Finding a clear board')
            else:
                ctrl=controller_factory()
            last_location=-1e9
            capturer=None               # v18a (C4): DeadlineCapture (Snake only)
            last_frame=None
            last_plan,last_plan_at=None,0.0
            focus_paused=False
            window_moving=False
            transient_paused=None       # cause text while paused on a transient screen error
            windows=(WindowTracker(lambda:front_target_window(io),locate=lambda wid:target_window(io,wid))
                     if continuous else None)
            restart_io=_WindowGuardIO(io,lambda:windows.unchanged(strict=True)) if windows is not None else io
            hud=None
            if continuous and self.kind=='maze':
                # runtime: HUD lives/timer at <= 1 Hz, OCR on its own thread (never blocks this loop);
                # hints go to planners that declare lives_hint / time_left_hint (v16), others are untouched.
                from .hud import HudReader
                hud=HudReader()
            flow_hud=None
            if continuous and self.kind=='flow':
                # Flow HUD (time left / score / level) at <= 1 Hz from a small strip above the board,
                # OCR on its own thread; logged by the recorder, offered to the snake planner as hints.
                from .flow_hud import FlowHudReader
                flow_hud=FlowHudReader()
            round_message=''
            auto_game=None
            if continuous and self.auto and self.kind in ('maze','flow'):
                from .game_detect import AutoGame,look_window
                auto_game=AutoGame(self.kind)
                def look_game():
                    reader=restart.reader
                    if reader is None:
                        from .platform.ocr import default_text_reader
                        reader=restart.reader=default_text_reader()
                    return look_window(io,front_target_window(io),reader)
            # v18c: the site's error page ("Oops · Reîncarcă pagina") replaced the game (live 20261210T231854180Z:
            # the bot waited on it 8.4 h). site_error.SiteErrorMonitor confirms it over ~2 s without a board.
            from . import site_error
            site_watch=(site_error.SiteErrorMonitor() if continuous and site_error.SITE_ERROR_PAGE_V18C
                        and self.kind in site_error.SITE_ERROR_GAMES else None)
            def site_window():
                rect=windows.anchor if windows is not None else None
                return site_error.window_frame(io,rect if rect is not None else front_target_window(io))
            # (monotonic time, direction) of the last SUCCESSFUL tap, for the Maze client
            # throttle. Kept across pauses/recovery: the client's own clock does not reset.
            last_tap=None
            # The focus check above loaded AppKit/Foundation for real DesktopIO.
            activity=begin_activity()
            pacer=LoopPacer(kind=self.kind)
            while not self.cancel.is_set():
                try:
                    if io.emergency_pressed():
                        reason='Escape pressed'
                        break
                    if resume is not None and resume():
                        from .direct.maze_bot import RESUME_REASON
                        reason=RESUME_REASON
                        break
                    if not io.frontmost():
                        if not continuous:
                            reason=f'{TARGET_NAME} lost focus'
                            break
                        pacer.reset_recovery()
                        if not focus_paused:
                            ctrl.invalidate_view(f'{TARGET_NAME} is not in front')
                            restart.gate.interrupt()
                            self.publish(None,None,f'Paused · return to {TARGET_NAME} to resume')
                            focus_paused=True
                        self.cancel.wait(.15)
                        continue
                    if focus_paused and windows is not None:
                        windows.hold()            # back in front: let restore/Space animations settle
                    focus_paused=False
                    if windows is not None:
                        # Chrome dragged/resized/restored: its board pixels are no
                        # longer at profile.roi. Pause (no capture-driven decision,
                        # no key, pending turns discarded by the fresh probe), and
                        # once the window is still, relocate inside it and resume
                        # through the normal confirmed-board recovery.
                        win=windows.poll()
                        if win=='moving':
                            # hold() after a focus return parks pending == anchor: still wait for the settle
                            # time, but that is not a window move (no "Chrome window moved" pause/message)
                            if not window_moving and windows.pending!=windows.anchor:
                                ctrl.invalidate_view('Game window moved')
                                restart.gate.interrupt()
                                self.publish(None,None,'Paused · game window moved')
                                window_moving=True
                            self.cancel.wait(.03)
                            continue
                        if win=='settled':
                            old,new=windows.anchor,windows.pending
                            moved=shifted_roi(self.profile.roi,old,new,getattr(io,'displays',lambda:[])())
                            if moved is not None:
                                self.profile.roi=moved
                            self.locate_board(io,window=new)
                            windows.commit(new)
                            last_location=time.monotonic()
                            window_moving=False
                            self.window_relocations+=1
                            ctrl.invalidate_view('Board relocated with the game window')
                    # no full-display board search while the probe recognises the board at this ROI
                    # (level start / respawn: it stalled the loop between the first frames of a new board)
                    if (continuous and ctrl.recovering and ctrl.state is None
                            and time.monotonic()-last_location>pacer.locate_interval()):
                        last_location=time.monotonic()
                        anchor=windows.anchor if windows is not None else None
                        found,changed=(self.locate_board(io) if anchor is None else
                                       self.locate_board(io,window=anchor))
                        if changed:
                            ctrl.invalidate_view('Board relocated')
                    # v18 (D1): the board is recognised but a side was inferred / the grid check failed for
                    # iqos_flow.CUT_RELOCATE_FRAMES frames in a row (a cut ROI): re-locate (with back-off)
                    cut_trk=getattr(getattr(ctrl,'current',None),'tracker',None)
                    if continuous and self.kind=='flow' and getattr(cut_trk,'cut_relocate_due',lambda now:False)(time.monotonic()):
                        last_location=time.monotonic()
                        anchor=windows.anchor if windows is not None else None
                        found,changed=(self.locate_board(io) if anchor is None else
                                       self.locate_board(io,window=anchor))
                        if changed:
                            ctrl.invalidate_view('Board relocated (cut board)')
                    # A stale region (display layout changed) raises InvalidROIError:
                    # the transient handler below pauses and relocates the board.
                    pacer.frame_start(time.monotonic())
                    if (self.CAPTURE_DEADLINE and continuous and self.kind=='flow'
                            and getattr(io,'platform_name',None) in self.CAPTURE_DEADLINE_BACKENDS):
                        # v18a (C4): the capture runs on its own thread with a deadline; a missed frame is the last
                        # frame again (a frozen frame: the controller dead-reckons and keeps steering)
                        if capturer is None or capturer.io is not io:
                            from .native import DeadlineCapture
                            capturer=DeadlineCapture(io,deadline_s=self.CAPTURE_DEADLINE_S,on_event=_capture_event)
                        frame=capturer.capture(tuple(self.profile.roi),native=True)
                        _set_capture_frozen(ctrl,capturer.stuck_s if frame is None else 0.0)
                        if frame is None:
                            frame=last_frame
                            if frame is None:
                                self.cancel.wait(.02)
                                continue
                        else:
                            last_frame=frame
                    else:
                        frame=(io.capture(tuple(self.profile.roi),native=True)
                               if self.profile.engine.startswith('iqos-') else io.capture(tuple(self.profile.roi)))
                    transient_paused=None       # the screen is capturable again
                    result=ctrl.process(frame)
                    self.loops+=1
                    if hud is not None:
                        feed_hud(hud,ctrl,frame)
                    # v18d (B4): the Flow HUD strip capture (a second synchronous capture, ~11 ms once per second)
                    # never gates an input, so with HUD_AFTER_KEY_V18D it runs after the key block (late_hud below)
                    hud_due=flow_hud is not None and ctrl.state is not None
                    def late_hud(due=hud_due):
                        if due:
                            from .flow_hud import feed_flow_hud
                            feed_flow_hud(flow_hud,io,self.profile.roi,ctrl)
                    if hud_due and not self.HUD_AFTER_KEY_V18D:
                        late_hud()
                        hud_due=False
                        late_hud=lambda:None
                    round_update=None
                    if continuous:
                        round_update=restart.tick(restart_io,ctrl,tuple(self.profile.roi),cancelled=self.cancel.is_set)
                        # Keep recognition visible between OCR polls instead of
                        # flashing it for one frame among board-recovery messages.
                        if round_update.message:
                            round_message=round_update.message
                        elif not round_update.block_inputs:
                            round_message=''
                        if round_update.clicked:
                            last_location=-1e9
                    if site_watch is not None and site_watch.tick(
                            frame,time.monotonic(),board=ctrl.state is not None or restart.gate.visible,
                            window=site_window):
                        # v18c: clean stop (no click, reload or key; keys are released below), like an end state
                        _capture_event('site_error_page',**site_watch.event_fields())
                        reason=site_error.SITE_ERROR_STATUS
                        break
                    if (auto_game is not None and not restart.gate.visible
                            and not (restart.gate.awaiting and time.monotonic()-restart.gate.last_click<10.)):
                        other=auto_game.tick(time.monotonic(),ctrl.state is not None and not ctrl.recovering,look_game)
                        if other is not None and other!=self.kind:
                            self.switch_to=other
                            reason=f"Detected {'Maze' if other=='maze' else 'Snake'} · switching"
                            break
                    if continuous:
                        pacer.note(ctrl,result,round_update)
                    if continuous:
                        self.profile.calibrated=ctrl.state is not None
                    if ctrl.state is not None and self.profile.engine=='iqos-maze':
                        self.profile.cols,self.profile.rows=ctrl.state.width,ctrl.state.height
                    period=f' · {ctrl.period*1000:.0f} ms/tick' if ctrl.period else ''
                    if ctrl.timing:
                        period+=f' · input delay estimate {ctrl.timing.delay_ms:.0f} ms'
                    overlay=_NO_OVERLAY
                    if self.kind=='maze':
                        # last_plan is a reference kept for the status line's goal;
                        # the board overlay itself is built only with display on.
                        now=time.monotonic()
                        if result.plan is not None and result.plan.path:
                            last_plan,last_plan_at=result.plan,now
                        elif result.stop or ctrl.state is None or now-last_plan_at>self.OVERLAY_HOLD_S:
                            last_plan=None
                        display=self._display.is_set()
                        if ctrl.state is not None:
                            s=ctrl.state
                            period+=maze_summary(s,last_plan)
                            if display:
                                overlay={'edible':frozenset(getattr(s,'edible_enemies',None) or ()),
                                         'plan':last_plan}
                        elif display:
                            overlay=None
                    message=round_message or result.reason
                    self.publish(frame,result.plan,message+period,overlay)
                    if result.stop:
                        reason=result.reason
                        break
                    if self.cancel.is_set() or io.emergency_pressed():
                        reason='Stopped'
                        break
                    if round_update and round_update.block_inputs:
                        late_hud()
                        self.cancel.wait(.03)
                        continue
                    if self.send_keys and should_send(ctrl,result):
                        if windows is not None and not windows.unchanged():
                            # Chrome moved after this frame's pre-capture check: the
                            # frame may hold shifted pixels. Send nothing; the next
                            # poll pauses, relocates and replans.
                            ctrl.invalidate_view('Game window moved')
                            self.cancel.wait(.01)
                            continue
                        if self.kind=='maze' and not cadence_ok(last_tap,result.plan.direction,time.monotonic()):
                            # The client would drop this key. Do not send it and do not record it:
                            # the controller rolls back and re-decides from the next frame.
                            defer_command(ctrl,result.plan.direction,time.monotonic())
                            self.cancel.wait(.015)
                            continue
                        if self.kind=='flow' and self.PRECISE_POST_V18I and getattr(result,'post_at',None) is not None:
                            # v18.7: a timed Snake key goes out at its exact lead target (dispatch.hold_until)
                            self.precise_hold_s+=hold_until(result.post_at,self.cancel)
                            self.precise_holds+=1
                            if self.cancel.is_set():
                                reason='Stopped'
                                break
                        if not flow_tap(io,result.plan.direction,self.kind):
                            if continuous:
                                ctrl.suspend('Input target changed')
                                self.cancel.wait(.1)
                                continue
                            reason=f'{TARGET_NAME} lost focus; input stopped'
                            break
                        last_tap=(time.monotonic(),result.plan.direction)
                        ctrl.command_sent(result.plan.direction)
                    late_hud()
                    self.cancel.wait(pacer.idle_s(ctrl))
                except Exception as exc:
                    # Display asleep/locked/reconfigured, a capture region or click
                    # point no longer on a display, a failed capture: pause (no key,
                    # held keys released, restart interrupted) and poll cheaply until
                    # the screen is back, then relocate the board and resume through
                    # the normal confirmed-board recovery. Fatal errors still stop.
                    cause=transient_cause(exc) if continuous else None
                    if cause is None:
                        raise
                    self.transient_errors+=1
                    if transient_paused!=cause:
                        if not transient_paused:
                            self.transient_pauses+=1
                            last_location=-1e9      # relocate as soon as a display is back
                        ctrl.invalidate_view('Screen unavailable: '+cause)
                        restart.gate.interrupt()
                        try:
                            io.release_all()
                        except Exception:
                            pass
                        self.publish(None,None,'Paused · '+cause)
                        transient_paused=cause
                    self.cancel.wait(self.TRANSIENT_POLL_S)
        except Exception as exc:
            reason=f'{type(exc).__name__}: {exc}'
        finally:
            if io:
                try:
                    io.release_all()
                except Exception as exc:
                    reason += f' · release failed: {exc}'
            if prev_switch is not None:
                try:
                    sys.setswitchinterval(prev_switch)
                except Exception:
                    pass
            if capture is not None:
                try:
                    capture.stop()
                except Exception:
                    pass
            end_activity(activity)
            self._vision_reason=reason
        return reason
    def _run_maze_script(self):
        """maze-script: Maze from the game socket (arena_bot/direct/maze_bot.py), the vision loop while the feed is
        down (no countdown; it hands back as soon as a level is in sync again)."""
        from .direct.maze_bot import run_maze_script
        reason='Stopped'
        activity=None
        try:
            activity=begin_activity()
            def vision(resume):
                self.source='vision'
                try:
                    return self._run_vision(resume=resume,countdown=resume is None)
                finally:
                    self.source='script'
            out=run_maze_script(self.send_keys,self.transport,self.cancel,
                                lambda text:self.publish(None,None,text),roi=getattr(self.profile,'roi',None),
                                vision=vision,auto=self.auto,wrap=bool(getattr(self.profile,'wrap',True)))
            reason=out.why or reason
            if out.kind=='switch' and out.game:
                self.switch_to=out.game
        except Exception as exc:
            reason=f'{type(exc).__name__}: {exc}'
        finally:
            end_activity(activity)
            self.stopped.emit(reason)
    def _run_script(self):
        """direct-v1 script mode: no capture, no OCR; see arena_bot/direct/app_glue.py."""
        if self.kind=='maze':
            return self._run_maze_script()
        from .direct.app_glue import run_script
        reason='Stopped'
        activity=None
        try:
            activity=begin_activity()
            # v19.11: the calibrated board region seeds the auto restart's quick button scan (None: whole window)
            reason=run_script(self.kind,self.send_keys,self.transport,self.cancel,
                              lambda text:self.publish(None,None,text),roi=getattr(self.profile,'roi',None))
        except Exception as exc:
            reason=f'{type(exc).__name__}: {exc}'
        finally:
            end_activity(activity)
            self.stopped.emit(reason)

class MainWindow(QMainWindow):
    # Live board rendering of Chrome frames. The lab window shows it; the simple
    # UI turns it off (no frame/overlay production at the worker) by default.
    DISPLAY_DEFAULT=True
    # Minimum GUI drain interval of the worker mailbox (status text / frames).
    STATUS_INTERVAL_S=.1
    FRAME_INTERVAL_S=1/30
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Arena Vision Bot · Snake & Pac-Man Lab')
        self.resize(1060,760)
        self.profile=Profile()
        self.worker=None
        self.running=False
        self.last_frame=None
        self.game=None
        self.ctrl=None
        self.picker=None
        self.display_enabled=self.DISPLAY_DEFAULT
        self._last_drain=0.0
        self._drain_timer=QTimer(self)
        self._drain_timer.setSingleShot(True)
        self._drain_timer.timeout.connect(self.drain_worker)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.tick_local)
        root=QWidget()
        self.setCentralWidget(root)
        layout=QVBoxLayout(root)
        title=QLabel('ARENA VISION BOT')
        title.setStyleSheet('font-size:23px;font-weight:700;color:#e5f1ff;')
        layout.addWidget(title)
        layout.addWidget(QLabel('Pixels → recognition → pathfinding → directional input'))
        split=QSplitter()
        self.split=split
        layout.addWidget(split,1)
        sidebar=QWidget()
        form=QVBoxLayout(sidebar)
        self.variant=QComboBox()
        self.variant.addItems(['Flow · Snake','Maze · Pac-Man'])
        self.mode=QComboBox()
        self.mode.addItems(['Local validation lab','Chrome · observe only','Chrome · keyboard bot'])
        self.renderer=QComboBox()
        self.renderer.addItems(['Calibrated colors','IQOS Flow icons','IQOS Maze icons'])
        form.addWidget(QLabel('Game'))
        form.addWidget(self.variant)
        form.addWidget(QLabel('Source'))
        form.addWidget(self.mode)
        form.addWidget(QLabel('Recognition'))
        form.addWidget(self.renderer)
        dims=QFormLayout()
        self.cols=QSpinBox();self.cols.setRange(4,80);self.cols.setValue(20)
        self.rows=QSpinBox();self.rows.setRange(4,80);self.rows.setValue(20)
        self.wrap=QCheckBox('Wrap through board edges')
        self.speed=QSpinBox();self.speed.setRange(30,1000);self.speed.setValue(140);self.speed.setSuffix(' ms')
        self.tolerance=QDoubleSpinBox();self.tolerance.setRange(1,150);self.tolerance.setValue(65)
        self.delay=QSpinBox();self.delay.setRange(0,2000);self.delay.setValue(0);self.delay.setSuffix(' ms')
        dims.addRow('Columns',self.cols);dims.addRow('Rows',self.rows)
        dims.addRow('Local tick',self.speed);dims.addRow('Color tolerance',self.tolerance)
        dims.addRow('Initial input delay',self.delay)
        form.addLayout(dims)
        form.addWidget(self.wrap)
        self.roi_label=QLabel('No screen region selected')
        self.roi_label.setWordWrap(True)
        form.addWidget(self.roi_label)
        self.pick=QPushButton('Select screen region');self.pick.clicked.connect(self.pick_region)
        self.auto=QPushButton('Auto locate IQOS board');self.auto.clicked.connect(self.auto_flow)
        self.capture=QPushButton('Capture & inspect');self.capture.clicked.connect(self.capture_once)
        form.addWidget(self.auto);form.addWidget(self.pick);form.addWidget(self.capture)
        self.sample=QComboBox();self.sample.addItems(['No color sampling','head','body','food','wall','background','enemy'])
        form.addWidget(QLabel('Choose a class, then click its color in the preview'))
        form.addWidget(self.sample)
        self.color_label=QLabel('')
        form.addWidget(self.color_label)
        self.save=QPushButton('Save profile');self.save.clicked.connect(self.save_profile)
        self.load=QPushButton('Load profile');self.load.clicked.connect(self.load_profile)
        row=QHBoxLayout();row.addWidget(self.save);row.addWidget(self.load);form.addLayout(row)
        self.start=QPushButton('Start bot');self.start.clicked.connect(self.start_bot)
        self.start.setStyleSheet('background:#287b72;font-weight:bold;padding:11px;')
        self.stop=QPushButton('Stop · Esc');self.stop.clicked.connect(self.stop_bot)
        self.stop.setEnabled(False)
        self.reset=QPushButton('Reset local game');self.reset.clicked.connect(self.reset_local)
        controls=QHBoxLayout()
        controls.addWidget(self.start);controls.addWidget(self.stop);controls.addWidget(self.reset)
        layout.insertLayout(2,controls)
        form.addStretch()
        self.notice=QLabel('Local fixtures validate both engines. IQOS grid geometry, colors, bonuses and timing require calibration from an authorized board.')
        self.notice.setWordWrap(True)
        form.addWidget(self.notice)
        self.view=BoardView();self.view.sampled.connect(self.sample_color)
        scroll=QScrollArea();scroll.setWidget(sidebar);scroll.setWidgetResizable(True);scroll.setMinimumWidth(330)
        split.addWidget(scroll);split.addWidget(self.view);split.setSizes([350,700])
        self.status=QLabel('Ready')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(100);self.log.setMaximumBlockCount(100)
        layout.addWidget(self.log)
        self.variant.currentIndexChanged.connect(self.reset_local)
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.renderer.currentIndexChanged.connect(self.engine_changed)
        for w in (self.cols,self.rows,self.tolerance,self.delay):
            w.valueChanged.connect(self.invalidate)
        self.wrap.toggled.connect(self.invalidate)
        QShortcut(QKeySequence('Esc'),self,activated=self.stop_bot)
        self.reset_local()
        self.mode_changed()
        self.setStyleSheet(self.styleSheet()+'QMainWindow,QWidget{background:#17212f;color:#dce7f3;font-family:Helvetica;} QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{min-height:22px;padding:3px;border:1px solid #43536b;border-radius:4px;} QPushButton:disabled{color:#65758a;} QPlainTextEdit{background:#101820;}')
    def invalidate(self,*args):
        self.profile.calibrated=False
    def engine_changed(self):
        index=self.renderer.currentIndex()
        if (index==1 and self.kind()!='flow') or (index==2 and self.kind()!='maze'):
            self.renderer.setCurrentIndex(0)
            return
        self.profile.engine=('colors','iqos-flow','iqos-maze')[index]
        self.invalidate()
        if self.renderer.currentIndex():
            self.wrap.setChecked(index==2)
            if index==2 and self.delay.value()==0:
                self.delay.setValue(230)
    def kind(self):
        return 'flow' if self.variant.currentIndex()==0 else 'maze'
    def config(self):
        self.profile.cols,self.profile.rows=self.cols.value(),self.rows.value()
        self.profile.wrap,self.profile.tolerance=self.wrap.isChecked(),self.tolerance.value()
        self.profile.engine=('colors','iqos-flow','iqos-maze')[self.renderer.currentIndex()]
        self.profile.game=self.kind()
        self.profile.input_delay_ms=self.delay.value()
        self.profile.validate()
        cfg=vision_config(self.profile)
        if self.kind()=='maze':
            cfg.palette['enemy']=self.profile.palette['enemy']
        return cfg
    def say(self,text):
        self.status.setText(text)
        self.log.appendPlainText(time.strftime('%H:%M:%S ')+text)
    def lock(self,running):
        self.running=running
        self.start.setEnabled(not running);self.stop.setEnabled(running)
        for w in (self.variant,self.mode,self.cols,self.rows,self.wrap,self.tolerance,self.pick,self.capture,self.sample,self.reset,self.save,self.load,self.renderer,self.delay,self.auto):
            w.setEnabled(not running)
        if not running and self.mode.currentIndex()==0:
            self.pick.setEnabled(False);self.capture.setEnabled(False)
            self.auto.setEnabled(False);self.renderer.setEnabled(False)
    def mode_changed(self):
        self.stop_bot()
        self.profile.calibrated=False
        if self.mode.currentIndex()!=0:
            self.last_frame=None
            self.view.set_frame(None)
        else:
            self.renderer.setCurrentIndex(0)
            self.reset_local()
        self.sync_view()
        self.notice.setText('Start runs the selected local game through computer vision.' if self.mode.currentIndex()==0 else 'Start automatically finds IQOS boards and brings Chrome or the IQOS CLUB app forward. Use manual calibration here for custom boards. Esc stops globally.')
    def reset_local(self):
        self.stop_bot()
        if self.kind()=='maze':
            from .maze import MazeGame
            self.game=MazeGame()
        else:
            self.game=LocalGame('flow')
        self.cols.setValue(self.game.cols);self.rows.setValue(self.game.rows)
        self.wrap.setChecked(self.kind()=='flow')
        self.profile=Profile(wrap=self.kind()=='flow',game=self.kind())
        self.delay.setValue(0)
        self.renderer.setCurrentIndex(0)
        self.roi_label.setText('No screen region selected')
        if self.mode.currentIndex()==0:
            self.show_frame(self.game.frame(),None,'Local fixture ready')
        else:
            self.last_frame=None
            self.view.set_frame(None)
    def show_frame(self,rgb,plan,info):
        if rgb is not None:
            self.last_frame=rgb
            if self.mode.currentIndex()!=0 and self.profile.engine=='iqos-maze':
                for widget,value in ((self.cols,self.profile.cols),(self.rows,self.profile.rows)):
                    widget.blockSignals(True);widget.setValue(value);widget.blockSignals(False)
            self.view.tint=self.mode.currentIndex()!=0
            self.view.set_frame(rgb,plan,self.cols.value(),self.rows.value())
        elif self.last_frame is not None or self.view.rgb is not None:
            self.last_frame=None
            self.view.set_frame(None)
        if self.status.text()!=info:
            self.status.setText(info)
    # ------------------------------------------------------------ live display
    def set_display(self,on):
        """Live board rendering on/off. Off = the worker produces no frames,
        overlays or route bookkeeping for the GUI and the board view is hidden."""
        self.display_enabled=bool(on)
        if self.worker is not None:
            self.worker.set_display(self.display_enabled)
        if not self.display_enabled and self.mode.currentIndex()!=0:
            self.last_frame=None
            self.view.set_frame(None)
        self.sync_view()
    def sync_view(self):
        """Board view visible for the local lab or when the live display is on."""
        self.view.setVisible(self.display_enabled or self.mode.currentIndex()==0)
    def ensure_display(self):
        """An explicit inspection (Capture & inspect / Auto locate) shows its frame."""
        if not self.display_enabled:
            self.set_display(True)
    def own_window_rects(self):
        """Visible top-level bot windows in global logical points."""
        rects=[]
        for widget in QApplication.topLevelWidgets():
            if widget.isVisible() and not widget.isMinimized():
                g=widget.frameGeometry()
                rects.append(native_rect((g.x(),g.y(),g.width(),g.height())))
        return rects
    def publish_own_windows(self):
        if getattr(self,'worker',None) is not None:
            self.worker.set_excluded_rects(self.own_window_rects())
    def event(self,e):
        if e.type() in (QEvent.Type.Move,QEvent.Type.Resize,QEvent.Type.Show,QEvent.Type.Hide,
                        QEvent.Type.WindowStateChange):
            self.publish_own_windows()
        return super().event(e)
    def worker_ping(self,*_):
        """A wake-up from the worker: drain now, or once the interval elapses."""
        if self._drain_timer.isActive():
            return
        interval=self.FRAME_INTERVAL_S if self.display_enabled else self.STATUS_INTERVAL_S
        wait=interval-(time.monotonic()-self._last_drain)
        if wait<=0:
            self.drain_worker()
        else:
            self._drain_timer.start(max(1,round(wait*1000)))
    def drain_worker(self):
        worker=self.worker
        if worker is None:
            return
        self._last_drain=time.monotonic()
        item=worker.take_latest()
        if item is None:
            return
        frame,plan,text,overlay=item
        if overlay is not _NO_OVERLAY:
            self.view.set_overlay(overlay)
        self.show_frame(frame,plan,text)
    def start_bot(self):
        try:
            cfg=self.config()
            if self.mode.currentIndex()==0:
                if not self.game.alive or getattr(self.game,'won',False):
                    self.reset_local()
                self.ctrl=Controller(cfg,kind=self.kind())
                self.lock(True)
                self.timer.start(self.speed.value())
                self.say('Local vision loop started')
            else:
                if not self.profile.calibrated and not self.profile.engine.startswith('iqos-'):
                    raise ValueError('Select a screen region and use Capture & inspect before starting')
                self.worker=DesktopWorker(self.profile,self.kind(),self.mode.currentIndex()==2,
                                          display=self.display_enabled,**self.worker_options())
                # Threaded: update_frame is only a wake-up; the newest item is
                # drained from the worker's mailbox (overlay included).
                self.worker.update_frame.connect(self.worker_ping)
                self.worker.stopped.connect(self.desktop_stopped)
                self.worker.finished.connect(self.worker_finished)
                self.publish_own_windows()
                self._last_drain=0.0
                self.lock(True)
                self.worker.start()
        except Exception as exc:
            self.say(str(exc))
    def worker_options(self):
        """Extra DesktopWorker arguments (the simple window's Auto mode)."""
        return {}
    def tick_local(self):
        try:
            frame=self.game.frame()
            result=self.ctrl.process(frame)
            self.show_frame(frame,result.plan,f'{result.reason} · collected {self.game.score} · moves {self.game.steps}')
            if result.stop:
                self.stop_bot();self.say(result.reason);return
            if result.plan:
                if not self.game.step(result.plan.direction):
                    self.stop_bot();self.say('Local round ended')
        except Exception as exc:
            self.stop_bot();self.say(f'{type(exc).__name__}: {exc}')
    def stop_bot(self):
        self.timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.cancel.set()
            self.stop.setEnabled(False)
            return
        self.lock(False)
    def desktop_stopped(self,reason):
        # The final status is the stop reason, never a stale mailbox item.
        self._drain_timer.stop()
        if self.worker is not None:
            self.worker.take_latest()
        self.say(reason)
    def worker_finished(self):
        self.lock(False)
        if self.worker:
            self.worker.deleteLater()
            self.worker=None
    def pick_region(self):
        self.hide()
        QTimer.singleShot(250,self.open_picker)
    def auto_flow(self):
        if self.mode.currentIndex()==0:
            return
        self.hide()
        QTimer.singleShot(250,self.find_flow)
    def find_flow(self):
        try:
            g=QApplication.primaryScreen().geometry()
            sx,sy,sw,sh=native_rect((g.x(),g.y(),g.width(),g.height()))
            frame=DesktopIO().capture((sx,sy,sw,sh))
            if self.kind()=='maze':
                from .adapters import locate_iqos_maze
                roi=locate_iqos_maze(frame)
            else:
                from .geometry import detect_flow_board
                roi=detect_flow_board(frame)
            if roi is None:
                raise ValueError('No unobstructed board found. Open its board and keep it visible.')
            self.renderer.setCurrentIndex(2 if self.kind()=='maze' else 1)
            self.profile.roi=[roi[0]+sx,roi[1]+sy,roi[2],roi[3]]
            if self.kind()=='maze':
                self.profile.roi=maze_roi(self.profile.roi,(sx,sy,sw,sh))
            self.roi_label.setText(f'Region: {self.profile.roi}')
            self.inspect_frame(DesktopIO().capture(tuple(self.profile.roi),native=True))
        except Exception as exc:
            self.say(str(exc))
        finally:
            self.show()
    def open_picker(self):
        try:
            screen=QApplication.primaryScreen()
            geom=screen.geometry()
            frame=DesktopIO().capture(native_rect((geom.x(),geom.y(),geom.width(),geom.height())))
            self.picker=RegionPicker(frame,geom)
            self.picker.chosen.connect(self.region_chosen)
            self.picker.show()
        except Exception as exc:
            self.show();self.say(str(exc))
    def region_chosen(self,roi):
        self.show()
        if roi:
            roi=list(native_rect(roi))      # picker selection: Qt logical -> desktop units
            self.profile.roi=roi
            self.profile.calibrated=False
            self.roi_label.setText(f'Region: {roi[0]}, {roi[1]} · {roi[2]} × {roi[3]}')
            self.say('Region selected. Capture & inspect, then sample colors as needed.')
    def capture_once(self):
        if self.mode.currentIndex()==0:
            return
        visible=self.isVisible()
        try:
            if visible:
                self.hide()
                QApplication.processEvents()
                time.sleep(.08)
            io=DesktopIO()
            frame=(io.capture(tuple(self.profile.roi),native=True)
                   if self.profile.engine.startswith('iqos-') else io.capture(tuple(self.profile.roi)))
            self.inspect_frame(frame)
        except Exception as exc:
            self.say(str(exc))
        finally:
            if visible:
                self.show()
    def inspect_frame(self,frame):
        try:
            self.ensure_display()
            cfg=self.config()
            if self.profile.engine in ('iqos-flow','iqos-maze'):
                if self.profile.engine=='iqos-flow':
                    from .iqos_flow import AdaptiveFlowTracker
                    observation=AdaptiveFlowTracker().observe(frame)
                else:
                    from .adapters import AdaptiveMazeTracker
                    observation=AdaptiveMazeTracker(wrap=self.wrap.isChecked()).observe(frame)
                if observation.state is not None:
                    self.cols.setValue(observation.state.width);self.rows.setValue(observation.state.height)
                    self.profile.cols,self.profile.rows=observation.state.width,observation.state.height
            elif self.kind()=='maze':
                from .maze import MazeVision
                observation=MazeVision(cfg).observe(frame)
            else:
                observation=VisionTracker(cfg).observe(frame)
            self.profile.calibrated=observation.state is not None
            self.show_frame(frame,None,observation.reason)
            self.say(('Board recognized. ' if self.profile.calibrated else 'Calibration needed. ')+observation.reason)
        except Exception as exc:
            self.say(str(exc))
    def sample_color(self,x,y):
        key=self.sample.currentText()
        if key=='No color sampling' or self.last_frame is None:
            return
        rgb=np.median(self.last_frame[max(0,y-1):y+2,max(0,x-1):x+2],axis=(0,1)).astype(int).tolist()
        self.profile.palette[key]=rgb
        self.profile.calibrated=False
        self.color_label.setText(f'{key}: RGB {rgb}')
        self.say(f'Sampled {key}. Capture & inspect to check the full board.')
    def save_profile(self):
        if self.running:
            return
        try:
            self.config()
            path,_=QFileDialog.getSaveFileName(self,'Save calibration',str(ROOT/'profiles'/(self.kind()+'.json')),'JSON (*.json)')
            if path:
                Path(path).parent.mkdir(parents=True,exist_ok=True)
                self.profile.name=self.variant.currentText()
                self.profile.save(path)
                self.say('Saved '+path)
        except Exception as exc:
            self.say(str(exc))
    def load_profile(self):
        if self.running:
            return
        try:
            path,_=QFileDialog.getOpenFileName(self,'Load calibration',str(ROOT/'profiles'),'JSON (*.json)')
            if path:
                p=Profile.load(path)
                self.apply_profile(p)
        except Exception as exc:
            self.say(str(exc))
    def apply_profile(self,p):
        if self.running:
            return
        if p.engine!='colors':
            self.mode.setCurrentIndex(1)
        target='maze' if p.engine=='iqos-maze' else 'flow' if p.engine=='iqos-flow' else p.game
        self.variant.setCurrentIndex(1 if target=='maze' else 0)
        self.profile=p
        self.renderer.setCurrentIndex(('colors','iqos-flow','iqos-maze').index(p.engine))
        self.cols.setValue(p.cols);self.rows.setValue(p.rows);self.wrap.setChecked(p.wrap);self.tolerance.setValue(p.tolerance)
        self.delay.setValue(round(p.input_delay_ms))
        self.roi_label.setText(f'Region: {p.roi}')
        self.say('Profile loaded. Auto locate or Capture & inspect the current board.')
        self.profile.calibrated=False
    def closeEvent(self,event):
        self.stop_bot()
        if self.worker and self.worker.isRunning():
            event.ignore()
            self.say('Stopping capture thread; close again when stopped')
        else:
            event.accept()
    def shutdown(self):
        self.timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.cancel.set()
            self.worker.wait(3000)

def main():
    from .simple_ui import main as simplified_main
    return simplified_main()

if __name__=='__main__':
    raise SystemExit(main())
