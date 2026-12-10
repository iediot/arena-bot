from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from .lab import PALETTE

@dataclass
class Profile:
    name: str = "Custom board"
    cols: int = 20
    rows: int = 20
    wrap: bool = False
    roi: list[int] = field(default_factory=lambda:[0,0,480,480])
    palette: dict = field(default_factory=lambda:{**{k:list(v) for k,v in PALETTE.items()},"enemy":[222,70,90]})
    tolerance: float = 65
    calibrated: bool = False
    engine: str = "colors"
    input_delay_ms: float = 0
    game: str = "flow"
    # Maze tuning for one platform (None = the desktop backend's default, on for Windows): play around a small
    # obscured patch; L4/L5 safety before the key latency is measured; direct hunt of blue flames.
    maze_small_patch: bool | None = None
    maze_l45_safety: bool | None = None
    maze_direct_hunt: bool | None = None

    def validate(self):
        if self.game not in ("flow","maze"):
            raise ValueError("Game must be flow or maze")
        if self.engine not in ("colors","iqos-flow","iqos-maze"):
            raise ValueError("Unknown vision engine")
        for k in ("maze_small_patch","maze_l45_safety","maze_direct_hunt"):
            if getattr(self,k) is not None and not isinstance(getattr(self,k),bool):
                raise ValueError(f"{k} must be true, false or null")
        if not 0 <= self.input_delay_ms <= 2000:
            raise ValueError("Input delay must be between 0 and 2000 ms")
        if type(self.cols) is not int or type(self.rows) is not int or not 4 <= self.cols <= 80 or not 4 <= self.rows <= 80:
            raise ValueError("Grid dimensions must be between 4 and 80")
        if len(self.roi)!=4 or any(type(v) is not int for v in self.roi) or min(self.roi[2:]) < 40:
            raise ValueError("Select a board rectangle at least 40 × 40 pixels")
        if not 1 <= self.tolerance <= 150:
            raise ValueError("Color tolerance must be between 1 and 150")
        for k in (*PALETTE,"enemy"):
            if k not in self.palette or len(self.palette[k])!=3 or any(type(x) is not int or not 0<=x<=255 for x in self.palette[k]):
                raise ValueError(f"Palette requires valid RGB values for {k}")
        if len({tuple(v) for v in self.palette.values()}) != len(self.palette):
            raise ValueError("Every entity must have a distinct color")

    def save(self,path):
        self.validate()
        data=asdict(self)
        data['calibrated']=False
        Path(path).write_text(json.dumps(data,indent=2)+"\n")

    @classmethod
    def load(cls,path):
        result=cls(**json.loads(Path(path).read_text()))
        result.validate()
        return result


def maze_platform_flags(profile,io):
    """Maze tuning that only helps one platform: {'small_patch', 'l45_safety', 'direct_hunt'}. A profile value
    (``maze_small_patch`` / ``maze_l45_safety`` / ``maze_direct_hunt``, True/False) wins; None means the desktop
    backend's default (``MAZE_SMALL_PATCH`` / ``MAZE_L45_SAFETY`` / ``MAZE_DIRECT_HUNT``: on for the Windows backend,
    off elsewhere)."""
    out={}
    for key,attr in (('small_patch','MAZE_SMALL_PATCH'),('l45_safety','MAZE_L45_SAFETY'),
                     ('direct_hunt','MAZE_DIRECT_HUNT')):
        v=getattr(profile,'maze_'+key,None)
        out[key]=bool(v) if v is not None else bool(getattr(io,attr,False))
    return out

def apply_maze_platform_flags(ctrl,tracker,flags):
    """Small obscured patch on the Maze tracker; L4/L5 safety fallback (before the key latency is measured) and
    direct hunt on the controller, which passes them to the planner. The measured latency itself still gates the
    L4/L5 levers (Controller._planner_latency_sync)."""
    inner=getattr(tracker,'tracker',tracker)
    if inner is not None and hasattr(inner,'SMALL_PATCH'):
        inner.SMALL_PATCH=bool(flags.get('small_patch'))
    ctrl.MAZE_L45_HINT=True if flags.get('l45_safety') else None
    ctrl.MAZE_DIRECT_HUNT_HINT=True if flags.get('direct_hunt') else None
