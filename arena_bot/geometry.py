"""Locate the visible flat gray IQOS Flow playfield from RGB pixels."""
import numpy as np
import cv2


ASPECT_MIN,ASPECT_MAX=1.15,1.60
# v18 (Snake, D1): full-grid check. Live v17 150706/151141: the relocation ran while the snake filled column 0, the
# gray component was 20 columns wide (aspect 1.43, inside 1.15-1.60) and the ROI cut 44 % of a column for 293 s.
# A candidate must have the Chrome board aspect (21x14, 1.506 +- 3 %) or the IQOS CLUB preview aspect (21x17,
# 1.22 +- 3 %), and the bright border line just outside the gray on all four sides. A side without it is extended
# by whole columns/rows toward the expected aspect (a column covered by the snake or a bar) and checked again.
FULL_GRID_V18=True
BOARD_SHAPES=((1.506,21,14),(1.22,21,17))      # (aspect, cols, rows)
SHAPE_TOL=0.03
BORDER_SHARE=0.6                               # share of a side's length that must show the border line
STRICT_ASPECT=(1.05,1.80)                      # gray components tried by full_grid (a covered row or column)


def _border_side(rgb,x,y,w,h,side):
    """Share of the side's length (middle 90 %) with a saturated bright pixel just outside the gray rectangle."""
    H,W=rgb.shape[:2]
    band=max(2,int(round(h*0.02)))
    if side in 'LR':
        a,b=y+int(h*.05),y+int(h*.95)
        c0,c1=(x-band,x) if side=='L' else (x+w,x+w+band)
        c0,c1=max(0,c0),min(W,c1)                  # a crop may keep only part of the line
        if c1-c0<2 or b<=a:
            return 0.0
        patch=rgb[a:b,c0:c1]
        axis=1
    else:
        a,b=x+int(w*.05),x+int(w*.95)
        r0,r1=(y-band,y) if side=='T' else (y+h,y+h+band)
        r0,r1=max(0,r0),min(H,r1)
        if r1-r0<2 or b<=a:
            return 0.0
        patch=rgb[r0:r1,a:b]
        axis=0
    p=patch.astype(np.int16)
    hi=p.max(-1);lo=p.min(-1)
    line=(hi>=150)&(hi-lo>=40)
    return float(line.any(axis=axis).mean())


def full_grid(rgb,x,y,w,h):
    """v18: ``(x, y, w, h)`` of the inner gray rectangle with its border on all four sides and a board aspect,
    after extending one side by whole cells if needed, else None."""
    sides={s:_border_side(rgb,x,y,w,h,s)>=BORDER_SHARE for s in 'LRTB'}
    def shape_ok(ww,hh):
        return any(abs((ww/hh)/a-1.0)<=SHAPE_TOL for a,_c,_r in BOARD_SHAPES)
    if all(sides.values()) and shape_ok(w,h):
        return x,y,w,h
    # A covered edge column/row: its saturated sprites can pass for the border line, so every side is tried, the
    # sides without a border first; the other three sides must show the border.
    for s in sorted('LRTB',key=lambda k:sides[k]):
        if sum(1 for k,ok in sides.items() if k!=s and not ok):
            continue
        for aspect,cols,rows in BOARD_SHAPES:
            if s in 'LR':
                pitch=h/rows
                n=int(round((h*aspect-w)/pitch))
                if not 1<=n<=2:
                    continue
                ext=int(round(n*pitch))
                nx,nw=(x-ext,w+ext) if s=='L' else (x,w+ext)
                ny,nh=y,h
            else:
                pitch=w/cols
                n=int(round((w/aspect-h)/pitch))
                if not 1<=n<=2:
                    continue
                ext=int(round(n*pitch))
                ny,nh=(y-ext,h+ext) if s=='T' else (y,h+ext)
                nx,nw=x,w
            if abs((nw/nh)/aspect-1.0)<=SHAPE_TOL and _border_side(rgb,nx,ny,nw,nh,s)>=BORDER_SHARE:
                return nx,ny,nw,nh
    return None


def detect_flow_board(rgb,strict=None):
    """Padded ``(x, y, w, h)`` of the largest flat-gray board, or None. ``strict`` (default ``FULL_GRID_V18``):
    the v18 full-grid check (board aspect, border line on all four sides)."""
    rgb=np.asarray(rgb)
    strict=FULL_GRID_V18 if strict is None else strict
    lo=rgb.min(axis=2);hi=rgb.max(axis=2)
    mask=((hi-lo<8)&(lo>=75)&(hi<=155)).astype('uint8')
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    candidates=[]
    for x,y,w,h,area in stats[1:]:
        # flow-v1: Chrome board 456x304 (aspect 1.50, 21x14); IQOS CLUB app Flow preview 347x284 (1.22, 21x17)
        amin,amax=STRICT_ASPECT if strict else (ASPECT_MIN,ASPECT_MAX)
        if w>=200 and h>=120 and amin<w/h<amax and area/(w*h)>.86:
            box=(int(x),int(y),int(w),int(h))
            if strict:
                box=full_grid(rgb,*box)
                if box is None:
                    continue
            candidates.append((int(area),box))
    if not candidates:
        return None
    x,y,w,h=max(candidates)[1]
    # Keep the outline and rounded corners. The icon recognizer uses them to
    # distinguish a complete playfield from a clipped gray rectangle.
    x0=max(0,x-3);y0=max(0,y-3)
    x1=min(rgb.shape[1],x+w+3);y1=min(rgb.shape[0],y+h+3)
    return x0,y0,x1-x0,y1-y0
