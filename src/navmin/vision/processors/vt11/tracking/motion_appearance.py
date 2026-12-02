"""Read-only target-versus-local-background verification for shadow proposals.

Scores belong to a new masked descriptor; they are not the legacy identity
score. ``compatible`` never means an accepted target or a memory update.
"""
from dataclasses import dataclass
from math import hypot
import cv2
import numpy as np


@dataclass(frozen=True)
class MotionAppearanceConfig:
    min_score: float = .58
    min_background_margin: float = .04
    min_competitor_gap: float = .04
    min_background_samples: int = 3
    max_references: int = 5
    max_proposals: int = 6
    scales: tuple = (.8,1.,1.2)


@dataclass(frozen=True)
class AppearanceDecision:
    track_id: int
    center: tuple
    bbox: tuple
    target_score: float
    background_score: float | None
    background_margin: float | None
    competitor_score: float
    competitor_gap: float
    background_samples: int
    temporally_supported: bool
    compatible: bool
    reason: str
    reference_index: int = -1
    shape_score: float = 0
    appearance_score: float = 0
    color_score: float = 0
    confirmed: bool = False


@dataclass(frozen=True)
class _Reference:
    size: tuple
    mask: np.ndarray
    contrast: np.ndarray
    appearance: np.ndarray
    histogram: np.ndarray
    color_quality: float


def _overlap(a,b):
    x,y,w,h=a;u,v,bw,bh=b
    area=max(0,min(x+w,u+bw)-max(x,u))*max(0,min(y+h,v+bh)-max(y,v))
    return area/max(1,w*h+bw*bh-area)


def _crop(frame,box):
    x,y,w,h=map(int,box)
    if w<8 or h<8 or x<0 or y<0 or x+w>frame.shape[1] or y+h>frame.shape[0]:return None
    return frame[y:y+h,x:x+w]


def _background(gray,box):
    x,y,w,h=map(int,box);pad=max(5,round(min(w,h)*.25))
    x0,y0=max(0,x-pad),max(0,y-pad);x1,y1=min(gray.shape[1],x+w+pad),min(gray.shape[0],y+h+pad)
    local=gray[y0:y1,x0:x1];mask=np.ones(local.shape,bool)
    mask[y-y0:y-y0+h,x-x0:x-x0+w]=False
    values=local[mask]
    if len(values)<10:return None
    median=float(np.median(values));mad=float(np.median(abs(values-median)))
    return median,mad


def _histogram(patch,mask):
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    foreground=mask>.3
    informative=foreground&(hsv[:,:,2]>=50)&(hsv[:,:,1]>=40)
    quality=min(1.,float(informative.sum())/max(10.,.3*float(foreground.sum())))
    hist=cv2.calcHist([hsv],[0,1],informative.astype(np.uint8)*255,[12,4],[0,180,0,256]).reshape(-1)
    return hist/max(1.,float(hist.sum())),quality


def _features(patch,background,mask,need_contrast=False):
    patch=cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)
    weights=.15+.85*mask;norm=float(weights.sum())
    contrast=np.zeros_like(gray)
    if need_contrast:
        deviation=background-gray
        magnitude=max(12.,float(np.percentile(abs(deviation)[mask>.3],75)))
        contrast=np.clip(deviation/magnitude,-2,2)
    mean=float((gray*weights).sum()/norm)
    std=float(np.sqrt(((gray-mean)**2*weights).sum()/norm))
    appearance=(gray-mean)/(std+8.)
    histogram,quality=_histogram(patch,mask)
    return contrast,appearance,histogram,quality


class MotionAppearanceVerifier:
    def __init__(self,config=None):
        self.config=config or MotionAppearanceConfig()
        if (not 0<=self.config.min_score<=1 or not 0<=self.config.min_background_margin<=1
                or not 0<=self.config.min_competitor_gap<=1 or self.config.min_background_samples<1
                or self.config.max_references<1 or self.config.max_proposals<1
                or not self.config.scales or any(not .5<=s<=2 for s in self.config.scales)):
            raise ValueError('Invalid motion-appearance configuration')
        self.references=[]
        self.sealed=False

    def add_reference(self,frame,bbox,*,trusted=False):
        """Only explicit trusted initial observations may create references."""
        if not trusted or self.sealed or len(self.references)>=self.config.max_references:return False
        if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3:raise ValueError('Expected uint8 BGR frame')
        patch=_crop(frame,bbox)
        if patch is None:return False
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);bg=_background(gray,bbox)
        if bg is None:return False
        obj=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)
        foreground=(abs(obj-bg[0])>max(12.,3*1.4826*bg[1])).astype(np.uint8)
        fraction=float(foreground.mean())
        if not .10<=fraction<=.85:return False
        mask=cv2.resize(foreground.astype(np.float32),(32,16),interpolation=cv2.INTER_AREA)
        if (mask>.3).sum()<12:return False
        contrast,appearance,hist,quality=_features(patch,bg[0],mask,need_contrast=True)
        for array in (mask,contrast,appearance,hist):array.setflags(write=False)
        self.references.append(_Reference((int(bbox[2]),int(bbox[3])),mask,contrast,appearance,hist,quality))
        return True

    def seal(self):
        self.references=tuple(self.references);self.sealed=True

    @staticmethod
    def _similarity(patch,background,ref):
        contrast,appearance,hist,quality=_features(patch,background,ref.mask)
        weight=.15+.85*ref.mask
        def score(a,b,scale):
            rmse=float(np.sqrt(((a-b)**2*weight).sum()/weight.sum()))
            return float(np.exp(-rmse/scale))
        # NCC tolerates changing illumination/background contrast better than
        # absolute foreground-vs-ring intensity: dark arms can reverse contrast.
        denominator=float(np.sqrt((appearance**2*weight).sum()*(ref.appearance**2*weight).sum()))
        correlation=float((appearance*ref.appearance*weight).sum())/max(1e-9,denominator)
        shape=.5+.5*float(np.clip(correlation,-1,1))
        appearance_score=score(appearance,ref.appearance,.9)
        color=float(1-cv2.compareHist(ref.histogram.astype(np.float32),hist.astype(np.float32),cv2.HISTCMP_BHATTACHARYYA))
        color_weight=.15*min(ref.color_quality,quality)
        total=(.65*shape+.20*appearance_score+color_weight*color)/(.85+color_weight)
        return total,(shape,appearance_score,color)

    def _score_box(self,frame,gray,box,ref,cache=None):
        patch=_crop(frame,box)
        if patch is None:return None
        if cache is None:bg=_background(gray,box)
        else:
            if box not in cache:cache[box]=_background(gray,box)
            bg=cache[box]
        return None if bg is None else self._similarity(patch,bg[0],ref)

    def verify(self,frame,proposals):
        if not self.references:
            return tuple(AppearanceDecision(p.track_id,p.center,p.bbox,0,None,None,0,0,0,p.temporally_supported,False,'NO_TRUSTED_REFERENCE') for p in proposals)
        if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3:raise ValueError('Expected uint8 BGR frame')
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        cache={}
        raw=[]
        for proposal in proposals[:self.config.max_proposals]:
            best=None
            for ref_index,ref in enumerate(self.references):
                for scale in self.config.scales:
                    w=max(8,round(ref.size[0]*scale));h=max(8,round(ref.size[1]*scale))
                    for ox,oy in ((0,0),(-.12*w,0),(.12*w,0),(0,-.20*h),(0,.20*h)):
                        cx,cy=proposal.center[0]+ox,proposal.center[1]+oy
                        box=(round(cx-w/2),round(cy-h/2),w,h)
                        score=self._score_box(frame,gray,box,ref,cache)
                        if score is not None and (best is None or score[0]>best['score']):
                            best=dict(score=score[0],features=score[1],box=box,center=(cx,cy),reference=ref_index,proposal=proposal)
            if best is not None:raw.append(best)
        # Several motion fragments around one image window must not compete as different objects.
        distinct=[]
        for candidate in sorted(raw,key=lambda c:(not c['proposal'].temporally_supported,-c['score'])):
            if not any(_overlap(candidate['box'],other['box'])>.5 for other in distinct):distinct.append(candidate)
        output=[]
        for candidate in distinct:
            box=candidate['box'];x,y,w,h=box;cx,cy=candidate['center'];negative=[]
            for dx,dy in ((-1.6,0),(1.6,0),(0,-1.8),(0,1.8),(-1.6,-1.8),(1.6,-1.8),(-1.6,1.8),(1.6,1.8)):
                background_box=(round(cx+dx*w-w/2),round(cy+dy*h-h/2),w,h)
                if any(_overlap(background_box,other['box'])>.05 for other in distinct):continue
                scores=[self._score_box(frame,gray,background_box,ref,cache) for ref in self.references]
                scores=[s[0] for s in scores if s is not None]
                if scores:negative.append(max(scores))
            background=max(negative) if negative else None
            margin=None if background is None else candidate['score']-background
            competitor=max((other['score'] for other in distinct if other is not candidate),default=0.)
            gap=candidate['score']-competitor
            proposal=candidate['proposal']
            if not proposal.temporally_supported:reason='MOTION_NOT_TEMPORALLY_SUPPORTED'
            elif candidate['score']<self.config.min_score:reason='APPEARANCE_BELOW_THRESHOLD'
            elif len(negative)<self.config.min_background_samples:reason='INSUFFICIENT_LOCAL_BACKGROUND'
            elif margin<self.config.min_background_margin:reason='BACKGROUND_TOO_SIMILAR'
            elif gap<self.config.min_competitor_gap:reason='COMPETING_OBJECT_TOO_SIMILAR'
            else:reason='SHADOW_APPEARANCE_COMPATIBLE'
            output.append(AppearanceDecision(proposal.track_id,candidate['center'],box,candidate['score'],background,margin,
                competitor,gap,len(negative),proposal.temporally_supported,reason=='SHADOW_APPEARANCE_COMPATIBLE',reason,
                candidate['reference'],*candidate['features']))
        return tuple(output)
