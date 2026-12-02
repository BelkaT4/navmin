"""Read-only motion-weighted appearance. Residuals are evidence, not identity.

Old silhouettes, parallax and moving branches can also produce residuals.
Identical spatial weights are used for the candidate and its local negatives.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from navmin.vision.processors.vt11.tracking.motion_appearance import (MotionAppearanceVerifier, AppearanceDecision,
    _crop, _histogram, _overlap)


@dataclass(frozen=True)
class ResidualMask:
    roi: tuple | None
    weights: np.ndarray | None
    reason: str
    reference_frames: tuple = ()
    active_fraction: float = 0
    threshold: float = 0


@dataclass(frozen=True)
class ResidualDecision(AppearanceDecision):
    motion_coverage: float = 0
    motion_pixels: int = 0
    mask_reason: str = ''


def build_residual_mask(current,observation,history):
    """Use only accepted image-registration pairs and their exact past frames."""
    gray=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY) if current.ndim==3 else current
    masks=[];references=[];thresholds=[];roi=None
    for pair in observation.pairs:
        if not pair.background_valid or pair.transform is None or pair.roi is None:continue
        if not 0<pair.dt_s<=.45 or pair.reference_frame>=observation.frame_index:continue
        previous=history.get(pair.reference_frame)
        if previous is None:continue
        if previous.ndim==3:previous=cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY)
        if previous.shape!=gray.shape:continue
        box=tuple(pair.roi);x,y,w,h=box
        if x<0 or y<0 or w<32 or h<32 or x+w>gray.shape[1] or y+h>gray.shape[0]:continue
        if roi is not None and roi!=box:continue
        matrix=np.asarray(pair.transform,dtype=np.float32)
        if matrix.shape!=(2,3) or not np.isfinite(matrix).all():continue
        old=cv2.GaussianBlur(previous[y:y+h,x:x+w],(3,3),.6).astype(np.float32)
        new=cv2.GaussianBlur(gray[y:y+h,x:x+w],(3,3),.6).astype(np.float32)
        warped=cv2.warpAffine(old,matrix,(w,h))
        valid=cv2.warpAffine(np.ones((h,w),np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST)
        valid=cv2.erode(valid,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        if valid.sum()<100:continue
        offset=float(np.median((new-warped)[valid]))
        low=cv2.erode(warped,np.ones((3,3),np.uint8))+offset
        high=cv2.dilate(warped,np.ones((3,3),np.uint8))+offset
        residual=np.maximum(np.maximum(new-high,low-new),0)
        values=residual[valid];median=float(np.median(values));mad=float(np.median(abs(values-median)))
        threshold=max(6.,median+4*1.4826*mad)
        active=(residual>threshold)&valid
        # A widespread residual is unreliable as a target-specific weighting mask.
        if active.sum()/valid.sum()>.25:continue
        mask=cv2.dilate(active.astype(np.float32),np.ones((3,3),np.uint8))
        mask=cv2.GaussianBlur(mask,(3,3),.6);mask[~valid]=0
        roi=box;masks.append(mask);references.append(pair.reference_frame);thresholds.append(threshold)
    if not masks:return ResidualMask(None,None,'NO_VALID_REGISTERED_MASK')
    # Intersection when multiple lags exist suppresses some displaced old silhouettes.
    weights=np.minimum.reduce(masks);weights.setflags(write=False)
    return ResidualMask(roi,weights,'REGISTERED_RESIDUAL',tuple(references),
                        float(np.mean(weights>.25)),max(thresholds))


class MotionResidualVerifier(MotionAppearanceVerifier):
    def __init__(self,config=None):
        super().__init__(config);self._prepared=None;self.last_evidence_summary=None

    def prepare_motion_evidence(self,frame,observation,history):
        self._prepared=None;self.last_evidence_summary=None
        mask=build_residual_mask(frame,observation,dict(history))
        self._prepared=(id(frame),mask)
        self.last_evidence_summary=dict(reason=mask.reason,roi=mask.roi,reference_frames=mask.reference_frames,
            active_fraction=mask.active_fraction,threshold=mask.threshold)

    @staticmethod
    def _pattern(mask,box):
        x,y,w,h=box;rx,ry,rw,rh=mask.roi
        # Never silently fill evidence beyond the registered ROI.
        if x<rx or y<ry or x+w>rx+rw or y+h>ry+rh:return None
        patch=mask.weights[y-ry:y-ry+h,x-rx:x-rx+w]
        return cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA)

    @staticmethod
    def _weighted_similarity(patch,ref,pattern):
        patch=cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA)
        a=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)/255.
        b=ref.appearance
        weights=(.15+.85*ref.mask)*(.15+.85*pattern)
        total=float(weights.sum())
        a=a-float((a*weights).sum()/total);b=b-float((b*weights).sum()/total)
        sa=float(np.sqrt((a*a*weights).sum()/total));sb=float(np.sqrt((b*b*weights).sum()/total))
        if sa<.005 or sb<.005:return 0.,(0.,0.,0.)
        a=a/sa;b=b/sb
        correlation=float(np.clip((a*b*weights).sum()/total,-1,1))
        shape=.5+.5*correlation
        appearance=float(np.exp(-np.sqrt(((a-b)**2*weights).sum()/total)/.9))
        histogram,quality=_histogram(patch,ref.mask*pattern)
        color=float(1-cv2.compareHist(ref.histogram.astype(np.float32),histogram,cv2.HISTCMP_BHATTACHARYYA))
        color_weight=.15*min(ref.color_quality,quality)
        return (.65*shape+.20*appearance+color_weight*color)/(.85+color_weight),(shape,appearance,color)

    @staticmethod
    def _rejected(proposal,reason):
        return ResidualDecision(proposal.track_id,proposal.center,proposal.bbox,0,None,None,0,0,0,
            proposal.temporally_supported,False,reason,mask_reason=reason)

    def verify(self,frame,proposals):
        prepared=self._prepared;self._prepared=None  # Evidence is single-use, even on failure.
        if not self.references:return tuple(self._rejected(p,'NO_TRUSTED_REFERENCE') for p in proposals)
        if prepared is None or prepared[0]!=id(frame):
            return tuple(self._rejected(p,'MOTION_MASK_NOT_PREPARED_FOR_FRAME') for p in proposals)
        mask=prepared[1]
        if mask.weights is None:return tuple(self._rejected(p,mask.reason) for p in proposals)
        raw=[];rejected=[]
        for p in proposals[:self.config.max_proposals]:
            best=None
            for ref_index,ref in enumerate(self.references):
                for scale in self.config.scales:
                    w=max(8,round(ref.size[0]*scale));h=max(8,round(ref.size[1]*scale))
                    for ox,oy in ((0,0),(-.12*w,0),(.12*w,0),(0,-.2*h),(0,.2*h)):
                        cx,cy=p.center[0]+ox,p.center[1]+oy
                        box=(round(cx-w/2),round(cy-h/2),w,h);patch=_crop(frame,box)
                        pattern=self._pattern(mask,box)
                        if patch is None or pattern is None:continue
                        foreground=ref.mask>.3;active=(pattern>.25)&foreground
                        pixels=int(active.sum());coverage=pixels/max(1,int(foreground.sum()))
                        if pixels<12 or coverage<.10:continue
                        score,features=self._weighted_similarity(patch,ref,pattern)
                        if best is None or score>best['score']:
                            best=dict(score=score,features=features,box=box,center=(cx,cy),reference=ref_index,
                                pattern=pattern,coverage=coverage,pixels=pixels,proposal=p)
            if best is None:rejected.append(self._rejected(p,'INSUFFICIENT_RESIDUAL_IN_TARGET_WINDOW'))
            else:raw.append(best)
        distinct=[]
        for c in sorted(raw,key=lambda c:(not c['proposal'].temporally_supported,-c['score'])):
            if not any(_overlap(c['box'],d['box'])>.5 for d in distinct):distinct.append(c)
        output=[]
        for c in distinct:
            x,y,w,h=c['box'];cx,cy=c['center'];negative=[]
            for dx,dy in ((-1.6,0),(1.6,0),(0,-1.8),(0,1.8),(-1.6,-1.8),(1.6,-1.8),(-1.6,1.8),(1.6,1.8)):
                box=(round(cx+dx*w-w/2),round(cy+dy*h-h/2),w,h);patch=_crop(frame,box)
                if patch is None or any(_overlap(box,d['box'])>.05 for d in distinct):continue
                # Same candidate-derived spatial mask, even if this background does NOT move.
                negative.append(max(self._weighted_similarity(patch,ref,c['pattern'])[0] for ref in self.references))
            background=max(negative) if negative else None
            margin=None if background is None else c['score']-background
            competitor=max((d['score'] for d in distinct if d is not c),default=0.)
            gap=c['score']-competitor;p=c['proposal']
            if not p.temporally_supported:reason='MOTION_NOT_TEMPORALLY_SUPPORTED'
            elif c['score']<self.config.min_score:reason='APPEARANCE_BELOW_THRESHOLD'
            elif len(negative)<self.config.min_background_samples:reason='INSUFFICIENT_LOCAL_BACKGROUND'
            elif margin<self.config.min_background_margin:reason='BACKGROUND_TOO_SIMILAR'
            elif gap<self.config.min_competitor_gap:reason='COMPETING_OBJECT_TOO_SIMILAR'
            else:reason='SHADOW_APPEARANCE_COMPATIBLE'
            output.append(ResidualDecision(p.track_id,c['center'],c['box'],c['score'],background,margin,
                competitor,gap,len(negative),p.temporally_supported,reason=='SHADOW_APPEARANCE_COMPATIBLE',reason,
                c['reference'],*c['features'],motion_coverage=c['coverage'],motion_pixels=c['pixels'],mask_reason=mask.reason))
        return tuple(output+rejected)
