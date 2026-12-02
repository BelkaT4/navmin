"""Read-only foreground-weighted identity with matched local counterexamples."""
from dataclasses import dataclass,replace
from math import exp,sqrt
import numpy as np
from navmin.vision.processors.vt11.acquisition.roi import RoiRect
from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate,descriptor_similarity
from navmin.vision.processors.vt11.tracking.viewpoint_windows import foreground_weights


@dataclass(frozen=True)
class ForegroundResult:
    similarity: object
    used: bool
    reason: str
    negative_margin: float | None = None


def _weighted_similarity(a,b,weights,scale):
    total=float(weights.sum())
    def normalize(image):
        centered=image-float((image*weights).sum()/total)
        std=sqrt(float((centered*centered*weights).sum()/total))
        return centered/(std+.15)
    if min(float(a.std()),float(b.std()))<.03:return 0.
    difference=normalize(a)-normalize(b)
    return float(exp(-sqrt(float((difference*difference*weights).sum()/total))/scale))


def _best(bank,descriptor,identity_weights):
    weights=dict(identity_weights or {'appearance':.603654,'edge':.288078,'projection':.108268})
    names=('appearance','edge','projection','geometry','color','thermal_contrast','hot_area','peak_prominence',
        'hot_core_compactness','radial_hotspot_profile','energy_concentration','thermal_2d_ratio')
    denom=sum(max(0.,float(weights.get(n,0.))) for n in names)
    choices=[]
    for ref in bank._effective_descriptors():
        base=descriptor_similarity(ref,descriptor,identity_weights=identity_weights);choices.append((base,False))
        mask=foreground_weights(ref.appearance)
        if mask is None:continue
        appearance=_weighted_similarity(ref.appearance,descriptor.appearance,mask,.85)
        edge=_weighted_similarity(ref.edge_map,descriptor.edge_map,mask,.95)
        if appearance<=base.appearance or edge<base.edge:continue
        score=base.total+(max(0.,weights.get('appearance',0.))*(appearance-base.appearance)
            +max(0.,weights.get('edge',0.))*(edge-base.edge))/max(1e-9,denom)-.02
        if score>base.total:choices.append((replace(base,appearance=appearance,edge=edge,total=min(1.,score)),True))
    return max(choices,key=lambda p:p[0].total)


def compare_foreground_identity(frame,candidate,descriptor,bank,identity_weights):
    base=bank.similarity(descriptor,identity_weights=identity_weights)
    proposed,used=_best(bank,descriptor,identity_weights)
    if not used or proposed.total<=base.total:return ForegroundResult(base,False,'LEGACY_STRONGER')
    b=candidate.bbox;negatives=[]
    for dx,dy in ((-b.width,0),(b.width,0),(0,-b.height),(0,b.height)):
        x,y=b.x+dx,b.y+dy
        if x<0 or y<0 or x+b.width>frame.shape[1] or y+b.height>frame.shape[0]:continue
        # Counterfactual crops share geometry/fill, so only image evidence
        # distinguishes them. They are never returned as measured detections.
        rival=replace(candidate,bbox=RoiRect(x,y,b.width,b.height))
        score,_=_best(bank,descriptor_from_candidate(frame,rival),identity_weights)
        negatives.append(score.total)
    if len(negatives)<2:return ForegroundResult(base,False,'INSUFFICIENT_LOCAL_COUNTEREXAMPLES')
    margin=float(proposed.total-max(negatives))
    if margin<.03:return ForegroundResult(base,False,'FOREGROUND_NOT_DISTINCT',margin)
    return ForegroundResult(proposed,True,'FOREGROUND_LOCAL_MARGIN',margin)
