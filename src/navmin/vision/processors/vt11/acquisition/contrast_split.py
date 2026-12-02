"""Conservative splitting of oversized visible contrast components.

Two higher contrast levels or two opening scales must expose the same compact child. This
generates candidates only; identity and tracking gates remain mandatory.
Only parents already exceeding the original area cap are considered.
"""
from math import hypot,sqrt
import cv2
import numpy as np


def _iou(a,b):
    x,y,w,h=a;u,v,bw,bh=b
    overlap=max(0,min(x+w,u+bw)-max(x,u))*max(0,min(y+h,v+bh)-max(y,v))
    return overlap/max(1,w*h+bw*bh-overlap)


def split_oversized_components(response,labels,stats,threshold,selection,expected,area_limits,*,audit=None):
    if expected is None or expected<100:return ()
    from navmin.vision.processors.vt11.acquisition.candidate_detector import _component_spread
    lower,upper=area_limits;linear=sqrt(expected);roi=selection.roi
    prior=np.array([selection.click_x-roi.x,selection.click_y-roi.y])
    radius=max(35.,min(70.,1.25*linear));output=[]
    parents=[]
    for label in range(1,len(stats)):
        x,y,w,h,area=map(int,stats[label])
        if area<=upper:continue
        ys,xs=np.nonzero(labels[y:y+h,x:x+w]==label)
        distance=float(np.sqrt(((xs+x-prior[0])**2+(ys+y-prior[1])**2).min()))
        if distance<=25:parents.append((distance,label))
    # Bound work even in textured backgrounds.
    for _,parent in sorted(parents)[:3]:
        x,y,w,h,_=map(int,stats[parent]);parent_mask=labels[y:y+h,x:x+w]==parent
        # Spectral persistence first, then narrow-bridge removal at fixed contrast.
        groups=[[(m,1) for m in (2.,3.,4.)]]
        kernels=sorted({max(3,min(15,int(round(f*linear))|1)) for f in (.12,.17,.22,.27,.32)})
        groups.extend([[(m,k) for k in kernels] for m in (2.,3.,4.)])
        parent_output_start=len(output)
        for group in groups:
            if len(output)>parent_output_start:break
            previous=[]
            for multiplier,opening in group:
                mask=((response[y:y+h,x:x+w]>=threshold*multiplier)&parent_mask).astype(np.uint8)
                mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
                if opening>1:mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(opening,opening)))
                mask[~parent_mask]=0
                _,parts,child_stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
                current=[]
                for k in range(1,len(child_stats)):
                    bx,by,bw,bh,area=map(int,child_stats[k]);box=(x+bx,y+by,bw,bh)
                    center=np.asarray(centers[k])+[x,y];reason=None
                    if not max(lower,.35*expected)<=area<=min(upper,1.8*expected):reason='CHILD_AREA'
                    elif min(bw,bh)<max(5,.15*linear) or max(bw,bh)>3*linear or max(bw,bh)>5*min(bw,bh):reason='CHILD_SHAPE'
                    elif box[0]<=1 or box[1]<=1 or box[0]+bw>=roi.width-1 or box[1]+bh>=roi.height-1:reason='CHILD_ROI_BORDER'
                    elif np.linalg.norm(center-prior)>radius:reason='CHILD_DISTANCE'
                    component=parts[by:by+bh,bx:bx+bw]==k
                    if reason is None:
                        major,minor=_component_spread(component,area)
                        if major>=32*max(minor,1e-6):reason='CHILD_LINE'
                    if audit is not None:audit.append(dict(parent=parent,multiplier=multiplier,opening_kernel=opening,bbox=[roi.x+box[0],roi.y+box[1],bw,bh],area=area,reason=reason or 'GEOMETRY_PASS'))
                    if reason is not None:continue
                    values=response[y+by:y+by+bh,x+bx:x+bx+bw][component]
                    candidate=dict(bbox=box,center=tuple(map(float,center)),area=area,mean_response=float(values.mean()),
                        peak_response=float(values.max()),threshold_multiplier=multiplier,opening_kernel=opening)
                    current.append(candidate)
                    for old in previous:
                        if (hypot(old['center'][0]-center[0],old['center'][1]-center[1])<=max(4,.15*linear)
                                and _iou(old['bbox'],box)>=.45 and .55<=area/old['area']<=1.8
                                and not any(_iou(old['bbox'],other['bbox'])>.4 for other in output)):
                            output.append(old)
                previous=current
    return tuple(output[:2])
