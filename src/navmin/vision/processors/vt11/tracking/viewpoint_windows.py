"""Bounded geometry variants of an immutable trusted template, localization only."""
from math import ceil,hypot
import cv2
import numpy as np
from navmin.vision.processors.vt11.acquisition.contrast_split import _iou


def foreground_weights(template):
    """Soft mask from the trusted image only, never from current background."""
    border=np.concatenate([template[0],template[-1],template[:,0],template[:,-1]])
    background=float(np.median(border));mad=float(np.median(abs(border-background)))
    mask=(abs(template-background)>max(.3,2.5*1.4826*mad)).astype(np.float32)
    fraction=float(mask.mean())
    if not .1<=fraction<=.65:return None
    return .15+.85*cv2.GaussianBlur(mask,(3,3),.6)


def weighted_ncc(image,template,weights):
    """Weighted zero-mean normalized correlation with invalid flat patches rejected."""
    image=np.asarray(image,np.float32);template=np.asarray(template,np.float32)
    weights=np.asarray(weights,np.float32);total=float(weights.sum())
    centered=template-float((template*weights).sum()/total)
    energy=float((centered*centered*weights).sum())
    shape=(image.shape[0]-template.shape[0]+1,image.shape[1]-template.shape[1]+1)
    if energy<1e-6:return np.full(shape,-1.,np.float32)
    numerator=cv2.matchTemplate(image,weights*centered,cv2.TM_CCORR)
    sums=cv2.matchTemplate(image,weights,cv2.TM_CCORR)
    squared=cv2.matchTemplate(image*image,weights,cv2.TM_CCORR)
    variance=squared-sums*sums/total
    denominator=np.sqrt(np.maximum(0,variance)*energy)
    result=np.full_like(numerator,-1.)
    np.divide(numerator,denominator,out=result,where=variance>max(1.,total*.01))
    return np.where(np.isfinite(result),np.clip(result,-1.,1.),-1.)


def template_variants(template):
    h,w=template.shape
    yield template,np.eye(2),dict(angle=0.,width_ratio=1.,height_ratio=1.)
    for angle in (-20.,-10.,10.,20.):
        matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1.)
        ww=ceil(abs(matrix[0,0])*w+abs(matrix[0,1])*h)
        hh=ceil(abs(matrix[1,0])*w+abs(matrix[1,1])*h)
        matrix[:,2]+=[(ww-w)/2,(hh-h)/2]
        transformed=cv2.warpAffine(template,matrix,(ww,hh),borderValue=float(np.median(template)))
        yield transformed,matrix[:,:2],dict(angle=angle,width_ratio=1.,height_ratio=1.)
    for sx,sy in ((.8,1.25),(1.2,.8)):
        transformed=cv2.resize(template,(max(8,round(w*sx)),max(8,round(h*sy))))
        yield transformed,np.diag([sx,sy]),dict(angle=0.,width_ratio=sx,height_ratio=sy)


def viewpoint_hypotheses(model,gray,response,threshold,seeds,extent,ratio,expected_area,limits,*,audit=None,support_geometry=False):
    """Same image support and NCC gates as the original, no identity override."""
    lower,upper=limits;hypotheses=[];attempts=[]
    def count(reason):
        if audit is not None:audit['gates'][reason]=audit['gates'].get(reason,0)+1
    if audit is not None:audit.update(gates={},maximum_peak_ncc=-1.,minimum_area_seen=None,maximum_area_seen=None)
    for template,linear,variant in template_variants(model.template):
        factor=np.array([extent[0]/model.extent[0],extent[1]/model.extent[1]])
        for seed in seeds:
            sx,sy=seed['center'];best=None
            for scale in (.9,1.,1.1):
                w=max(8,round(template.shape[1]*factor[0]*scale));h=max(8,round(template.shape[0]*factor[1]*scale))
                rx=max(8,round(.35*w));ry=max(6,round(.35*h))
                x0=max(0,round(sx-w/2)-rx);y0=max(0,round(sy-h/2)-ry)
                x1=min(gray.shape[1],round(sx+w/2)+rx);y1=min(gray.shape[0],round(sy+h/2)+ry)
                if x1-x0<w or y1-y0<h:count('SEARCH_TOO_SMALL');continue
                resized=cv2.resize(template,(w,h),interpolation=cv2.INTER_LINEAR)
                if resized.std()<.03:count('TEMPLATE_FLAT');continue
                image=gray[y0:y1,x0:x1].astype(np.float32)
                match=cv2.matchTemplate(image,resized,cv2.TM_CCOEFF_NORMED)
                weights=foreground_weights(resized)
                weighted=None if weights is None else weighted_ncc(image,resized,weights)
                if weighted is not None:match=np.maximum(match,weighted)
                yy,xx=np.indices(match.shape);cx=xx+x0+w/2;cy=yy+y0+h/2
                valid=(abs(cx-sx)<=.4*w)&(abs(cy-sy)<=.4*h)
                match=np.where(valid&np.isfinite(match),match,-1.)
                _,score,_,location=cv2.minMaxLoc(match)
                if audit is not None:audit['maximum_peak_ncc']=max(audit['maximum_peak_ncc'],float(score))
                x=x0+location[0];y=y0+location[1]
                if score<.5:count('NCC_BELOW_THRESHOLD');continue
                if x<=1 or y<=1 or x+w>=gray.shape[1]-1 or y+h>=gray.shape[0]-1:count('ORIGINAL_ROI_BORDER');continue
                support=response[y:y+h,x:x+w]>=threshold;area=int(support.sum())
                if audit is not None:
                    audit['minimum_area_seen']=area if audit['minimum_area_seen'] is None else min(audit['minimum_area_seen'],area)
                    audit['maximum_area_seen']=area if audit['maximum_area_seen'] is None else max(audit['maximum_area_seen'],area)
                geometry_ratio=None
                if support_geometry:
                    # Only image-registered regions may use this separate metric.
                    pixels=seed.get('area',0);points=seed.get('support_points',0)
                    if (seed.get('source') not in ('REGISTERED_DIFFERENCE','REFINED_MOTION','SPARSE_FLOW')
                            or weights is None or not (pixels>=max(24,.012*expected_area) or points>=3)):
                        count('REGISTERED_SUPPORT_INSUFFICIENT');continue
                    bx,by,bw,bh=seed['bbox']
                    overlap=max(0,min(x+w,bx+bw)-max(x,bx))*max(0,min(y+h,by+bh)-max(y,by))
                    if overlap<.6*bw*bh or float(gray[y:y+h,x:x+w].std())<4:
                        count('REGISTERED_SUPPORT_NOT_LOCALIZED');continue
                    geometry_ratio=float(abs(np.linalg.det(linear))*scale*scale)
                    if not .4<=geometry_ratio<=2.5:count('WINDOW_GEOMETRY_INCOMPATIBLE');continue
                elif area<max(lower,.2*expected_area):count('CONTRAST_AREA_BELOW_MIN');continue
                if area>min(upper,2*expected_area):count('CONTRAST_AREA_ABOVE_MAX');continue
                count('VALID_WINDOW')
                offset=(linear@np.asarray(model.offset))*ratio*scale
                proposal=dict(bbox=(x,y,w,h),ncc=float(score),area=area,scale=scale,variant=variant,
                    weighted_localization=bool(weighted is not None and weighted[location[1],location[0]]>=score-1e-6),
                    center_offset=tuple(map(float,offset)),mean_response=float(response[y:y+h,x:x+w][support].mean()) if area else 0.,
                    peak_response=float(response[y:y+h,x:x+w].max()))
                if geometry_ratio is not None:
                    proposal.update(window_geometry_ratio=geometry_ratio,registered_support_pixels=int(pixels),
                        registered_support_points=int(points),measurement_kind='REGISTERED_GEOMETRY_WINDOW',
                        support_group=(seed['source'],*seed['bbox'],seed.get('proposal_id')))
                if best is None or score>best['ncc']:best=proposal
            if best is not None:attempts.append(best)
    # Multiple geometric descriptions of the same image peak are not rivals.
    # Different centres remain distinct and still participate in the gap gate.
    for p in sorted(attempts,key=lambda p:-p['ncc']):
        x,y,w,h=p['bbox'];center=(x+w/2+p['center_offset'][0],y+h/2+p['center_offset'][1])
        if any(hypot(center[0]-(q['bbox'][0]+q['bbox'][2]/2+q['center_offset'][0]),
                     center[1]-(q['bbox'][1]+q['bbox'][3]/2+q['center_offset'][1]))<6
                and _iou(p['bbox'],q['bbox'])>.5 for q in hypotheses):continue
        hypotheses.append(p)
    return hypotheses[:2],len(attempts)
