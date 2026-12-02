"""Photometric evidence AFTER valid registration; outputs still have no identity."""
import cv2
import numpy as np
from math import sqrt


def registered_regions(previous,current,matrix,anchor,exclusion_radius,expected_area):
    """Tolerate one-pixel registration error and a global brightness offset.

    Both old-position and new-position silhouettes can remain. These regions
    are hypotheses, not a foreground segmentation ground truth.
    """
    h,w=current.shape
    old=cv2.GaussianBlur(previous,(3,3),.6).astype(np.float32)
    new=cv2.GaussianBlur(current,(3,3),.6).astype(np.float32)
    warped=cv2.warpAffine(old,matrix,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    valid=cv2.warpAffine(np.ones((h,w),np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST)>0
    valid=cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    valid[:3,:]=valid[-3:,:]=False;valid[:,:3]=valid[:,-3:]=False
    yy,xx=np.ogrid[:h,:w]
    background=valid&((xx-anchor[0])**2+(yy-anchor[1])**2>exclusion_radius**2)
    if background.sum()<100:
        return (),0.,0
    offset=float(np.median((new-warped)[background]))
    # A min/max envelope suppresses interpolated edges of static brick patterns.
    low=cv2.erode(warped,np.ones((3,3),np.uint8))+offset
    high=cv2.dilate(warped,np.ones((3,3),np.uint8))+offset
    residual=np.maximum(np.maximum(new-high,low-new),0)
    bg=residual[background];median=float(np.median(bg));mad=float(np.median(abs(bg-median)))
    threshold=max(6.,median+4*1.4826*mad)
    mask=((residual>threshold)&valid).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    mask[~valid]=0
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    minimum=max(12,int(.012*expected_area)) if expected_area else 20
    max_side=max(60.,3.5*sqrt(expected_area)) if expected_area else 150
    for index in range(1,count):
        x,y,bw,bh,area=map(int,stats[index])
        if area<minimum or max(bw,bh)>max_side or max(bw,bh)>8*max(1,min(bw,bh)):
            continue
        if expected_area and (area>3*expected_area or bw*bh>5*expected_area):
            continue
        component=labels[y:y+bh,x:x+bw]==index
        ys,xs=np.nonzero(component)
        weights=residual[y:y+bh,x:x+bw][component]
        if weights.sum()<=0:continue
        cx=x+float(np.average(xs,weights=weights));cy=y+float(np.average(ys,weights=weights))
        candidates.append(dict(center=(cx,cy),bbox=(x,y,bw,bh),area=area,
            strength=float(weights.mean()),pixels=np.column_stack((xs+x,ys+y))))
    candidates.sort(key=lambda c:-(c['area']*c['strength']))
    return tuple(candidates[:16]),threshold,max(0,count-1)
