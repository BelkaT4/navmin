"""Read-only localization seeds from image-registered residuals, never identity."""
from dataclasses import asdict,replace
from math import hypot,sqrt
import cv2
from navmin.vision.processors.vt11.tracking.relative_motion import RelativeMotionObserver


def registered_seed_candidates(confirmation,selection,expected_area):
    trace=dict(frame=selection.frame_index,reason='SOURCE_HISTORY_UNAVAILABLE',seeds=[])
    if confirmation is None or confirmation.current is None:return (),trace
    index,time,image=confirmation.current
    if index!=selection.frame_index:
        trace['reason']='CURRENT_FRAME_MISMATCH';return (),trace
    available=[h for h in confirmation.images if h[0]<index and .025<=time-h[1]<=.45]
    if not available:return (),trace
    old=min(available,key=lambda h:abs(time-h[1]-.20))
    engine=RelativeMotionObserver(replace(confirmation.engine.config,region_refinement_enabled=True))
    try:
        pair=engine.analyse_pair(old[2],image,reference_frame=old[0],frame_index=index,dt_s=time-old[1],
            center=(selection.click_x,selection.click_y),expected_area=expected_area)
    except cv2.error:
        trace['reason']='REGISTRATION_ERROR';return (),trace
    trace.update(reason=pair.reason,reference_frame=pair.reference_frame,dt_s=pair.dt_s,
        background_valid=pair.background_valid,background_inliers=pair.background_inliers,
        inlier_fraction=pair.inlier_fraction,spatial_coverage=pair.spatial_coverage,
        occupied_cells=pair.occupied_cells,background_residual_px=pair.background_residual_px,
        transform=pair.transform,compute_ms=pair.compute_ms,proposals=[asdict(p) for p in pair.proposals])
    if not pair.background_valid:return (),trace
    roi=selection.roi;seeds=[]
    for proposal_id,p in enumerate(pair.proposals):
        x,y,w,h=p.bbox;cx,cy=p.center
        if not (p.support_points>=3 or p.evidence_pixels>=max(12,.012*expected_area)):continue
        if min(w,h)<3 or max(w,h)>max(60.,3.5*sqrt(expected_area)) or w*h>5*expected_area:continue
        if not (roi.x<=x and roi.y<=y and x+w<=roi.x2 and y+h<=roi.y2):continue
        if not (roi.x<=cx<roi.x2 and roi.y<=cy<roi.y2):continue
        seeds.append(dict(bbox=(x-roi.x,y-roi.y,w,h),center=(cx-roi.x,cy-roi.y),
            area=p.evidence_pixels,source=p.source,support_points=p.support_points,
            proposal_id=proposal_id,
            distance=hypot(cx-selection.click_x,cy-selection.click_y)))
    seeds.sort(key=lambda s:(-s['support_points'],-s['area'],s['distance']))
    trace['seeds']=seeds[:3]
    return tuple(seeds[:3]),trace
