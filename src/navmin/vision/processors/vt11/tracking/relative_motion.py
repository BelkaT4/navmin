"""Image-only relative-motion proposals. No identity, memory or actuator updates.

``background_valid`` describes registration quality, never target confidence.
Every MotionProposal remains unconfirmed and is intended for shadow evaluation.
"""
from collections import deque
from dataclasses import dataclass
from math import hypot, sqrt
from time import perf_counter
from dataclasses import replace
import cv2
import numpy as np
from navmin.vision.processors.vt11.tracking.motion_regions import registered_regions


@dataclass(frozen=True)
class RelativeMotionConfig:
    enabled: bool = False
    roi_radius_px: int = 230
    target_exclusion_radius_px: int = 70
    grid_cell_px: int = 80
    corners_per_cell: int = 8
    max_points: int = 360
    fb_max_error_px: float = 1.0
    ransac_error_px: float = 1.5
    min_background_inliers: int = 20
    min_inlier_fraction: float = .65
    min_spatial_coverage: float = .25
    min_occupied_cells: int = 8
    min_pair_dt_s: float = .025
    max_pair_dt_s: float = .45
    preferred_pair_dt_s: float = .20
    history_frames: int = 12
    max_pairs_per_frame: int = 2
    min_relative_shift_px: float = 1.5
    cluster_min_points: int = 3
    max_proposals: int = 4
    max_background_displacement_px: float = 200
    region_refinement_enabled: bool = False

    def validate(self):
        if not 64 <= self.roi_radius_px <= 500:
            raise ValueError('ROI radius must be 64..500')
        if not 0 <= self.target_exclusion_radius_px < self.roi_radius_px:
            raise ValueError('Target exclusion must fit inside ROI')
        if self.grid_cell_px < 16 or self.corners_per_cell < 1 or self.max_points < 20:
            raise ValueError('Invalid feature budget')
        if not 0 < self.min_pair_dt_s <= self.preferred_pair_dt_s <= self.max_pair_dt_s:
            raise ValueError('Invalid physical-time intervals')
        if self.history_frames < 2 or self.max_pairs_per_frame not in (1,2):
            raise ValueError('Invalid history/pair budget')
        if self.min_background_inliers < 4 or self.min_occupied_cells < 2:
            raise ValueError('Insufficient background gates')
        if not 0 < self.min_inlier_fraction <= 1 or not 0 < self.min_spatial_coverage <= 1:
            raise ValueError('Invalid consensus/coverage')
        if min(self.fb_max_error_px,self.ransac_error_px,self.min_relative_shift_px,self.max_background_displacement_px) <= 0:
            raise ValueError('Invalid error/displacement limits')
        if self.cluster_min_points < 3 or self.max_proposals < 1:
            raise ValueError('Invalid proposal limits')


@dataclass(frozen=True)
class MotionProposal:
    center: tuple[float,float]
    bbox: tuple[int,int,int,int]
    support_points: int
    relative_displacement: tuple[float,float] | None
    relative_speed_px_s: float | None
    coherence: float
    confirmed: bool = False
    source: str = 'SPARSE_FLOW'
    flow_supported: bool = True
    evidence_pixels: int = 0


@dataclass(frozen=True)
class MotionPairResult:
    frame_index: int
    reference_frame: int
    dt_s: float
    background_valid: bool
    reason: str
    roi: tuple[int,int,int,int] | None = None
    detected_points: int = 0
    matched_points: int = 0
    background_inliers: int = 0
    inlier_fraction: float = 0
    spatial_coverage: float = 0
    occupied_cells: int = 0
    background_residual_px: float = 0
    anomaly_threshold_px: float = 0
    background_displacement: tuple[float,float] | None = None
    transform: tuple | None = None
    anomalous_points: int = 0
    proposals: tuple[MotionProposal,...] = ()
    compute_ms: float = 0
    photometric_threshold: float = 0
    region_components: int = 0
    region_compute_ms: float = 0


@dataclass(frozen=True)
class MotionObservation:
    frame_index: int
    reason: str
    pairs: tuple[MotionPairResult,...] = ()
    compute_ms: float = 0


def _gray(frame):
    if not isinstance(frame,np.ndarray) or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 image')
    if frame.ndim == 2:
        return np.ascontiguousarray(frame)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    raise ValueError('Expected gray or BGR image')


def _proposals(points, vectors, roi, dt, expected_area, config):
    """Cluster by location AND residual direction; never declare target identity."""
    if len(points) < config.cluster_min_points:
        return ()
    radius=max(12.,min(30.,.55*sqrt(expected_area))) if expected_area else 20.
    distances=np.sum((points[:,None,:]-points[None,:,:])**2,axis=2)
    vector_distances=np.linalg.norm(vectors[:,None,:]-vectors[None,:,:],axis=2)
    norms=np.linalg.norm(vectors,axis=1)
    cosine=(vectors@vectors.T)/np.maximum(1e-9,norms[:,None]*norms[None,:])
    connected=((distances<=radius**2)&(cosine>=.7)
               &(vector_distances<=np.maximum(2.,.65*np.maximum(norms[:,None],norms[None,:]))))
    remaining=np.ones(len(points),dtype=bool);groups=[]
    while remaining.any():
        seed=int(np.flatnonzero(remaining)[0]);remaining[seed]=False;group=[seed];queue=[seed]
        while queue:
            index=queue.pop()
            neighbors=np.flatnonzero(remaining&connected[index]).tolist()
            remaining[neighbors]=False;queue.extend(neighbors);group.extend(neighbors)
        if len(group) >= config.cluster_min_points:
            groups.append(group)
    result=[];x0,y0,w,h=roi
    for indices in groups:
        p=points[indices];v=vectors[indices];median=np.median(v,axis=0)
        center=np.median(p,axis=0)
        spread=np.median(np.linalg.norm(v-median,axis=1))
        coherence=float(1/(1+spread/max(1.,np.linalg.norm(median))))
        lower=np.maximum(0,np.floor(p.min(axis=0)-6)).astype(int)
        upper=np.minimum([w,h],np.ceil(p.max(axis=0)+7)).astype(int)
        width,height=(upper-lower).tolist()
        max_side=max(50.,3*sqrt(expected_area)) if expected_area else 130.
        if width<=0 or height<=0 or max(width,height)>max_side:
            continue
        if expected_area and width*height > 4*expected_area:
            continue
        result.append(MotionProposal((float(center[0]+x0),float(center[1]+y0)),
            (int(lower[0]+x0),int(lower[1]+y0),width,height),len(indices),
            (float(median[0]),float(median[1])),float(np.linalg.norm(median)/dt),coherence))
    return tuple(sorted(result,key=lambda p:(-p.support_points,-p.coherence,p.center))[:config.max_proposals])


def _region_proposals(sparse,regions,points,vectors,roi,dt,expected_area,config):
    x0,y0,_,_=roi
    result=list(sparse);used=set()
    radius=max(20.,sqrt(expected_area)) if expected_area else 30.
    for region in regions:
        x,y,w,h=region['bbox'];cx,cy=region['center'];global_center=(cx+x0,cy+y0)
        support=((points[:,0]>=x-4)&(points[:,0]<=x+w+4)&(points[:,1]>=y-4)&(points[:,1]<=y+h+4)) if len(points) else np.zeros(0,dtype=bool)
        count=int(support.sum())
        displacement=tuple(map(float,np.median(vectors[support],axis=0))) if count else None
        speed=None if displacement is None else hypot(*displacement)/dt
        proposal=MotionProposal(global_center,(x+x0,y+y0,w,h),count,displacement,speed,
            float(min(1.,region['strength']/30)),source='REGISTERED_DIFFERENCE',flow_supported=count>0,evidence_pixels=region['area'])
        nearest=min(range(len(sparse)),key=lambda i:hypot(global_center[0]-sparse[i].center[0],global_center[1]-sparse[i].center[1])) if sparse else None
        if nearest is not None and hypot(global_center[0]-sparse[nearest].center[0],global_center[1]-sparse[nearest].center[1])<=radius:
            parent=sparse[nearest];ratio=w*h/max(1,parent.bbox[2]*parent.bbox[3])
            if nearest not in used and .6<=ratio<=2.5:
                result[nearest]=replace(proposal,source='REFINED_MOTION')
                used.add(nearest)
            # Do not duplicate the old/new silhouettes around the same flow group.
            continue
        if not any(hypot(global_center[0]-q.center[0],global_center[1]-q.center[1])<18 for q in result):
            result.append(proposal)
    return tuple(result[:config.max_proposals])


class RelativeMotionObserver:
    def __init__(self, config=None):
        self.config=config or RelativeMotionConfig()
        self.config.validate()
        self.history=deque(maxlen=self.config.history_frames)

    def reset(self):
        self.history.clear()

    def analyse_pair(self, previous, current, *, reference_frame, frame_index, dt_s, center, expected_area=None):
        cfg=self.config;started=perf_counter()
        fields=dict(frame_index=frame_index,reference_frame=reference_frame,dt_s=dt_s)
        def done(reason, valid=False, **extra):
            return MotionPairResult(**fields,background_valid=valid,reason=reason,
                                    compute_ms=(perf_counter()-started)*1000,**extra)
        if not cfg.enabled:
            return done('DISABLED')
        if expected_area is not None and (not np.isfinite(expected_area) or expected_area<=0):
            return done('INVALID_EXPECTED_AREA')
        if not np.isfinite(dt_s) or not cfg.min_pair_dt_s <= dt_s <= cfg.max_pair_dt_s:
            return done('TIME_INTERVAL_OUT_OF_RANGE')
        prev,cur=_gray(previous),_gray(current)
        if prev.shape != cur.shape:
            return done('FRAME_SIZE_CHANGED')
        if center is None or not np.isfinite(center).all():
            return done('NO_SEARCH_ANCHOR')
        height,width=cur.shape;cx,cy=map(float,center)
        if not 0<=cx<width or not 0<=cy<height:
            return done('SEARCH_ANCHOR_OUTSIDE_FRAME')
        radius=cfg.roi_radius_px
        x0,y0=max(0,round(cx)-radius),max(0,round(cy)-radius)
        x1,y1=min(width,round(cx)+radius+1),min(height,round(cy)+radius+1)
        prev,cur=prev[y0:y1,x0:x1],cur[y0:y1,x0:x1]
        h,w=cur.shape;roi=(x0,y0,w,h);anchor=np.array([cx-x0,cy-y0])
        fields['roi']=roi
        if min(h,w)<64:
            return done('ROI_TOO_SMALL')
        cells=[]
        for yy in range(0,h,cfg.grid_cell_px):
            for xx in range(0,w,cfg.grid_cell_px):
                tile=prev[yy:yy+cfg.grid_cell_px,xx:xx+cfg.grid_cell_px]
                pts=cv2.goodFeaturesToTrack(tile,cfg.corners_per_cell,.01,5,blockSize=5)
                if pts is not None:
                    pts[:,:,0]+=xx;pts[:,:,1]+=yy;cells.append(pts)
        points=np.concatenate(cells) if cells else np.empty((0,1,2),np.float32)
        # Evenly subsample the grid order rather than retaining only top-left cells.
        if len(points)>cfg.max_points:
            points=points[np.linspace(0,len(points)-1,cfg.max_points).astype(int)]
        fields['detected_points']=len(points)
        if len(points)<cfg.min_background_inliers:
            return done('TOO_FEW_FEATURES')
        nxt,status,_=cv2.calcOpticalFlowPyrLK(prev,cur,points,None,winSize=(21,21),maxLevel=3)
        if nxt is None or status is None:
            return done('FORWARD_FLOW_FAILED')
        back,status_back,_=cv2.calcOpticalFlowPyrLK(cur,prev,nxt,None,winSize=(21,21),maxLevel=3)
        if back is None or status_back is None:
            return done('BACKWARD_FLOW_FAILED')
        q_all=nxt.reshape(-1,2)
        good=((status.ravel()>0)&(status_back.ravel()>0)
              &(np.linalg.norm(points-back,axis=2).ravel()<=cfg.fb_max_error_px)
              &np.isfinite(q_all).all(axis=1)&(q_all[:,0]>=0)&(q_all[:,0]<w)&(q_all[:,1]>=0)&(q_all[:,1]<h))
        p=points.reshape(-1,2)[good];q=q_all[good];fields['matched_points']=len(p)
        background=((np.linalg.norm(p-anchor,axis=1)>cfg.target_exclusion_radius_px)
                    &(np.linalg.norm(q-anchor,axis=1)>cfg.target_exclusion_radius_px))
        if background.sum()<cfg.min_background_inliers:
            return done('TOO_FEW_BACKGROUND_POINTS')
        matrix,inliers=cv2.estimateAffinePartial2D(p[background],q[background],method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_error_px,maxIters=700,confidence=.99,refineIters=10)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return done('BACKGROUND_MODEL_FAILED')
        inliers=inliers.ravel()>0;support=p[background][inliers]
        count=len(support);fraction=float(inliers.mean())
        coverage=float(cv2.contourArea(cv2.convexHull(support.astype(np.float32)))/(w*h)) if count>=3 else 0.
        occupied=len({(int(x//cfg.grid_cell_px),int(y//cfg.grid_cell_px)) for x,y in support})
        fields.update(background_inliers=count,inlier_fraction=fraction,spatial_coverage=coverage,occupied_cells=occupied)
        if count<cfg.min_background_inliers or fraction<cfg.min_inlier_fraction:
            return done('WEAK_BACKGROUND_CONSENSUS')
        if coverage<cfg.min_spatial_coverage or occupied<cfg.min_occupied_cells:
            return done('BACKGROUND_COVERAGE_TOO_SMALL')
        displacement=matrix[:,:2]@anchor+matrix[:,2]-anchor
        scale=float(np.hypot(matrix[0,0],matrix[1,0]))
        if not .85<=scale<=1.15 or np.linalg.norm(displacement)>cfg.max_background_displacement_px:
            return done('BACKGROUND_TRANSFORM_OUT_OF_RANGE')
        residual_vectors=q-(p@matrix[:,:2].T+matrix[:,2])
        residual=np.linalg.norm(residual_vectors,axis=1)
        bg_res=residual[background][inliers];median=float(np.median(bg_res))
        mad=float(np.median(abs(bg_res-median)))
        threshold=max(cfg.min_relative_shift_px,median+4*1.4826*mad)
        if median>cfg.ransac_error_px*.6:
            return done('BACKGROUND_RESIDUAL_TOO_LARGE',background_residual_px=median)
        anomalous=residual>threshold
        proposals=_proposals(q[anomalous],residual_vectors[anomalous],roi,dt_s,expected_area,cfg)
        if cfg.region_refinement_enabled:
            region_started=perf_counter()
            regions,photo_threshold,region_count=registered_regions(prev,cur,matrix,anchor,cfg.target_exclusion_radius_px,expected_area)
            proposals=_region_proposals(proposals,regions,q[anomalous],residual_vectors[anomalous],roi,dt_s,expected_area,cfg)
            fields.update(photometric_threshold=photo_threshold,region_components=region_count,
                          region_compute_ms=(perf_counter()-region_started)*1000)
        fields.update(background_residual_px=median,anomaly_threshold_px=threshold,
            background_displacement=tuple(map(float,displacement)),transform=tuple(tuple(map(float,row)) for row in matrix),
            anomalous_points=int(anomalous.sum()),proposals=proposals)
        return done('UNCONFIRMED_MOTION_PROPOSALS' if proposals else 'NO_COHERENT_RELATIVE_MOTION',True)

    def observe(self, frame, *, frame_index, timestamp_s, center, expected_area=None):
        started=perf_counter();cfg=self.config
        def result(reason,pairs=()):
            return MotionObservation(frame_index,reason,tuple(pairs),(perf_counter()-started)*1000)
        if not cfg.enabled:
            return result('DISABLED')
        if not np.isfinite(timestamp_s):
            return result('INVALID_TIMESTAMP')
        if self.history and (frame_index<=self.history[-1][0] or timestamp_s<=self.history[-1][1]):
            return result('NON_MONOTONIC_FRAME_OR_TIME')
        gray=_gray(frame).copy()
        if self.history and gray.shape!=self.history[-1][2].shape:
            self.reset()
        while self.history and timestamp_s-self.history[0][1]>cfg.max_pair_dt_s:
            self.history.popleft()
        available=[entry for entry in self.history if timestamp_s-entry[1]>=cfg.min_pair_dt_s]
        pairs=[]
        if available:
            chosen=[available[-1]]
            if cfg.max_pairs_per_frame>1:
                longer=min(available,key=lambda e:abs(timestamp_s-e[1]-cfg.preferred_pair_dt_s))
                if longer[0]!=chosen[0][0]:chosen.append(longer)
            for reference_index,time,previous in chosen:
                pair=self.analyse_pair(previous,gray,reference_frame=reference_index,frame_index=frame_index,
                    dt_s=timestamp_s-time,center=center,expected_area=expected_area)
                pairs.append(pair)
                # The short interval is sufficient when it already yields proposals.
                if pair.background_valid and any(p.flow_supported for p in pair.proposals):break
        self.history.append((frame_index,float(timestamp_s),gray))
        return result('SHADOW_ONLY' if pairs else 'WAITING_FOR_HISTORY',pairs)
