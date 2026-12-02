"""Diagnostic continuity of ONE appearance-verified hypothesis, never control.

WAITING is a prediction, not an observed target. Return needs two fresh image
observations, including appearance/context checks; timestamps are source times.
"""
from dataclasses import dataclass
from math import hypot, log
import numpy as np
from navmin.vision.processors.vt11.tracking.motion_temporal import MotionTemporalSupport


@dataclass(frozen=True)
class ContinuityConfig:
    max_missing_s: float = .6
    pending_max_gap_s: float = .2
    evidence_span_s: float = .05
    radius_px: float = 35
    max_radius_px: float = 60
    radius_growth_px_s: float = 40
    max_relative_speed_px_s: float = 800


@dataclass(frozen=True)
class ContinuityDecision:
    frame: int
    state: str
    hypothesis_id: int | None
    observed_center: tuple | None = None
    predicted_center: tuple | None = None
    missing_s: float | None = None
    evidence_hits: int = 0
    continuity_supported: bool = False
    linked_return: bool = False
    reason: str = ''
    confirmed: bool = False


class MotionContinuity:
    def __init__(self,config=None,appearance_config=None):
        from navmin.vision.processors.vt11.tracking.motion_appearance import MotionAppearanceConfig
        self.config=config or ContinuityConfig()
        self.appearance_config=appearance_config or MotionAppearanceConfig()
        c=self.config
        if not (0<c.evidence_span_s<=c.pending_max_gap_s<=c.max_missing_s<=1
                and 0<c.radius_px<=c.max_radius_px<=100 and c.radius_growth_px_s>=0
                and c.max_relative_speed_px_s>0):raise ValueError('Invalid continuity configuration')
        self.next_id=1;self.reset()

    def reset(self):
        self.active_id=None;self.last_frame=None;self.last_time=None;self.last_evidence=None
        self.area=None;self.velocity=np.zeros(2);self.cache={};self.pending=None

    def _strong(self,d):
        c=self.appearance_config
        return (d.target_score>=c.min_score and d.background_samples>=c.min_background_samples
                and d.background_margin is not None and d.background_margin>=c.min_background_margin
                and d.competitor_gap>=c.min_competitor_gap
                and d.reason in ('SHADOW_APPEARANCE_COMPATIBLE','MOTION_NOT_TEMPORALLY_SUPPORTED'))

    def _prediction(self,observation,time):
        options=[]
        for pair in observation.pairs:
            if not pair.background_valid or pair.transform is None or pair.roi is None:continue
            prior=self.cache.get(pair.reference_frame)
            if prior is None:continue
            old_time,position,velocity=prior;dt=time-old_time
            if not 0<dt<=.45 or abs(dt-pair.dt_s)>1e-5:continue
            matrix=MotionTemporalSupport._global_matrix(pair)
            if matrix.shape!=(2,3) or not np.isfinite(matrix).all():continue
            rotated=matrix[:,:2]@velocity
            options.append((old_time,matrix[:,:2]@position+matrix[:,2]+rotated*dt,rotated))
        if not options:return None
        _,position,velocity=max(options,key=lambda x:x[0])
        return position,velocity

    def _seed_velocity(self,observation,center):
        options=[]
        for pair in observation.pairs:
            if not pair.background_valid or not 0<pair.dt_s<=.45:continue
            for proposal in getattr(pair,'proposals',()):
                value=lambda name:proposal.get(name) if isinstance(proposal,dict) else getattr(proposal,name,None)
                displacement=value('relative_displacement')
                if not value('flow_supported') or displacement is None or (value('coherence') or 0)<.5:continue
                velocity=np.asarray(displacement,dtype=float)/pair.dt_s
                distance=float(np.linalg.norm(np.asarray(value('center'))-center))
                if (velocity.shape==(2,) and np.isfinite(velocity).all() and distance<=25
                        and np.linalg.norm(velocity)<=self.config.max_relative_speed_px_s):
                    options.append((distance,velocity))
        return min(options,key=lambda p:p[0])[1] if options else np.zeros(2)

    def _advance_pending(self,candidate,time,kind):
        p=self.pending;c=self.config;center=np.asarray(candidate.center,dtype=float)
        if (p is None or p['kind']!=kind or time-p['last']>c.pending_max_gap_s):
            p=dict(kind=kind,first=time,last=time,center=center,hits=1)
        else:
            p.update(last=time,center=center,hits=p['hits']+1)
        self.pending=p
        return p['hits']>=2 and time-p['first']>=c.evidence_span_s

    def update(self,observation,time,decisions):
        frame=observation.frame_index;c=self.config
        def result(state,**kwargs):
            return ContinuityDecision(frame,state,self.active_id,**kwargs)
        if time is None or not np.isfinite(time):
            self.reset();return result('INVALID_TIME',reason='SOURCE_TIMESTAMP_MISSING_OR_INVALID')
        if self.last_frame is not None and (frame<=self.last_frame or time<=self.last_time):
            return result('NON_MONOTONIC',reason='IGNORED_WITHOUT_STATE_CHANGE')
        previous_time=self.last_time
        prediction=self._prediction(observation,time)
        self.last_frame=frame;self.last_time=float(time)
        self.cache={i:p for i,p in self.cache.items() if time-p[0]<=c.max_missing_s}
        expired=self.active_id is not None and time-self.last_evidence>c.max_missing_s
        if expired:
            self.active_id=None;self.pending=None;self.cache={};self.area=None;self.velocity=np.zeros(2)
            prediction=None
        strong=[d for d in decisions if self._strong(d)]
        # Initial identity must originate from the strict motion+appearance channel.
        if self.active_id is None:
            strict=[d for d in strong if d.compatible and d.temporally_supported]
            if len(strict)!=1:
                self.pending=None;self.cache={}
                return result('EXPIRED' if expired else 'IDLE',reason='NO_UNIQUE_STRICT_SEED')
            d=strict[0];center=np.asarray(d.center,dtype=float)
            if self.pending is not None and (prediction is None or np.linalg.norm(center-prediction[0])>c.radius_px):
                self.pending=None
            self.velocity=self._seed_velocity(observation,center)
            ready=self._advance_pending(d,time,'SEED')
            self.cache[frame]=(time,center,self.velocity.copy())
            if not ready:return result('SEEDING',observed_center=d.center,evidence_hits=self.pending['hits'],reason='NEEDS_REPEATED_STRICT_EVIDENCE')
            self.active_id=self.next_id;self.next_id+=1;self.last_evidence=time
            self.area=d.bbox[2]*d.bbox[3];self.pending=None
            return result('OBSERVED',observed_center=d.center,evidence_hits=2,continuity_supported=True,missing_s=0.,reason='STRICT_SEED_ESTABLISHED')
        missing=time-self.last_evidence
        if prediction is None:
            self.pending=None
            return result('WAITING_NO_REGISTRATION',missing_s=missing,reason='NO_REGISTERED_PATH_FROM_CACHED_POSITION')
        position,velocity=prediction;self.velocity=velocity
        self.cache[frame]=(time,position.copy(),velocity.copy())
        radius=min(c.max_radius_px,c.radius_px+c.radius_growth_px_s*missing)
        near=[d for d in strong if hypot(d.center[0]-position[0],d.center[1]-position[1])<=radius
              and abs(log(max(1,d.bbox[2]*d.bbox[3])/max(1,self.area)))<=.9]
        ambiguous=any(d.target_score>=self.appearance_config.min_score
            and d.background_margin is not None and d.background_margin>=self.appearance_config.min_background_margin
            and d.competitor_gap<self.appearance_config.min_competitor_gap
            and hypot(d.center[0]-position[0],d.center[1]-position[1])<=radius for d in decisions)
        if len(near)>1 or ambiguous:
            self.pending=None
            return result('AMBIGUOUS',predicted_center=tuple(position),missing_s=missing,reason='COMPETING_APPEARANCE_HYPOTHESES')
        if not near:
            self.pending=None
            return result('WAITING',predicted_center=tuple(position),missing_s=missing,
                reason='OTHER_OBJECT_OUTSIDE_ASSOCIATION_GATE' if strong else 'NO_FRESH_MATCHING_EVIDENCE')
        d=near[0]
        consecutive=self.last_evidence==previous_time
        ready=consecutive or self._advance_pending(d,time,'RETURN')
        if not ready:
            return result('RECHECK',observed_center=d.center,predicted_center=tuple(position),missing_s=missing,
                evidence_hits=self.pending['hits'],reason='RETURN_NEEDS_REPEATED_APPEARANCE_AND_MOTION')
        center=np.asarray(d.center,dtype=float)
        delta=(center-position)/max(.01,time-previous_time)
        velocity=velocity+.5*delta
        speed=float(np.linalg.norm(velocity))
        if speed>c.max_relative_speed_px_s:velocity*=c.max_relative_speed_px_s/speed
        self.velocity=velocity;self.cache[frame]=(time,center,velocity.copy())
        self.last_evidence=time;self.area=d.bbox[2]*d.bbox[3];self.pending=None
        return result('OBSERVED' if consecutive else 'REOBSERVED',observed_center=d.center,
            predicted_center=tuple(position),missing_s=0.,evidence_hits=2,continuity_supported=True,
            linked_return=not consecutive,reason='FRESH_IMAGE_EVIDENCE_MATCHED_EXISTING_HYPOTHESIS')
