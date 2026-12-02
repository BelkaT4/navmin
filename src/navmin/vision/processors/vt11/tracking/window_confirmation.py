"""Causal image confirmation for reconstructed windows; never predicts a hit.

Recent accepted observations allow hovering. Unanchored windows require three
image hits, or two plus independently registered relative-motion evidence.
Missing motion is neutral; missing source time cannot confirm a window.
The optional handoff mode keeps normal observations as anchors without counting
them as window hits, so entering the window channel needs its own image pair.
"""
from collections import deque
from dataclasses import asdict,dataclass
from math import hypot,isfinite,sqrt
import cv2
import numpy as np
from navmin.vision.processors.vt11.tracking.relative_motion import RelativeMotionConfig,RelativeMotionObserver


@dataclass(frozen=True)
class WindowConfirmationDecision:
    confirmed: bool
    reason: str
    image_hits: int = 0
    required_hits: int = 3
    recent_accepted_anchor: bool = False
    background_valid: bool = False
    background_reason: str = 'NOT_EVALUATED'
    relative_motion_supported: bool = False
    motion_reference_frame: int | None = None
    motion_distance_px: float | None = None
    compute_ms: float = 0.


class WindowConfirmation:
    def __init__(self,max_gap_frames=3,*,require_window_pair=False):
        # Keep genuine evidence across the tracker's existing miss allowance.
        # The physical-time cap remains independent of this frame allowance.
        self.max_gap_frames=max(1,min(6,int(max_gap_frames)))
        self.require_window_pair=bool(require_window_pair)
        self.images=deque(maxlen=8);self.hits=deque(maxlen=4)
        self.last_frame=None;self.last_time=None;self.current=None
        self.anchor=None;self.last_decision=None;self._assessed_frame=None
        self._motion=None;self._motion_key=None
        self.engine=RelativeMotionObserver(RelativeMotionConfig(enabled=True,max_points=240,max_pairs_per_frame=1))

    def reset(self):
        self.images.clear();self.hits.clear();self.anchor=None
        self.last_frame=None;self.last_time=None;self.current=None
        self.last_decision=None;self._assessed_frame=None;self._motion=None;self._motion_key=None

    def begin_frame(self,frame,frame_index,timestamp_s):
        """Called once before detection, including frames without proposals."""
        if self.last_frame==frame_index:return
        if timestamp_s is None or not isfinite(timestamp_s):
            self.reset();self.last_frame=frame_index;return
        if self.last_frame is not None and (frame_index<self.last_frame or
                self.last_time is not None and timestamp_s<=self.last_time):self.reset()
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
        if self.current is not None and self.current[2].shape!=gray.shape:self.reset()
        while self.images and timestamp_s-self.images[0][1]>.45:self.images.popleft()
        self.last_frame=frame_index;self.last_time=float(timestamp_s)
        self.current=(frame_index,float(timestamp_s),gray.copy())
        self.images.append(self.current);self._assessed_frame=None;self.last_decision=None
        self._motion=None;self._motion_key=None
        self.hits=deque((h for h in self.hits if frame_index-h[0]<=self.max_gap_frames and timestamp_s-h[1]<=.45),maxlen=4)

    @staticmethod
    def _near(a,b,expected_area):
        return hypot(a[0]-b[0],a[1]-b[1])<=max(12.,min(70.,1.5*sqrt(expected_area)))

    def accept(self,candidate,*,trusted_normal=False):
        """Commit only after the tracker actually accepts a current observation."""
        if self.current is None:return
        index,time,_=self.current
        if candidate.detection_channel=='NORMAL' and trusted_normal:
            self.hits=deque([h for h in self.hits if h[0]!=index],maxlen=4)
            # A trusted normal measurement remains an anchor. In the handoff
            # experiment it cannot stand in for a second window observation.
            if not self.require_window_pair:self.hits.append((index,time,tuple(candidate.center)))
            self.anchor=(index,time,tuple(candidate.center))
        elif (candidate.detection_channel=='WINDOW_RECONSTRUCTION' and self.last_decision is not None
                and self.last_decision.confirmed):
            self.anchor=(index,time,tuple(candidate.center))

    def _motion_evidence(self,candidate,expected_area):
        if self.current is None:return dict(background_reason='SOURCE_TIME_UNAVAILABLE')
        index,time,image=self.current
        available=[h for h in self.images if .025<=time-h[1]<=.45 and h[0]<index]
        if not available:return dict(background_reason='WAITING_FOR_IMAGE_HISTORY')
        old=min(available,key=lambda h:abs(time-h[1]-.20))
        key=(index,old[0],tuple(candidate.center),float(expected_area))
        if self._motion_key!=key:
            try:
                self._motion=self.engine.analyse_pair(old[2],image,reference_frame=old[0],frame_index=index,
                    dt_s=time-old[1],center=candidate.center,expected_area=expected_area)
            except cv2.error:
                self._motion=None
            self._motion_key=key
        pair=self._motion
        if pair is None:return dict(background_reason='REGISTRATION_ERROR')
        near=[hypot(p.center[0]-candidate.center_x,p.center[1]-candidate.center_y)
            for p in pair.proposals if p.flow_supported and p.support_points>=3]
        distance=min(near) if near else None
        return dict(background_valid=pair.background_valid,background_reason=pair.reason,
            relative_motion_supported=bool(pair.background_valid and distance is not None and distance<=max(15.,sqrt(expected_area))),
            motion_reference_frame=pair.reference_frame,motion_distance_px=distance,compute_ms=pair.compute_ms)

    def image_sequence_pending(self,candidate,expected_area):
        """Inspect image persistence without adding a hit or running registration.

        Independent motion can still confirm earlier. This is a conservative
        trigger for a separate maneuver search, never an acceptance decision.
        """
        if not self.require_window_pair or self.current is None:return False
        index,time,_=self.current;center=tuple(candidate.center)
        indices={h[0] for h in self.hits if self._near(h[2],center,expected_area)}
        anchored=bool(self.anchor and 0<index-self.anchor[0]<=self.max_gap_frames
            and 0<time-self.anchor[1]<=.45 and self._near(self.anchor[2],center,expected_area))
        return len(indices|{index})<(2 if anchored else 3)

    def assess(self,candidate,expected_area,*,eligible):
        if self._assessed_frame==self.last_frame and self.last_decision is not None:return self.last_decision
        self._assessed_frame=self.last_frame
        if self.current is None:
            decision=WindowConfirmationDecision(False,'WINDOW_SOURCE_TIME_UNAVAILABLE')
        elif not eligible:
            decision=WindowConfirmationDecision(False,'WINDOW_IMAGE_GATES_FAILED')
        else:
            index,time,_=self.current;center=tuple(candidate.center)
            # Discard incompatible branches rather than pooling distinct rivals.
            self.hits=deque((h for h in self.hits if self._near(h[2],center,expected_area)),maxlen=4)
            if not any(h[0]==index for h in self.hits):self.hits.append((index,time,center))
            anchored=bool(self.anchor and 0<index-self.anchor[0]<=self.max_gap_frames and 0<time-self.anchor[1]<=.45
                and self._near(self.anchor[2],center,expected_area))
            motion=self._motion_evidence(candidate,expected_area)
            needed=2 if anchored or motion.get('relative_motion_supported',False) else 3
            confirmed=len(self.hits)>=needed
            reason=('WINDOW_CONFIRMED_MOTION' if motion.get('relative_motion_supported',False)
                else 'WINDOW_CONFIRMED_IMAGE_PERSISTENCE') if confirmed else 'WINDOW_CONFIRMATION_PENDING'
            decision=WindowConfirmationDecision(confirmed,reason,len(self.hits),needed,anchored,**motion)
        self.last_decision=decision;return decision

    def trace(self):
        return None if self.last_decision is None else asdict(self.last_decision)
