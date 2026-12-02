"""Temporal support of motion hypotheses; never confirmation of target identity."""
from collections import deque
from dataclasses import dataclass
from math import hypot,log
import numpy as np


@dataclass(frozen=True)
class SupportedMotion:
    track_id: int
    center: tuple
    bbox: tuple
    hits: int
    temporally_supported: bool
    source: str
    confirmed: bool = False


class MotionTemporalSupport:
    def __init__(self):
        self.tracks=[]
        self.last_frame=None
        self.last_time=None
        self.next_id=1

    def reset(self):
        self.tracks=[];self.last_frame=None;self.last_time=None

    @staticmethod
    def _global_matrix(pair):
        matrix=np.asarray(pair.transform,dtype=float).copy()
        origin=np.asarray(pair.roi[:2],dtype=float)
        matrix[:,2]+=origin-matrix[:,:2]@origin
        return matrix

    def update(self,observation,timestamp_s):
        if timestamp_s is None or not np.isfinite(timestamp_s):
            self.reset();return ()
        if self.last_frame is not None and (observation.frame_index<=self.last_frame or timestamp_s<=self.last_time):
            return ()
        valid=[p for p in observation.pairs if p.background_valid and p.transform is not None]
        adjacent=next((p for p in valid if p.reference_frame==self.last_frame),None)
        # No trustworthy transform from the last frame => no inherited evidence.
        if self.last_frame is not None and (adjacent is None or timestamp_s-self.last_time>.45):
            self.tracks=[]
        dt=0 if self.last_time is None else timestamp_s-self.last_time
        matrix=None if adjacent is None else self._global_matrix(adjacent)
        for track in self.tracks:
            if matrix is not None:
                track['velocity']=matrix[:,:2]@track['velocity']
                track['position']=matrix[:,:2]@track['position']+matrix[:,2]+track['velocity']*dt
            track['window'].append(False)
        proposals=[]
        # One observation per source frame: duplicate lags never add extra hits.
        for pair in sorted(valid,key=lambda p:p.dt_s):
            for proposal in pair.proposals:
                if not any(hypot(proposal.center[0]-q.center[0],proposal.center[1]-q.center[1])<18 for q in proposals):
                    proposals.append(proposal)
        assignments=[];ambiguous=set()
        for j,proposal in enumerate(proposals):
            options=[]
            for i,track in enumerate(self.tracks):
                distance=float(np.linalg.norm(np.asarray(proposal.center)-track['position']))
                area=proposal.bbox[2]*proposal.bbox[3]
                if distance<=35 and abs(log(max(1,area)/max(1,track['area'])))<=.9 and timestamp_s-track['last_hit']<=.3:
                    options.append((distance,i))
            options.sort()
            if len(options)>1 and options[1][0]-options[0][0]<6:
                ambiguous.add(j)
            elif options:
                assignments.append((options[0][0],options[0][1],j))
        # Also reject two equally plausible proposals for one existing track.
        for _,i,j in assignments:
            rivals=[x for x in assignments if x[1]==i]
            if len(rivals)>1:
                rivals.sort()
                if rivals[1][0]-rivals[0][0]<6:
                    ambiguous.update(x[2] for x in rivals)
        used_tracks=set();matches={}
        for _,i,j in sorted(assignments):
            if j not in ambiguous and i not in used_tracks and j not in matches:
                matches[j]=i;used_tracks.add(i)
        output=[]
        for j,proposal in enumerate(proposals):
            if j in matches:
                track=self.tracks[matches[j]]
                if proposal.flow_supported and proposal.relative_displacement is not None:
                    velocity=np.asarray(proposal.relative_displacement)/max(.001,next(p.dt_s for p in valid if proposal in p.proposals))
                else:
                    velocity=track['velocity']
                track['velocity']=.5*track['velocity']+.5*velocity
                track['position']=np.asarray(proposal.center,dtype=float)
                track['last_hit']=timestamp_s;track['area']=proposal.bbox[2]*proposal.bbox[3]
                track['window'][-1]=True
            else:
                track=dict(id=self.next_id,position=np.asarray(proposal.center,dtype=float),velocity=np.zeros(2),
                    area=proposal.bbox[2]*proposal.bbox[3],last_hit=timestamp_s,first_hit=timestamp_s,window=deque([True],maxlen=4))
                self.next_id+=1;self.tracks.append(track)
            hits=sum(track['window'])
            supported=bool(j not in ambiguous and hits>=3 and timestamp_s-track['first_hit']>=.10)
            output.append(SupportedMotion(track['id'],proposal.center,proposal.bbox,hits,supported,proposal.source))
        self.tracks=[t for t in self.tracks if timestamp_s-t['last_hit']<=.3]
        self.last_frame=observation.frame_index;self.last_time=float(timestamp_s)
        return tuple(output)
