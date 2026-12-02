"""Full-window hypotheses supported by compact seeds and trusted image geometry.

The template localizes only. All proposals still require the normal identity
and temporal gates. Reconstructed windows can never update this template.
"""
from math import exp,hypot,sqrt
import cv2
import numpy as np
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,_local_contrast_response,_robust_threshold,_component_spread
from navmin.vision.processors.vt11.acquisition.roi import RoiRect,make_operator_selection
from navmin.vision.processors.vt11.acquisition.contrast_split import _iou


class WindowReconstructor:
    def __init__(self,bank):
        self.template=None;self.extent=None;self.offset=(0.,0.);self.source_frame=None
        self.area_reference=None;self.update_count=0;self.last_trace=None;self.first_proposal_frame=None
        self.confirmation=None
        self.first_viewpoint_proposal_frame=None
        self.first_registered_seed_proposal_frame=None
        self.first_geometry_support_proposal_frame=None
        self.first_grouped_frame=None
        self.first_foreground_frame=None
        if bank.descriptors:
            ref=bank.descriptors[-1]
            self.template=np.array(ref.appearance,dtype=np.float32,copy=True)
            self.template.setflags(write=False)
            self.extent=(ref.bbox[2],ref.bbox[3]);self.area_reference=float(ref.size_px)

    def update_trusted(self,frame,candidate,frame_index,expected_area,*,trusted):
        if not trusted or candidate.detection_channel!='NORMAL' or candidate.separated_from_line:return False
        b=candidate.bbox
        if b.x<0 or b.y<0 or b.x2>frame.shape[1] or b.y2>frame.shape[0] or min(b.width,b.height)<5:return False
        patch=cv2.cvtColor(frame[b.y:b.y2,b.x:b.x2],cv2.COLOR_BGR2GRAY).astype(np.float32)
        if patch.std()<3:return False
        self.template=(patch-patch.mean())/(patch.std()+8.)
        self.template.setflags(write=False)
        self.extent=(b.width,b.height);self.area_reference=float(expected_area)
        self.offset=(candidate.center_x-(b.x+b.width/2),candidate.center_y-(b.y+b.height/2))
        self.source_frame=int(frame_index);self.update_count+=1;return True

    def clone(self):
        import copy
        result=copy.copy(self)
        if self.template is not None:
            result.template=self.template.copy();result.template.setflags(write=False)
        if self.confirmation is not None:result.confirmation=copy.deepcopy(self.confirmation)
        result.last_trace=None;return result

    def _seeds(self,response,threshold,selection,expected,extent,support_candidates):
        binary=(response>=threshold).astype(np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        _,labels,stats,_=cv2.connectedComponentsWithStats(binary)
        prior=np.array([selection.click_x-selection.roi.x,selection.click_y-selection.roi.y])
        linear=sqrt(expected);parents=[];seeds=[]
        for label in range(1,len(stats)):
            x,y,w,h,area=map(int,stats[label])
            if area<max(12,.05*expected):continue
            dx=max(x-prior[0],0,prior[0]-(x+w));dy=max(y-prior[1],0,prior[1]-(y+h))
            if hypot(dx,dy)<=min(70.,1.5*linear):parents.append((hypot(dx,dy),label))
        from navmin.vision.processors.vt11.acquisition.candidate_detector import _suppress_lines
        cleaned,restored,_=_suppress_lines(labels,stats,expected,recover_blurred_cores=True)
        _,clean_labels,clean_stats,clean_centers=cv2.connectedComponentsWithStats(cleaned)
        current_components=[]
        for k in range(1,len(clean_stats)):
            bx,by,bw,bh,area=map(int,clean_stats[k])
            cx,cy=clean_centers[k]
            current_components.append(Candidate(k,RoiRect(selection.roi.x+bx,selection.roi.y+by,bw,bh),
                selection.roi.x+float(cx),selection.roi.y+float(cy),area,0.,0.,0.,0.,0.,0.,1.,
                'LINE_RECOVERY' if np.any(restored[by:by+bh,bx:bx+bw][clean_labels[by:by+bh,bx:bx+bw]==k]) else 'NORMAL'))
        support_candidates=(*support_candidates,*current_components)
        kernels=sorted({max(3,min(15,int(round(f*linear))|1)) for f in (.12,.17,.22,.27,.32)})
        for _,label in sorted(parents)[:3]:
            x,y,w,h,_=map(int,stats[label]);parent=labels[y:y+h,x:x+w]==label
            for multiplier in (2.,3.,4.):
                previous=[]
                for opening in kernels:
                    mask=((response[y:y+h,x:x+w]>=threshold*multiplier)&parent).astype(np.uint8)
                    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
                    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(opening,opening)))
                    mask[~parent]=0
                    _,parts,child_stats,centers=cv2.connectedComponentsWithStats(mask)
                    current=[]
                    for k in range(1,len(child_stats)):
                        bx,by,bw,bh,area=map(int,child_stats[k]);box=(x+bx,y+by,bw,bh)
                        center=np.asarray(centers[k])+[x,y]
                        if not max(12,.05*expected)<=area<=1.5*expected:continue
                        if min(bw,bh)<3 or bw>1.2*extent[0] or bh>1.2*extent[1]:continue
                        if np.linalg.norm(center-prior)>min(70.,1.5*linear):continue
                        component=parts[by:by+bh,bx:bx+bw]==k
                        major,minor=_component_spread(component,area)
                        if major>=32*max(1e-6,minor):continue
                        child=dict(bbox=box,center=tuple(map(float,center)),area=area)
                        current.append(child)
                        if (any(_iou(old['bbox'],box)>=.5 and .5<=area/old['area']<=2
                                and np.linalg.norm(np.asarray(old['center'])-center)<=max(4,.15*linear) for old in previous)
                                and not any(_iou(box,old['bbox'])>.65 for old in seeds)):
                            seeds.append(child)
                    previous=current
        # Existing current-frame components are also legitimate localization seeds.
        # Their low identity score may be caused by cropping, so the full window is
        # verified separately. They never become trusted reference observations.
        for candidate in support_candidates:
            b=candidate.bbox
            if candidate.detection_channel not in ('NORMAL','LINE_RECOVERY','CONTRAST_SPLIT'):continue
            center=np.array(candidate.center)-[selection.roi.x,selection.roi.y]
            if (max(12,.05*expected)<=candidate.area_px<=1.5*expected and min(b.width,b.height)>=3
                    and b.width<=1.2*extent[0] and b.height<=1.2*extent[1]
                    and np.linalg.norm(center-prior)<=min(70.,1.5*linear)):
                box=(b.x-selection.roi.x,b.y-selection.roi.y,b.width,b.height)
                if not any(_iou(box,old['bbox'])>.65 for old in seeds):
                    seeds.append(dict(bbox=box,center=tuple(map(float,center)),area=candidate.area_px,source=candidate.detection_channel))
        seeds.sort(key=lambda s:np.linalg.norm(np.asarray(s['center'])-prior))
        return seeds[:3]

    def propose(self,frame,selection,expected_area,detector_config,*,support_candidates=()):
        self.last_trace=dict(frame=selection.frame_index,source_frame=self.source_frame,source_extent=self.extent,
            template_updates=self.update_count,seeds=[],windows=[],reason='NO_TRUSTED_TEMPLATE')
        if self.template is None or self.extent is None or expected_area<100:return ()
        if detector_config.method!='local_contrast_components':return ()
        roi=selection.roi;gray=cv2.cvtColor(frame[roi.y:roi.y2,roi.x:roi.x2],cv2.COLOR_BGR2GRAY)
        response=_local_contrast_response(gray,detector_config);threshold,_,_=_robust_threshold(response,detector_config)
        from navmin.vision.processors.vt11.acquisition.candidate_detector import _effective_area_limits
        lower,upper,_=_effective_area_limits(detector_config,expected_area)
        ratio=sqrt(expected_area/max(1,self.area_reference));extent=(self.extent[0]*ratio,self.extent[1]*ratio)
        # Segmentation needs enough surrounding roof/line context; the resulting
        # full window must still fit the ORIGINAL search ROI.
        context=make_operator_selection(selection.frame_index,(selection.click_x,selection.click_y),
            max(selection.roi_radius_px,round(2*max(extent))),frame.shape[1],frame.shape[0])
        cr=context.roi
        context_gray=cv2.cvtColor(frame[cr.y:cr.y2,cr.x:cr.x2],cv2.COLOR_BGR2GRAY)
        context_response=_local_contrast_response(context_gray,detector_config)
        context_threshold,_,_=_robust_threshold(context_response,detector_config)
        seeds=self._seeds(context_response,context_threshold,context,expected_area,extent,support_candidates)
        dx,dy=cr.x-roi.x,cr.y-roi.y
        for seed in seeds:
            sx,sy,sw,sh=seed['bbox'];seed['bbox']=(sx+dx,sy+dy,sw,sh)
            seed['center']=(seed['center'][0]+dx,seed['center'][1]+dy)
        self.last_trace['seed_context_roi']=(cr.x,cr.y,cr.width,cr.height)
        self.last_trace.update(seeds=seeds,reason='NO_STABLE_COMPACT_SEED' if not seeds else 'WINDOW_PROPOSALS')
        hypotheses=[]
        for seed in seeds:
            sx,sy=seed['center'];best=None
            for scale in (.9,1.,1.1):
                w=max(8,round(extent[0]*scale));h=max(8,round(extent[1]*scale))
                rx=max(8,round(.35*w));ry=max(6,round(.35*h))
                x0=max(0,round(sx-w/2)-rx);y0=max(0,round(sy-h/2)-ry)
                x1=min(roi.width,round(sx+w/2)+rx);y1=min(roi.height,round(sy+h/2)+ry)
                if x1-x0<w or y1-y0<h:continue
                template=cv2.resize(self.template,(w,h),interpolation=cv2.INTER_LINEAR)
                if template.std()<.03:continue
                match=cv2.matchTemplate(gray[y0:y1,x0:x1].astype(np.float32),template,cv2.TM_CCOEFF_NORMED)
                # Seed centre must be inside the central part of the proposed window.
                yy,xx=np.indices(match.shape);cx=xx+x0+w/2;cy=yy+y0+h/2
                valid=(abs(cx-sx)<=.4*w)&(abs(cy-sy)<=.4*h)
                match=np.where(valid&np.isfinite(match),match,-1.)
                _,score,_,location=cv2.minMaxLoc(match)
                if score<.5:continue
                x=x0+location[0];y=y0+location[1]
                if x<=1 or y<=1 or x+w>=roi.width-1 or y+h>=roi.height-1:continue
                support=response[y:y+h,x:x+w]>=threshold;area=int(support.sum())
                if not max(lower,.2*expected_area)<=area<=min(upper,2*expected_area):continue
                if best is None or score>best['ncc']:
                    best=dict(bbox=(x,y,w,h),ncc=float(score),area=area,scale=scale,
                        mean_response=float(response[y:y+h,x:x+w][support].mean()),peak_response=float(response[y:y+h,x:x+w].max()))
            if best is not None:
                if not any(_iou(best['bbox'],old['bbox'])>.85 for old in hypotheses):hypotheses.append(best)
                else:
                    i=next(i for i,old in enumerate(hypotheses) if _iou(best['bbox'],old['bbox'])>.85)
                    if best['ncc']>hypotheses[i]['ncc']:hypotheses[i]=best
        if not hypotheses and detector_config.visible_viewpoint_window_enabled:
            from navmin.vision.processors.vt11.tracking.viewpoint_windows import viewpoint_hypotheses
            hypotheses,attempts=viewpoint_hypotheses(self,gray,response,threshold,seeds,extent,ratio,expected_area,(lower,upper))
            self.last_trace['viewpoint_attempts']=attempts
            if hypotheses and self.first_viewpoint_proposal_frame is None:self.first_viewpoint_proposal_frame=selection.frame_index
        if not hypotheses and detector_config.visible_registered_seed_enabled and detector_config.visible_viewpoint_window_enabled:
            from navmin.vision.processors.vt11.tracking.registered_seeds import registered_seed_candidates
            from navmin.vision.processors.vt11.tracking.viewpoint_windows import viewpoint_hypotheses
            motion_seeds,motion_trace=registered_seed_candidates(self.confirmation,selection,expected_area)
            self.last_trace['registered_seeds']=motion_trace
            if motion_seeds:
                window_audit={}
                hypotheses,attempts=viewpoint_hypotheses(self,gray,response,threshold,motion_seeds,extent,ratio,expected_area,(lower,upper),audit=window_audit)
                motion_trace['window_audit']=window_audit
                if not hypotheses and detector_config.visible_geometry_support_enabled:
                    geometry_audit={}
                    hypotheses,attempts=viewpoint_hypotheses(self,gray,response,threshold,motion_seeds,extent,ratio,expected_area,
                        (lower,upper),audit=geometry_audit,support_geometry=True)
                    motion_trace['geometry_audit']=geometry_audit
                    if hypotheses and self.first_geometry_support_proposal_frame is None:self.first_geometry_support_proposal_frame=selection.frame_index
                self.last_trace['registered_seed_attempts']=attempts
                for p in hypotheses:p['seed_source']='REGISTERED_RESIDUAL'
                if hypotheses and self.first_registered_seed_proposal_frame is None:self.first_registered_seed_proposal_frame=selection.frame_index
        hypotheses.sort(key=lambda s:-s['ncc']);self.last_trace['windows']=hypotheses[:2]
        output=[]
        for i,p in enumerate(hypotheses[:2]):
            x,y,w,h=p['bbox'];offset=p.get('center_offset',(self.offset[0]*ratio*p['scale'],self.offset[1]*ratio*p['scale']))
            cx=roi.x+x+w/2+offset[0];cy=roi.y+y+h/2+offset[1]
            distance=hypot(cx-selection.click_x,cy-selection.click_y)
            spatial=exp(-distance**2/(2*detector_config.spatial_sigma_px**2))
            output.append(Candidate(i+100,RoiRect(roi.x+x,roi.y+y,w,h),cx,cy,p['area'],p['mean_response'],p['peak_response'],
                distance,spatial,p['ncc'],p['ncc'],1.,'WINDOW_RECONSTRUCTION',
                window_geometry_ratio=p.get('window_geometry_ratio'),registered_support_pixels=p.get('registered_support_pixels',0),
                registered_support_points=p.get('registered_support_points',0),
                window_group=None if p.get('support_group') is None else
                    (selection.frame_index,p['support_group'][0],roi.x+p['support_group'][1],roi.y+p['support_group'][2],*p['support_group'][3:])))
        if output and self.first_proposal_frame is None:self.first_proposal_frame=selection.frame_index
        return tuple(output)


def merge_reconstructed_scores(primary,reconstructed,expected_area):
    """Refine one uniquely contained partial view, preserving distinct rivals.

    A compact seed and its full crop are alternative descriptions of the same
    pixels. Two contained partials remain ambiguous; a NORMAL rival is retained.
    """
    kept=[];removed=set();trace=[]
    for window in reconstructed:
        b=window.candidate.bbox;matches=[]
        for i,old in enumerate(primary):
            if old.candidate.detection_channel not in ('LINE_RECOVERY','CONTRAST_SPLIT'):continue
            a=old.candidate.bbox
            overlap=max(0,min(a.x2,b.x2)-max(a.x,b.x))*max(0,min(a.y2,b.y2)-max(a.y,b.y))
            if (overlap>=.7*a.width*a.height
                    and hypot(old.candidate.center_x-window.candidate.center_x,old.candidate.center_y-window.candidate.center_y)<=.5*sqrt(expected_area)):
                matches.append(i)
        if len(matches)>1:
            trace.append(dict(reason='MULTIPLE_PARTIAL_RIVALS',window_id=window.candidate.candidate_id));continue
        if matches:
            old=primary[matches[0]]
            if window.similarity.total<old.similarity.total or window.total_score<old.total_score:
                trace.append(dict(reason='PARTIAL_HAS_STRONGER_EVIDENCE',window_id=window.candidate.candidate_id));continue
            removed.add(matches[0]);trace.append(dict(reason='REFINED_ONE_PARTIAL',partial_id=old.candidate.candidate_id,window_id=window.candidate.candidate_id))
        kept.append(window)
    return sorted([*(p for i,p in enumerate(primary) if i not in removed),*kept],key=lambda p:-p.total_score),trace
