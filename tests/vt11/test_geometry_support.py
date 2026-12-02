from dataclasses import replace,asdict
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import RoiRect
from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate
from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
from navmin.vision.processors.vt11.tracking.tracker import _rank_candidates,TrackingConfig
from navmin.vision.processors.vt11.tracking.viewpoint_windows import viewpoint_hypotheses
from navmin.vision.processors.vt11.thermal.processing import ThermalProfile


def scene():
    image=np.full((140,180,3),170,np.uint8)
    cv2.rectangle(image,(78,63),(105,78),(30,30,30),-1)
    cv2.line(image,(60,67),(121,73),(55,55,55),3)
    cv2.rectangle(image,(86,65),(91,68),(65,95,120),-1)
    return image


def ready():
    image=scene();candidate=Candidate(1,RoiRect(58,58,66,25),91,70,500,20,80,0,1,1,1)
    bank=ReferenceBank(descriptors=[descriptor_from_candidate(image,candidate)])
    gray=cv2.cvtColor(image[58:83,58:124],cv2.COLOR_BGR2GRAY).astype(np.float32)
    model=SimpleNamespace(template=(gray-gray.mean())/(gray.std()+8),extent=(66,25),offset=(0.,0.))
    seed=dict(center=(91.,70.),bbox=(75,60,35,20),area=150,support_points=0,source='REGISTERED_DIFFERENCE')
    return image,candidate,bank,model,seed


def test_new_flag_is_internal_opt_in_and_metadata_defaults_are_empty():
    assert not CandidateDetectorConfig().visible_geometry_support_enabled
    assert config_from_dict({'visible_geometry_support_enabled':True}).visible_geometry_support_enabled
    _,candidate,_,_,_=ready()
    assert candidate.window_geometry_ratio is None and candidate.registered_support_pixels==0


def test_registered_support_can_localize_without_inventing_contrast_pixels():
    image,_,_,model,seed=ready();gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);response=np.zeros_like(gray,np.float32)
    old,_=viewpoint_hypotheses(model,gray,response,5,[seed],model.extent,1.,500,(50,2250))
    new,_=viewpoint_hypotheses(model,gray,response,5,[seed],model.extent,1.,500,(50,2250),support_geometry=True)
    assert not old and new
    assert all(p['area']==0 and p['registered_support_pixels']==150 for p in new)
    assert all(.4<=p['window_geometry_ratio']<=2.5 for p in new)
    assert all(np.isfinite(p['mean_response']) and p['mean_response']==0 for p in new)


@pytest.mark.parametrize('points,pixels',[(0,0),(1,4),(2,20)])
def test_inadequate_registered_support_cannot_bypass_area_gate(points,pixels):
    image,_,_,model,seed=ready();seed.update(area=pixels,support_points=points)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    result,_=viewpoint_hypotheses(model,gray,np.zeros_like(gray,np.float32),5,[seed],model.extent,1.,500,(50,2250),support_geometry=True)
    assert not result


def test_contrast_component_cannot_claim_registered_measurement_mode():
    image,_,_,model,seed=ready();seed['source']='NORMAL'
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    result,_=viewpoint_hypotheses(model,gray,np.zeros_like(gray,np.float32),5,[seed],model.extent,1.,500,(50,2250),support_geometry=True)
    assert not result


def rank(candidate,profile=None):
    image,_,bank,_,_=ready()
    return _rank_candidates(image,[candidate],bank,(91.,70.),cfg=TrackingConfig(),identity_weights=None,
        expected_area_px=500,thermal_profile=profile,frame_index=10)[0]


def test_window_geometry_is_scored_separately_from_unchanged_pixel_area():
    _,candidate,_,_,_=ready()
    measured=replace(candidate,area_px=0,detection_channel='WINDOW_RECONSTRUCTION')
    supported=replace(measured,window_geometry_ratio=1.,registered_support_pixels=150)
    old=rank(measured);new=rank(supported)
    assert new.candidate.area_px==old.candidate.area_px==0
    assert new.descriptor.size_px==old.descriptor.size_px==1
    assert new.size_score==1 and old.size_score<.001
    for name,value in asdict(new.similarity).items():assert value==pytest.approx(getattr(old.similarity,name),abs=1e-6)


@pytest.mark.parametrize('ratio,pixels,channel',[(None,100,'WINDOW_RECONSTRUCTION'),(float('nan'),100,'WINDOW_RECONSTRUCTION'),
    (10.,100,'WINDOW_RECONSTRUCTION'),(1.,0,'WINDOW_RECONSTRUCTION'),(1.,100,'NORMAL')])
def test_missing_invalid_or_wrong_channel_geometry_is_ignored(ratio,pixels,channel):
    _,candidate,_,_,_=ready()
    result=rank(replace(candidate,area_px=0,detection_channel=channel,window_geometry_ratio=ratio,registered_support_pixels=pixels))
    assert result.size_score<.001
