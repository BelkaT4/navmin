import copy
import json
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import CandidateDetectorConfig,detect_local_candidates,config_from_dict
from navmin.vision.processors.vt11.acquisition.contrast_split import split_oversized_components
from navmin.vision.processors.vt11.acquisition.roi import make_operator_selection


def problem(body_value=30,body_box=(80,50,35,18)):
    response=np.zeros((120,200),np.float32)
    response[:,130:]=6
    x,y,w,h=body_box;response[y:y+h,x:x+w]=body_value
    response[58:61,x+w:131]=6
    _,labels,stats,_=cv2.connectedComponentsWithStats((response>=5).astype(np.uint8))
    selection=make_operator_selection(1,(97,60),100,200,120)
    return response,labels,stats,selection


def split(data,expected=1500):
    response,labels,stats,selection=data
    return split_oversized_components(response,labels,stats,5,selection,expected,(180,6750))


def test_oversized_bridge_is_split_without_accepting_entire_background():
    data=problem();result=split(data)
    assert len(result)==1
    child=result[0]
    assert child['area']<1500 and np.linalg.norm(np.asarray(child['center'])-[97,60])<5
    assert child['bbox'][0]+child['bbox'][2]<130


def test_low_contrast_connected_mass_does_not_become_a_crop_at_prediction():
    assert not split(problem(body_value=6))


def test_wire_and_roi_clipped_children_are_rejected():
    assert not split(problem(body_box=(65,58,60,3)))
    data=problem(body_box=(0,50,110,18));assert not split(data)


def test_initial_acquire_and_unknown_size_do_not_enable_split():
    assert not split(problem(),expected=None)
    frame=np.zeros((120,200,3),np.uint8);response,_,_,selection=problem()
    config=replace(CandidateDetectorConfig(),visible_component_split_enabled=True)
    with patch('navmin.vision.processors.vt11.acquisition.candidate_detector._local_contrast_response',return_value=response):
        result=detect_local_candidates(frame,selection,config=config,expected_area_px=None)
    assert all(c.detection_channel!='CONTRAST_SPLIT' for c in result.candidates)


def test_default_is_unchanged_and_opt_in_runs_before_regular_identity_gates():
    frame=np.zeros((120,200,3),np.uint8);response,_,_,selection=problem()
    config=CandidateDetectorConfig()
    assert not config.visible_component_split_enabled
    assert config_from_dict({'visible_component_split_enabled':True}).visible_component_split_enabled
    with patch('navmin.vision.processors.vt11.acquisition.candidate_detector._local_contrast_response',return_value=response):
        old=detect_local_candidates(frame,selection,config=config,expected_area_px=1500)
        new=detect_local_candidates(frame,selection,config=replace(config,visible_component_split_enabled=True),expected_area_px=1500)
    assert not old.candidates
    assert len(new.candidates)==1 and new.candidates[0].detection_channel=='CONTRAST_SPLIT'
    assert not hasattr(new.candidates[0],'confirmed')


def test_a_normal_nearby_component_prevents_competing_split_fallback():
    frame=np.zeros((120,200,3),np.uint8);response,_,_,selection=problem()
    response[18:38,70:100]=30
    config=replace(CandidateDetectorConfig(),visible_component_split_enabled=True)
    with patch('navmin.vision.processors.vt11.acquisition.candidate_detector._local_contrast_response',return_value=response):
        result=detect_local_candidates(frame,selection,config=config,expected_area_px=1500)
    assert result.candidates and all(c.detection_channel=='NORMAL' for c in result.candidates)


def test_splitting_does_not_mutate_response_components_or_selection():
    data=problem();before=[a.copy() if isinstance(a,np.ndarray) else copy.deepcopy(a) for a in data]
    trace=[];split_oversized_components(data[0],data[1],data[2],5,data[3],1500,(180,6750),audit=trace)
    for a,b in zip(data[:3],before[:3]):np.testing.assert_array_equal(a,b)
    assert data[3]==before[3];json.dumps(trace)




def test_thermal_path_is_identical_even_with_visible_split_flag_enabled():
    frame=np.full((120,200,3),30,np.uint8);cv2.circle(frame,(100,60),9,(230,230,230),-1)
    selection=make_operator_selection(0,(100,60),55,200,120)
    cfg=CandidateDetectorConfig(method='thermal_hot_blob')
    old=detect_local_candidates(frame,selection,config=cfg,expected_area_px=200)
    new=detect_local_candidates(frame,selection,config=replace(cfg,visible_component_split_enabled=True),expected_area_px=200)
    assert old==new


def test_normal_parent_below_old_hard_limit_is_not_implicitly_split():
    frame=np.zeros((120,200,3),np.uint8);response=np.zeros((120,200),np.float32)
    response[:,165:]=6;response[50:68,80:115]=30;response[58:61,115:166]=6
    selection=make_operator_selection(1,(97,60),100,200,120)
    cfg=replace(CandidateDetectorConfig(),visible_component_split_enabled=True)
    with patch('navmin.vision.processors.vt11.acquisition.candidate_detector._local_contrast_response',return_value=response):
        result=detect_local_candidates(frame,selection,config=cfg,expected_area_px=1500)
    assert any(c.detection_channel=='NORMAL' for c in result.candidates)
    assert not any(c.detection_channel=='CONTRAST_SPLIT' for c in result.candidates)


def test_all_rev6_detector_flags_are_default_off_and_explicitly_parseable():
    flags = (
        'visible_component_split_enabled',
        'visible_window_reconstruction_enabled',
        'visible_window_confirmation_enabled',
        'visible_viewpoint_window_enabled',
        'visible_registered_seed_enabled',
        'visible_geometry_support_enabled',
        'visible_window_grouping_enabled',
        'visible_foreground_identity_enabled',
        'visible_window_handoff_enabled',
        'visible_window_pending_maneuver_enabled',
    )
    defaults = CandidateDetectorConfig()
    assert all(getattr(defaults, name) is False for name in flags)
    enabled = config_from_dict({name: True for name in flags})
    assert all(getattr(enabled, name) is True for name in flags)


@pytest.mark.parametrize('channel',('CONTRAST_SPLIT','WINDOW_RECONSTRUCTION'))
@pytest.mark.parametrize('stability',(False,True))
def test_split_candidates_cannot_update_memory_or_scale(stability,channel):
    from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate
    from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
    from navmin.vision.processors.vt11.adaptation.ema import EMAConfig,EMAReferenceAdapter
    from navmin.vision.processors.vt11.tracking.tracker import run_tracking,TrackingConfig
    from navmin.vision.processors.vt11.thermal.processing import ThermalProfile
    frame=np.full((160,320,3),28,np.uint8)
    cv2.ellipse(frame,(160,80),(14,8),0,0,360,(230,230,230),-1)
    selection=make_operator_selection(0,(160,80),70,320,160)
    detector=CandidateDetectorConfig(threshold_sigma=1.8,min_response=3,max_area_px=1500)
    candidate=detect_local_candidates(frame,selection,config=detector).candidates[0]
    reference=descriptor_from_candidate(frame,candidate);bank=ReferenceBank(descriptors=[reference])
    adapter=EMAReferenceAdapter(bank,EMAConfig(mode='adaptive_memory'))
    from navmin.vision.processors.vt11.tracking.scale_model import ScaleStabilityModel,ScaleStabilityConfig
    from navmin.vision.processors.vt11.tracking.scale_continuity import ReliableScaleAnchor,ScaleContinuityConfig
    model=ScaleStabilityModel(reference.size_px,ScaleStabilityConfig(enabled=True)) if stability else None
    anchor=ReliableScaleAnchor(reference.size_px,0,ScaleContinuityConfig(enabled=True)) if stability else None
    original=detect_local_candidates
    def split_only(*args,**kwargs):
        r=original(*args,**kwargs)
        return replace(r,candidates=tuple(replace(c,detection_channel=channel,area_px=round(c.area_px*.7)) for c in r.candidates))
    with patch('navmin.vision.processors.vt11.tracking.tracker.detect_local_candidates',split_only):
        result=run_tracking(frame_reader=lambda i:(i,frame),frame_count=7,frame_width=320,frame_height=160,
            start_frame=3,reference_bank=bank,initial_history=[(154,80),(157,80),(160,80)],detector_config=detector,
            config=TrackingConfig(search_radius_px=70,dynamic_search_enabled=False),
            thermal_profile=ThermalProfile('visible','off',np.zeros((160,320),np.uint8),()),adaptation_adapter=adapter,scale_model=model,reliable_scale_anchor=anchor)
    accepted=[r for r in result.frames if r.selected is not None]
    assert accepted
    assert adapter.update_count==0 and bank.descriptors[0] is reference
    assert all(r.adaptation_reason=='BLOCKED_'+channel for r in accepted)
    assert all(abs(r.expected_area_px-reference.size_px)<1e-5 for r in accepted)
    if stability:
        assert abs(model.effective_area_px-reference.size_px)<1e-5
        assert abs(anchor.reliable_area_px-reference.size_px)<1e-5 and anchor.reliable_frame==0
