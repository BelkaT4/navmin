from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import make_operator_selection
from navmin.vision.processors.vt11.tracking.relative_motion import RelativeMotionConfig,MotionPairResult,MotionProposal
from navmin.vision.processors.vt11.tracking.registered_seeds import registered_seed_candidates
from navmin.vision.processors.vt11.tracking.window_confirmation import WindowConfirmation


def selection(index=11):
    return make_operator_selection(index,(240,200),100,480,400)


def context():
    manager=WindowConfirmation();image=np.full((400,480),120,np.uint8)
    manager.begin_frame(image,10,.6);manager.begin_frame(image,11,.7)
    return manager


def proposal(x=240,y=200,points=4,pixels=80):
    return MotionProposal((x,y),(x-15,y-10,30,20),points,(3.,0.),30.,1.,
        source='REGISTERED_DIFFERENCE',evidence_pixels=pixels)


def pair(*proposals,valid=True):
    return MotionPairResult(11,10,.1,valid,'TEST_PAIR',proposals=proposals,background_inliers=40)


def test_registered_seeds_are_disabled_by_default():
    assert not CandidateDetectorConfig().visible_registered_seed_enabled
    assert config_from_dict({'visible_registered_seed_enabled':True}).visible_registered_seed_enabled


def test_missing_history_or_wrong_current_frame_cannot_make_seeds():
    assert not registered_seed_candidates(None,selection(),1200)[0]
    manager=WindowConfirmation()
    assert not registered_seed_candidates(manager,selection(),1200)[0]
    manager=context()
    assert not registered_seed_candidates(manager,selection(12),1200)[0]


def test_invalid_registration_never_supplies_even_plausible_motion_proposals():
    with patch('navmin.vision.processors.vt11.tracking.registered_seeds.RelativeMotionObserver.analyse_pair',return_value=pair(proposal(),valid=False)):
        seeds,trace=registered_seed_candidates(context(),selection(),1200)
    assert not seeds and trace['background_valid'] is False


def test_valid_seed_is_converted_to_original_roi_coordinates_and_trace_is_global():
    manager=context();sel=selection()
    with patch('navmin.vision.processors.vt11.tracking.registered_seeds.RelativeMotionObserver.analyse_pair',return_value=pair(proposal())):
        seeds,trace=registered_seed_candidates(manager,sel,1200)
    assert len(seeds)==1 and seeds[0]['center']==(240-sel.roi.x,200-sel.roi.y)
    assert trace['proposals'][0]['center']==(240,200) and trace['reference_frame']==10
    assert manager.anchor is None and manager.last_decision is None


@pytest.mark.parametrize('points,pixels,accepted',[(0,60,True),(3,0,True),(1,0,False),(0,4,False)])
def test_photometric_or_sparse_evidence_must_meet_its_own_minimum(points,pixels,accepted):
    with patch('navmin.vision.processors.vt11.tracking.registered_seeds.RelativeMotionObserver.analyse_pair',return_value=pair(proposal(points=points,pixels=pixels))):
        seeds,_=registered_seed_candidates(context(),selection(),1200)
    assert bool(seeds)==accepted


def test_proposals_outside_original_roi_are_not_used():
    with patch('navmin.vision.processors.vt11.tracking.registered_seeds.RelativeMotionObserver.analyse_pair',return_value=pair(proposal(x=400))):
        assert not registered_seed_candidates(context(),selection(),1200)[0]


def test_budget_is_three_seeds_without_changing_history_or_engine_settings():
    manager=context();before=[h[2].copy() for h in manager.images];cfg=manager.engine.config
    proposals=[proposal(x=x,points=p) for x,p in [(210,3),(225,4),(240,5),(255,6)]]
    with patch('navmin.vision.processors.vt11.tracking.registered_seeds.RelativeMotionObserver.analyse_pair',return_value=pair(*proposals)):
        seeds,_=registered_seed_candidates(manager,selection(),1200)
    assert len(seeds)==3 and seeds[0]['support_points']==6 and manager.engine.config==cfg
    for old,new in zip(before,manager.images):np.testing.assert_array_equal(old,new[2])


def textured(shift=(0,0),target=(240,200)):
    rng=np.random.default_rng(193);image=rng.integers(50,170,(400,480),dtype=np.uint8)
    image=cv2.GaussianBlur(image,(3,3),.7)
    image=cv2.warpAffine(image,np.float32([[1,0,shift[0]],[0,1,shift[1]]]),(480,400),borderMode=cv2.BORDER_REFLECT)
    if target is not None:
        x,y=target;image[y-14:y+14,x-18:x+18]=np.random.default_rng(12).integers(5,245,(28,36),dtype=np.uint8)
    return image


def test_real_registration_finds_independent_moving_patch():
    manager=WindowConfirmation()
    manager.begin_frame(textured(),10,.6);manager.begin_frame(textured((3,2),(255,202)),11,.7)
    seeds,trace=registered_seed_candidates(manager,selection(),1200)
    assert trace['background_valid'],trace['reason']
    assert any(np.linalg.norm(np.asarray(s['center'])+[selection().roi.x,selection().roi.y]-[255,202])<25 for s in seeds)


def test_panning_static_texture_does_not_make_target_seeds():
    manager=WindowConfirmation()
    manager.begin_frame(textured(target=None),10,.6);manager.begin_frame(textured((4,2),target=None),11,.7)
    seeds,trace=registered_seed_candidates(manager,selection(),1200)
    assert trace['background_valid'] and not seeds
