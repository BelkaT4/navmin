from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import RoiRect
from navmin.vision.processors.vt11.tracking.window_confirmation import WindowConfirmation
from navmin.vision.processors.vt11.tracking.relative_motion import MotionPairResult,MotionProposal


def candidate(x=160,y=100,channel='WINDOW_RECONSTRUCTION'):
    return Candidate(1,RoiRect(x-40,y-20,80,40),x,y,1400,20,80,0,1,1,1,1,channel)


IMAGE=np.full((240,340,3),150,np.uint8)


def begin(manager,index,time=None):
    manager.begin_frame(IMAGE,index,index*.06 if time is None else time)


def test_confirmation_is_opt_in():
    assert not CandidateDetectorConfig().visible_window_confirmation_enabled
    assert config_from_dict({'visible_window_confirmation_enabled':True}).visible_window_confirmation_enabled


def test_handoff_requires_two_actual_windows_even_with_a_trusted_normal_anchor():
    manager=WindowConfirmation(require_window_pair=True)
    begin(manager,10);manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,11)
    first=manager.assess(candidate(),1400,eligible=True)
    assert not first.confirmed and first.image_hits==1 and first.recent_accepted_anchor
    assert manager.assess(candidate(),1400,eligible=True)==first
    begin(manager,12)
    second=manager.assess(candidate(),1400,eligible=True)
    assert second.confirmed and second.image_hits==2


def test_normal_observations_never_fill_pending_window_handoff_hits():
    manager=WindowConfirmation(require_window_pair=True)
    for i in (10,11,12):
        begin(manager,i);manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,13)
    decision=manager.assess(candidate(),1400,eligible=True)
    assert not decision.confirmed and decision.image_hits==1


@pytest.mark.parametrize('index,time,x,eligible', [(15,.9,160,True),(12,1.5,160,True),(12,.72,300,True),(12,.72,160,False)])
def test_handoff_cannot_pool_stale_distant_or_failed_image_hypotheses(index,time,x,eligible):
    manager=WindowConfirmation(require_window_pair=True)
    begin(manager,10);manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,11);assert not manager.assess(candidate(),1400,eligible=True).confirmed
    begin(manager,index,time)
    assert not manager.assess(candidate(x=x),1400,eligible=eligible).confirmed


def test_window_handoff_is_internal_opt_in():
    assert not CandidateDetectorConfig().visible_window_handoff_enabled
    assert config_from_dict({'visible_window_handoff_enabled':True}).visible_window_handoff_enabled


def test_pending_image_inspection_cannot_create_a_hit_or_a_confirmation():
    manager=WindowConfirmation(require_window_pair=True)
    begin(manager,10);manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,11)
    for _ in range(5):assert manager.image_sequence_pending(candidate(),1400)
    assert len(manager.hits)==0 and manager.last_decision is None
    assert not manager.assess(candidate(),1400,eligible=True).confirmed
    begin(manager,12)
    assert not manager.image_sequence_pending(candidate(),1400)
    assert len(manager.hits)==1 and manager.last_decision is None
    assert manager.assess(candidate(),1400,eligible=True).confirmed


def test_pending_inspection_does_not_bypass_absent_source_time_or_change_legacy_mode():
    manager=WindowConfirmation(require_window_pair=True)
    manager.begin_frame(IMAGE,10,None)
    assert not manager.image_sequence_pending(candidate(),1400)
    manager=WindowConfirmation();begin(manager,10)
    assert not manager.image_sequence_pending(candidate(),1400)
    assert not CandidateDetectorConfig().visible_window_pending_maneuver_enabled
    assert config_from_dict({'visible_window_pending_maneuver_enabled':True}).visible_window_pending_maneuver_enabled


def test_one_false_image_match_does_not_confirm_and_cannot_gain_hits_on_repeated_calls():
    manager=WindowConfirmation();begin(manager,10)
    a=manager.assess(candidate(),1400,eligible=True)
    for _ in range(5):
        begin(manager,10)
        assert manager.assess(candidate(),1400,eligible=True)==a
    assert not a.confirmed and a.image_hits==1


def test_hovering_without_background_features_confirms_after_three_real_images():
    manager=WindowConfirmation();decisions=[]
    for i in range(10,13):
        begin(manager,i);decisions.append(manager.assess(candidate(),1400,eligible=True))
    assert [d.confirmed for d in decisions]==[False,False,True]
    assert not decisions[-1].background_valid and not decisions[-1].relative_motion_supported


def test_trusted_normal_anchor_preserves_hover_on_first_reconstructed_frame():
    manager=WindowConfirmation();begin(manager,10)
    manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,11);d=manager.assess(candidate(),1400,eligible=True)
    assert d.confirmed and d.image_hits==2 and d.recent_accepted_anchor
    manager.accept(candidate())
    begin(manager,12);assert manager.assess(candidate(),1400,eligible=True).confirmed


def test_failed_image_gates_do_not_contribute_temporal_hits():
    manager=WindowConfirmation()
    for i in (10,11):
        begin(manager,i);assert not manager.assess(candidate(),1400,eligible=False).confirmed
    begin(manager,12);d=manager.assess(candidate(),1400,eligible=True)
    assert not d.confirmed and d.image_hits==1


def test_pending_window_cannot_commit_an_accepted_anchor():
    manager=WindowConfirmation();begin(manager,10)
    manager.assess(candidate(),1400,eligible=True);manager.accept(candidate())
    assert manager.anchor is None


def test_two_ambiguous_frames_do_not_expire_actual_evidence_before_miss_budget():
    manager=WindowConfirmation(max_gap_frames=3);begin(manager,10)
    manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    for i in (11,12):
        begin(manager,i);assert not manager.assess(candidate(),1400,eligible=False).confirmed
    begin(manager,13);d=manager.assess(candidate(),1400,eligible=True)
    assert d.confirmed and d.image_hits==2 and d.recent_accepted_anchor


def test_frame_miss_budget_and_physical_time_cap_both_expire_evidence():
    for index,time in ((14,.84),(13,1.2)):
        manager=WindowConfirmation(max_gap_frames=3);begin(manager,10,.6)
        manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
        begin(manager,index,time);d=manager.assess(candidate(),1400,eligible=True)
        assert not d.confirmed and d.image_hits==1


@pytest.mark.parametrize('index,time',[(20,1.2),(12,2.0),(9,.4),(11,.5)])
def test_seek_long_gap_or_nonmonotonic_time_does_not_reuse_old_hits(index,time):
    manager=WindowConfirmation();begin(manager,10,.6)
    manager.accept(candidate(channel='NORMAL'),trusted_normal=True)
    begin(manager,index,time);d=manager.assess(candidate(),1400,eligible=True)
    assert not d.confirmed and d.image_hits==1 and not d.recent_accepted_anchor


def test_missing_time_fails_closed_and_next_valid_frame_can_start_fresh():
    manager=WindowConfirmation();manager.begin_frame(IMAGE,10,None)
    assert manager.assess(candidate(),1400,eligible=True).reason=='WINDOW_SOURCE_TIME_UNAVAILABLE'
    begin(manager,11);assert manager.assess(candidate(),1400,eligible=True).image_hits==1


def test_other_object_cannot_supply_spatial_confirmation():
    manager=WindowConfirmation();begin(manager,10)
    manager.accept(candidate(60,100,'NORMAL'),trusted_normal=True)
    begin(manager,11);d=manager.assess(candidate(260,100),1400,eligible=True)
    assert not d.confirmed and d.image_hits==1


def test_motion_alone_never_confirms_and_invalid_registration_cannot_support_motion():
    manager=WindowConfirmation()
    proposal=MotionProposal((160,100),(120,80,80,40),5,(3.,0.),50.,1.)
    pair=MotionPairResult(11,10,.06,True,'TEST',proposals=(proposal,))
    begin(manager,10);assert not manager.assess(candidate(),1400,eligible=True).confirmed
    begin(manager,11)
    with patch.object(manager.engine,'analyse_pair',return_value=pair):d=manager.assess(candidate(),1400,eligible=True)
    assert d.confirmed and d.relative_motion_supported and d.image_hits==2
    manager=WindowConfirmation()
    for i in (10,11):
        begin(manager,i)
        with patch.object(manager.engine,'analyse_pair',return_value=replace(pair,background_valid=False)):
            d=manager.assess(candidate(),1400,eligible=True)
    assert not d.confirmed and not d.relative_motion_supported


def test_current_image_and_input_are_independent_and_history_is_bounded():
    manager=WindowConfirmation();image=IMAGE.copy();before=image.copy()
    for i in range(40):manager.begin_frame(image,i,i*.01)
    assert len(manager.images)==8
    image[:]=0
    np.testing.assert_array_equal(manager.current[2],before[:,:,0])


@pytest.mark.parametrize('has_time',[False,True])
def test_tracker_pending_windows_do_not_move_history_or_train_bank(has_time):
    import cv2
    from navmin.vision.processors.vt11.acquisition.candidate_detector import detect_local_candidates
    from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate
    from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
    from navmin.vision.processors.vt11.tracking.tracker import run_tracking,TrackingConfig
    from navmin.vision.processors.vt11.tracking.window_reconstruction import WindowReconstructor
    image=np.full((160,320,3),28,np.uint8)
    cv2.ellipse(image,(160,80),(14,8),0,0,360,(230,230,230),-1)
    from navmin.vision.processors.vt11.acquisition.roi import make_operator_selection
    cfg=CandidateDetectorConfig(threshold_sigma=1.8,min_response=3,max_area_px=1500,
        visible_window_reconstruction_enabled=True,visible_window_confirmation_enabled=True)
    selection=make_operator_selection(0,(160,80),70,320,160)
    original=detect_local_candidates
    normal=original(image,selection,config=cfg).candidates[0]
    descriptor=descriptor_from_candidate(image,normal);bank=ReferenceBank(descriptors=[descriptor])
    model=WindowReconstructor(bank)
    def windows(*args,**kwargs):
        found=original(*args,**kwargs)
        return replace(found,candidates=tuple(replace(c,detection_channel='WINDOW_RECONSTRUCTION') for c in found.candidates))
    with patch('navmin.vision.processors.vt11.tracking.tracker.detect_local_candidates',windows):
        result=run_tracking(frame_reader=lambda i:(i,image),frame_count=7,frame_width=320,frame_height=160,
            start_frame=3,reference_bank=bank,initial_history=[(160,80)]*3,detector_config=cfg,
            config=TrackingConfig(search_radius_px=70,dynamic_search_enabled=False),window_reconstructor=model,
            frame_timestamp_reader=(lambda i:i*.06) if has_time else None)
    assert result.frames[0].selected is None and result.frames[1].selected is None
    assert 'WINDOW_' in result.frames[0].diagnostic_reason
    if has_time:assert result.frames[2].selected is not None and result.frames[2].status=='TRACK'
    else:assert not any(r.selected is not None for r in result.frames)
    assert bank.descriptors==[descriptor] and model.source_frame is None
    assert all(abs(r.expected_area_px-descriptor.size_px)<1e-5 for r in result.frames)
