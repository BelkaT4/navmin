from types import SimpleNamespace
import copy
import numpy as np
import pytest
from navmin.vision.processors.vt11.tracking.motion_continuity import MotionContinuity,ContinuityConfig


def observation(frame,reference=None,dt=.1,matrix=((1,0,0),(0,1,0)),valid=True):
    pair=SimpleNamespace(background_valid=valid,transform=matrix,roi=(100,100,400,300),
                         reference_frame=frame-1 if reference is None else reference,dt_s=dt)
    return SimpleNamespace(frame_index=frame,pairs=[pair])


def candidate(center=(200.,200.),strict=True,gap=.2):
    return SimpleNamespace(center=center,bbox=(round(center[0]-40),round(center[1]-20),80,40),
        target_score=.8,background_samples=8,background_margin=.2,competitor_gap=gap,
        temporally_supported=strict,compatible=strict,
        reason='SHADOW_APPEARANCE_COMPATIBLE' if strict else 'MOTION_NOT_TEMPORALLY_SUPPORTED')


def seed():
    manager=MotionContinuity()
    assert manager.update(observation(1),0.,[candidate()]).state=='SEEDING'
    result=manager.update(observation(2),.1,[candidate()])
    assert result.state=='OBSERVED' and result.continuity_supported
    return manager,result.hypothesis_id


def test_no_initial_identity_from_appearance_without_strict_motion():
    m=MotionContinuity()
    for i in range(5):assert m.update(observation(i),i*.1,[candidate(strict=False)]).state=='IDLE'


def test_one_missing_frame_is_prediction_and_return_needs_two_fresh_observations():
    m,identity=seed()
    missing=m.update(observation(3),.2,[])
    assert missing.state=='WAITING' and not missing.continuity_supported
    assert missing.observed_center is None and missing.predicted_center is not None
    first=m.update(observation(4),.3,[candidate(strict=False)])
    assert first.state=='RECHECK' and not first.continuity_supported
    second=m.update(observation(5),.4,[candidate(strict=False)])
    assert second.state=='REOBSERVED' and second.linked_return
    assert second.hypothesis_id==identity and not second.confirmed


def test_competing_objects_break_return_evidence_without_renewing_lifetime():
    m,_=seed();m.update(observation(3),.2,[])
    d=candidate(gap=.01);d.reason='COMPETING_OBJECT_TOO_SIMILAR';d.compatible=False
    r=m.update(observation(4),.3,[d])
    assert r.state=='AMBIGUOUS' and m.last_evidence==.1
    assert m.update(observation(5),.4,[candidate()]).state=='RECHECK'


def test_other_object_far_from_prediction_cannot_take_old_identity():
    m,identity=seed()
    r=m.update(observation(3),.2,[candidate((330,200))])
    assert r.state=='WAITING' and r.hypothesis_id==identity and m.last_evidence==.1
    assert r.reason=='OTHER_OBJECT_OUTSIDE_ASSOCIATION_GATE'


def test_expiration_then_new_seed_allocates_a_new_identity():
    m,old=seed()
    assert m.update(observation(3,dt=.7),.8,[]).state=='EXPIRED'
    assert m.update(observation(4),.9,[candidate()]).state=='SEEDING'
    new=m.update(observation(5),1.,[candidate()])
    assert new.state=='OBSERVED' and new.hypothesis_id!=old and not new.linked_return


def test_missing_registration_can_only_be_bridged_through_known_reference():
    m,old=seed();r=m.update(observation(3,valid=False),.2,[])
    assert r.state=='WAITING_NO_REGISTRATION' and r.predicted_center is None
    r=m.update(observation(4,reference=2,dt=.2),.3,[candidate()])
    assert r.state=='RECHECK'
    assert m.update(observation(5),.4,[candidate()]).hypothesis_id==old


def test_unregistered_unknown_reference_cannot_link_visible_candidate():
    m,_=seed();m.update(observation(3,valid=False),.2,[])
    assert m.update(observation(4),.3,[candidate()]).state=='WAITING_NO_REGISTRATION'


def test_roi_origin_is_accounted_for_under_image_zoom():
    m=MotionContinuity();m.update(observation(1),0.,[candidate()])
    zoom=((1.1,0,0),(0,1.1,0))
    assert m.update(observation(2,matrix=zoom),.1,[candidate((210,210))]).state=='OBSERVED'
    r=m.update(observation(3,matrix=zoom),.2,[])
    np.testing.assert_allclose(r.predicted_center,(221,221))


def test_camera_translation_does_not_break_seed_due_to_raw_coordinate_distance():
    m=MotionContinuity();m.update(observation(1),0.,[candidate()])
    r=m.update(observation(2,matrix=((1,0,80),(0,1,0))),.1,[candidate((280,200))])
    assert r.state=='OBSERVED'


def test_duplicate_frames_and_multiple_lags_do_not_add_evidence():
    m=MotionContinuity();obs=observation(1);obs.pairs.append(copy.deepcopy(obs.pairs[0]))
    r=m.update(obs,0.,[candidate()]);assert r.evidence_hits==1
    before=copy.deepcopy(m.pending)
    assert m.update(obs,.01,[candidate()]).state=='NON_MONOTONIC'
    assert m.pending['hits']==before['hits']


def test_missing_source_time_clears_old_identity_and_cache():
    m,_=seed();r=m.update(observation(3),None,[candidate()])
    assert r.state=='INVALID_TIME' and r.hypothesis_id is None and not m.cache


def test_inconsistent_physical_dt_does_not_predict():
    m,_=seed()
    assert m.update(observation(3,dt=.1),.4,[candidate()]).state=='WAITING_NO_REGISTRATION'


def test_inputs_are_not_changed_and_waiting_cannot_last_indefinitely():
    m,_=seed();d=candidate();before=d.__dict__.copy()
    m.update(observation(3),.2,[d]);assert d.__dict__==before
    for i in range(4,12):r=m.update(observation(i),round((i-1)*.1,6),[])
    assert not r.continuity_supported and m.active_id is None


@pytest.mark.parametrize('config',[ContinuityConfig(max_missing_s=2),ContinuityConfig(radius_px=70,max_radius_px=60)])
def test_invalid_continuity_config_is_rejected(config):
    with pytest.raises(ValueError):MotionContinuity(config)


def test_fast_seed_uses_measured_relative_flow_instead_of_assuming_zero_speed():
    m=MotionContinuity();obs=observation(1)
    obs.pairs[0].proposals=[SimpleNamespace(center=(200,200),relative_displacement=(40,0),flow_supported=True,coherence=.9)]
    m.update(obs,0.,[candidate()])
    r=m.update(observation(2),.1,[candidate((240,200))])
    assert r.state=='OBSERVED'
