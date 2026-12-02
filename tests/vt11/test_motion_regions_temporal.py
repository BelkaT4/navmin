import numpy as np
import cv2
from navmin.vision.processors.vt11.tracking.motion_regions import registered_regions
from navmin.vision.processors.vt11.tracking.relative_motion import MotionProposal,MotionPairResult,MotionObservation,RelativeMotionObserver,RelativeMotionConfig
from navmin.vision.processors.vt11.tracking.motion_temporal import MotionTemporalSupport


def texture():
    return cv2.GaussianBlur(np.random.default_rng(51).integers(30,180,(320,400),dtype=np.uint8),(3,3),.8)


def test_registered_static_texture_has_no_foreground_after_camera_shift():
    old=texture();matrix=np.float32([[1,0,4],[0,1,2]])
    new=cv2.warpAffine(old,matrix,(400,320),borderMode=cv2.BORDER_REFLECT)
    regions,_,_=registered_regions(old,new,matrix,(200,160),50,1000)
    assert not regions


def test_uniform_brightness_change_does_not_create_motion_regions():
    old=texture();new=(old.astype(np.int16)+20).astype(np.uint8)
    regions,_,_=registered_regions(old,new,np.float32([[1,0,0],[0,1,0]]),(200,160),50,1000)
    assert not regions


def test_registered_residual_finds_evidence_near_a_moving_body():
    old=texture();new=old.copy()
    old[140:168,180:216]=15;new[140:168,194:230]=15
    regions,threshold,_=registered_regions(old,new,np.float32([[1,0,0],[0,1,0]]),(200,160),50,1000)
    assert threshold>=6 and regions
    assert any(194<=r['center'][0]<=235 and 135<=r['center'][1]<=175 for r in regions)


def test_bad_registration_cannot_execute_residual_region_search(monkeypatch):
    import navmin.vision.processors.vt11.tracking.relative_motion as module
    def fail(*args,**kwargs):raise AssertionError('Invalid model used')
    monkeypatch.setattr(module,'registered_regions',fail)
    observer=RelativeMotionObserver(RelativeMotionConfig(enabled=True,region_refinement_enabled=True))
    flat=np.full((320,400),100,np.uint8)
    result=observer.analyse_pair(flat,flat,reference_frame=0,frame_index=1,dt_s=.1,center=(200,160),expected_area=1000)
    assert not result.background_valid and not result.proposals


def proposal(x,y=200,source='SPARSE_FLOW'):
    return MotionProposal((x,y),(round(x)-15,round(y)-10,30,20),6,(3,0),30,.95,source=source)


def observation(frame,proposals,reference=None,dx=0,valid=True):
    pair=MotionPairResult(frame,frame-1 if reference is None else reference,.1,valid,'TEST',
        roi=(100,100,300,300),transform=((1,0,dx),(0,1,0)),proposals=tuple(proposals))
    return MotionObservation(frame,'SHADOW_ONLY',(pair,))


def test_temporal_support_requires_three_distinct_source_frames():
    support=MotionTemporalSupport()
    assert not support.update(observation(0,[proposal(200)]),0)[0].temporally_supported
    assert not support.update(observation(1,[proposal(203)]),.1)[0].temporally_supported
    result=support.update(observation(2,[proposal(206)]),.2)
    assert result[0].temporally_supported and not result[0].confirmed


def test_two_lags_of_one_frame_do_not_double_the_hit_count():
    support=MotionTemporalSupport();first=observation(0,[proposal(200)])
    duplicate=MotionObservation(0,'SHADOW_ONLY',(first.pairs[0],first.pairs[0]))
    assert support.update(duplicate,0)[0].hits==1
    assert support.update(duplicate,0)==()
    assert not support.update(observation(1,[proposal(203)]),.1)[0].temporally_supported


def test_temporal_association_accounts_for_large_background_pan():
    support=MotionTemporalSupport()
    for i in range(3):
        result=support.update(observation(i,[proposal(200+43*i)],dx=40),i*.1)
    assert result[0].hits==3 and result[0].temporally_supported


def test_invalid_background_discards_inherited_temporal_confirmation():
    support=MotionTemporalSupport()
    for i in range(3):support.update(observation(i,[proposal(200+3*i)]),i*.1)
    assert support.update(observation(3,[],valid=False),.3)==()
    result=support.update(observation(4,[proposal(212)]),.4)
    assert result[0].hits==1 and not result[0].temporally_supported


def test_no_current_evidence_does_not_output_a_predicted_target():
    support=MotionTemporalSupport()
    for i in range(3):support.update(observation(i,[proposal(200+3*i)]),i*.1)
    assert support.update(observation(3,[]),.3)==()


def test_ambiguous_association_does_not_inherit_existing_confirmation():
    support=MotionTemporalSupport()
    for i in range(3):support.update(observation(i,[proposal(200),proposal(240)]),i*.1)
    result=support.update(observation(3,[proposal(221)]),.3)
    assert result and not result[0].temporally_supported


def test_two_separate_movers_keep_distinct_diagnostic_ids():
    support=MotionTemporalSupport()
    for i in range(3):result=support.update(observation(i,[proposal(150+3*i),proposal(300+3*i)]),i*.1)
    assert len({p.track_id for p in result})==2
    assert all(p.temporally_supported and not p.confirmed for p in result)


def test_long_gap_restarts_temporal_evidence():
    support=MotionTemporalSupport()
    for i in range(3):support.update(observation(i,[proposal(200+3*i)]),i*.1)
    result=support.update(observation(10,[proposal(230)],reference=2),1.)
    assert not result[0].temporally_supported and result[0].hits==1


def test_roi_transform_is_converted_to_full_frame_coordinates():
    pair=MotionPairResult(1,0,.1,True,'TEST',roi=(100,200,300,300),
        transform=((0,-1,300),(1,0,0)))
    matrix=MotionTemporalSupport._global_matrix(pair)
    point=np.array([120.,230.])
    # Local (20,30) rotates/translates to (270,20), then restores ROI origin.
    np.testing.assert_allclose(matrix[:,:2]@point+matrix[:,2],[370,220])
