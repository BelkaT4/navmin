from dataclasses import replace
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.tracking.relative_motion import RelativeMotionObserver,RelativeMotionConfig


def image(shift=(0,0),target=None):
    rng=np.random.default_rng(193)
    bg=rng.integers(50,170,(400,480),dtype=np.uint8)
    bg=cv2.GaussianBlur(bg,(3,3),.7)
    bg=cv2.warpAffine(bg,np.float32([[1,0,shift[0]],[0,1,shift[1]]]),(480,400),borderMode=cv2.BORDER_REFLECT)
    if target is not None:
        x,y=target
        patch=np.random.default_rng(12).integers(5,245,(28,36),dtype=np.uint8)
        bg[y-14:y+14,x-18:x+18]=patch
    return cv2.cvtColor(bg,cv2.COLOR_GRAY2BGR)


def observer(**kwargs):
    return RelativeMotionObserver(RelativeMotionConfig(enabled=True,roi_radius_px=170,grid_cell_px=60,**kwargs))


def pair(a,b,**kwargs):
    return observer().analyse_pair(a,b,reference_frame=1,frame_index=2,dt_s=.1,center=(240,200),expected_area=1200,**kwargs)


def test_disabled_has_no_history_or_image_access():
    engine=RelativeMotionObserver()
    r=engine.observe(None,frame_index=1,timestamp_s=0,center=None)
    assert r.reason=='DISABLED' and not engine.history


def test_camera_translation_of_static_background_is_not_a_target():
    r=pair(image(),image((4,2)))
    assert r.background_valid,r.reason
    np.testing.assert_allclose(r.background_displacement,[4,2],atol=.5)
    assert not r.proposals


def test_relative_target_motion_on_textured_background():
    a=image(target=(240,200));b=image((3,2),target=(255,202));original_a=a.copy();original_b=b.copy()
    r=pair(a,b)
    assert r.background_valid,r.reason
    near=[p for p in r.proposals if np.linalg.norm(np.array(p.center)-[255,202])<20]
    assert near,r
    np.testing.assert_allclose(near[0].relative_displacement,[12,0],atol=2)
    assert not near[0].confirmed
    np.testing.assert_array_equal(a,original_a);np.testing.assert_array_equal(b,original_b)


def test_target_stationary_in_frame_still_moves_relative_to_panning_background():
    r=pair(image(target=(240,200)),image((-8,0),target=(240,200)))
    assert r.background_valid,r.reason
    near=[p for p in r.proposals if np.linalg.norm(np.array(p.center)-[240,200])<20]
    assert near
    np.testing.assert_allclose(near[0].relative_displacement,[8,0],atol=2)


def test_flat_background_cannot_use_only_target_as_registration_support():
    a=np.full((400,480,3),100,np.uint8)
    b=a.copy();patch=image(target=(240,200))[186:214,222:258]
    a[186:214,222:258]=patch;b[186:214,232:268]=patch
    r=pair(a,b)
    assert not r.background_valid and not r.proposals


def test_identical_textured_frames_do_not_invent_motion():
    a=image(target=(240,200));r=pair(a,a.copy())
    assert r.background_valid and not r.proposals


def test_foreground_sharing_background_motion_has_no_distinguishable_signal():
    r=pair(image(target=(240,200)),image((4,2),target=(244,202)))
    assert r.background_valid and not r.proposals


def test_small_textured_island_does_not_establish_background_for_whole_roi():
    frame=np.full((400,480,3),100,np.uint8)
    noise=np.random.default_rng(9).integers(20,220,(100,100,3),dtype=np.uint8)
    frame[45:145,75:175]=noise
    r=pair(frame,frame.copy())
    assert not r.background_valid and not r.proposals


def test_two_independent_movers_remain_unconfirmed_separate_proposals():
    a=image();b=image((3,2))
    for seed,first,last in ((4,(155,145),(171,147)),(8,(325,255),(315,257))):
        patch=np.random.default_rng(seed).integers(0,255,(28,36,3),dtype=np.uint8)
        x,y=first;a[y-14:y+14,x-18:x+18]=patch
        x,y=last;b[y-14:y+14,x-18:x+18]=patch
    r=pair(a,b)
    assert r.background_valid,r.reason
    for center in ((171,147),(315,257)):
        assert any(np.linalg.norm(np.asarray(p.center)-center)<20 for p in r.proposals),r.proposals
    assert all(not p.confirmed for p in r.proposals)


@pytest.mark.parametrize('dt',[0,-1,float('nan'),1.2])
def test_bad_or_excessive_physical_intervals_are_rejected(dt):
    r=observer().analyse_pair(image(),image(),reference_frame=0,frame_index=1,dt_s=dt,center=(240,200))
    assert not r.background_valid and not r.proposals and r.reason=='TIME_INTERVAL_OUT_OF_RANGE'


def test_nonmonotonic_frames_do_not_modify_history():
    engine=observer();a=image()
    engine.observe(a,frame_index=10,timestamp_s=1,center=(240,200))
    stored=engine.history[-1][2].copy();a[:]=0
    assert engine.observe(a,frame_index=10,timestamp_s=1.1,center=(240,200)).reason=='NON_MONOTONIC_FRAME_OR_TIME'
    assert len(engine.history)==1
    np.testing.assert_array_equal(engine.history[-1][2],stored)


def test_stream_uses_physical_time_and_clears_stale_history():
    engine=observer()
    engine.observe(image(),frame_index=0,timestamp_s=0,center=(240,200))
    engine.observe(image(),frame_index=1,timestamp_s=.1,center=(240,200))
    r=engine.observe(image(),frame_index=2,timestamp_s=.25,center=(240,200))
    assert [round(x.dt_s,2) for x in r.pairs]==[.15,.25]
    r=engine.observe(image(),frame_index=3,timestamp_s=2,center=(240,200))
    assert r.reason=='WAITING_FOR_HISTORY' and len(engine.history)==1
