from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import make_operator_selection
from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
from navmin.vision.processors.vt11.tracking.window_reconstruction import WindowReconstructor
from navmin.vision.processors.vt11.tracking.viewpoint_windows import foreground_weights,weighted_ncc,template_variants,viewpoint_hypotheses


def template():
    ref=np.full((24,64),.7,np.float32)
    cv2.rectangle(ref,(23,8),(42,18),-1.2,-1)
    cv2.line(ref,(5,10),(58,14),-.7,3)
    ref[10:14,28:33]=-.3
    return ref


def test_geometry_flag_is_disabled_and_loader_preserves_opt_in():
    assert not CandidateDetectorConfig().visible_viewpoint_window_enabled
    assert config_from_dict({'visible_viewpoint_window_enabled':True}).visible_viewpoint_window_enabled


def test_soft_foreground_comes_only_from_trusted_image_and_is_bounded():
    ref=template();before=ref.copy();weights=foreground_weights(ref)
    assert weights is not None and weights.shape==ref.shape
    assert weights[12,36]>weights[0,0] and .149<=weights.min()<=weights.max()<=1.001
    np.testing.assert_array_equal(ref,before)


def test_ambiguous_or_constant_trusted_template_has_no_foreground_mask():
    assert foreground_weights(np.zeros((24,64),np.float32)) is None
    rng=np.random.default_rng(7)
    assert foreground_weights(rng.normal(size=(24,64)).astype(np.float32)) is None


def test_weighted_correlation_localizes_under_brightness_change():
    ref=template();weights=foreground_weights(ref)
    image=np.full((70,130),125,np.float32);image[19:43,37:101]=ref*40+140
    score=weighted_ncc(image,ref,weights)
    _,value,_,point=cv2.minMaxLoc(score)
    assert point==(37,19) and value>.99


def test_current_background_has_less_influence_than_in_full_rectangle():
    ref=template();weights=foreground_weights(ref)
    image=ref*40+140
    rng=np.random.default_rng(13);background=weights<.2
    image[background]+=rng.normal(0,65,background.sum()).astype(np.float32)
    original=float(cv2.matchTemplate(image,ref,cv2.TM_CCOEFF_NORMED)[0,0])
    masked=float(weighted_ncc(image,ref,weights)[0,0])
    assert masked>original+.05


@pytest.mark.parametrize('flat_template',[False,True])
def test_flat_current_patch_or_template_cannot_produce_high_correlation(flat_template):
    ref=np.ones((24,64),np.float32) if flat_template else template()
    image=np.full((70,130),120,np.float32);weights=np.ones_like(ref)
    result=weighted_ncc(image,ref,weights)
    assert np.isfinite(result).all() and result.max()<.5


def test_seven_geometric_variants_preserve_input_and_orientation():
    ref=template();before=ref.copy();variants=list(template_variants(ref))
    assert len(variants)==7
    for image,matrix,metadata in variants:
        assert image.ndim==2 and image.size>0 and np.linalg.det(matrix)>0
    np.testing.assert_array_equal(ref,before)


def test_hypotheses_require_real_contrast_pixels_and_do_not_fill_expected_area():
    ref=template();model=SimpleNamespace(template=ref,extent=(64,24),offset=(0.,0.))
    image=np.full((140,180),168,np.uint8);image[58:82,68:132]=np.clip(ref*40+140,0,255)
    response=np.where(image<140,20.,0.).astype(np.float32)
    seed=dict(center=(100.,70.),bbox=(80,60,40,20),area=400)
    proposals,_=viewpoint_hypotheses(model,image,response,5,[seed],(64,24),1.,500,(50,2250))
    assert proposals and len(proposals)<=2
    for p in proposals:
        x,y,w,h=p['bbox'];assert p['area']==int((response[y:y+h,x:x+w]>=5).sum())
    assert viewpoint_hypotheses(model,image,np.zeros_like(response),5,[seed],(64,24),1.,500,(50,2250))[0]==[]


def test_default_reconstruction_does_not_call_geometry_fallback():
    model=WindowReconstructor(ReferenceBank());model.template=template();model.extent=(64,24);model.area_reference=500
    image=np.full((140,180,3),130,np.uint8);selection=make_operator_selection(10,(90,70),60,180,140)
    with patch('navmin.vision.processors.vt11.tracking.viewpoint_windows.viewpoint_hypotheses',side_effect=AssertionError('fallback must be disabled')):
        assert not model.propose(image,selection,500,CandidateDetectorConfig())
