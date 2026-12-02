import hashlib
import pickle
from dataclasses import replace
import cv2
import numpy as np
import pytest
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,CandidateDetectorConfig,_local_contrast_response,_robust_threshold
from navmin.vision.processors.vt11.acquisition.roi import RoiRect,make_operator_selection
from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate
from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
from navmin.vision.processors.vt11.tracking.window_reconstruction import WindowReconstructor
from navmin.vision.processors.vt11.tracking.window_reconstruction import merge_reconstructed_scores
from types import SimpleNamespace


def scored(channel,identity=.6,score=.7,box=None):
    c=candidate(channel=channel)
    if box is not None:c=replace(c,bbox=box)
    return SimpleNamespace(candidate=c,similarity=SimpleNamespace(total=identity),total_score=score)


def test_unique_partial_is_refined_only_with_stronger_identity_and_score():
    partial=scored('CONTRAST_SPLIT',.5,.6,RoiRect(150,95,20,10))
    window=scored('WINDOW_RECONSTRUCTION')
    result,trace=merge_reconstructed_scores([partial],[window],1400)
    assert result==[window] and trace[0]['reason']=='REFINED_ONE_PARTIAL'


@pytest.mark.parametrize('identity,score',[(.49,.8),(.7,.59)])
def test_stronger_partial_is_preserved(identity,score):
    partial=scored('LINE_RECOVERY',.5,.6,RoiRect(150,95,20,10))
    window=scored('WINDOW_RECONSTRUCTION',identity,score)
    result,trace=merge_reconstructed_scores([partial],[window],1400)
    assert result==[partial] and trace[0]['reason']=='PARTIAL_HAS_STRONGER_EVIDENCE'


def test_two_partial_rivals_remain_ambiguous():
    a=scored('CONTRAST_SPLIT',.5,.6,RoiRect(150,95,20,10))
    b=scored('LINE_RECOVERY',.5,.6,RoiRect(155,90,20,10))
    window=scored('WINDOW_RECONSTRUCTION')
    result,trace=merge_reconstructed_scores([a,b],[window],1400)
    assert result==[a,b] and trace[0]['reason']=='MULTIPLE_PARTIAL_RIVALS'


def test_normal_rival_is_never_removed_by_window_refinement():
    normal=scored('NORMAL',.7,.8)
    window=scored('WINDOW_RECONSTRUCTION')
    result,trace=merge_reconstructed_scores([normal],[window],1400)
    assert result==[normal,window] and not trace


def scene(cx=160,cy=100,visible=True):
    image=np.full((200,320,3),170,np.uint8)
    if visible:
        cv2.rectangle(image,(cx-14,cy-8),(cx+14,cy+8),(30,30,30),-1)
        cv2.line(image,(cx-29,cy-4),(cx+29,cy+4),(50,50,50),3)
        cv2.circle(image,(cx-27,cy-4),4,(70,70,70),-1)
        cv2.circle(image,(cx+27,cy+4),4,(60,60,60),-1)
        cv2.rectangle(image,(cx-6,cy-6),(cx-1,cy-2),(60,80,110),-1)
    return image


def candidate(cx=160,cy=100,channel='NORMAL'):
    return Candidate(1,RoiRect(cx-40,cy-20,80,40),cx,cy,1400,20,80,0,1,1,1,1,channel)


def ready():
    image=scene();c=candidate();bank=ReferenceBank(descriptors=[descriptor_from_candidate(image,c)])
    model=WindowReconstructor(bank)
    assert model.update_trusted(image,c,10,1400,trusted=True)
    return model,bank


def test_current_core_localizes_complete_window_in_global_coordinates():
    model,bank=ready();image=scene(172,96)
    selection=make_operator_selection(11,(170,100),65,320,200)
    result=model.propose(image,selection,1400,CandidateDetectorConfig())
    assert result and len(result)<=2
    best=min(result,key=lambda c:np.linalg.norm(np.asarray(c.center)-[172,96]))
    assert np.linalg.norm(np.asarray(best.center)-[172,96])<=2
    assert best.bbox.width>=72 and best.detection_channel=='WINDOW_RECONSTRUCTION'
    assert model.source_frame==10


def test_support_area_is_measured_from_current_pixels_not_filled_from_expected_size():
    model,_=ready();image=scene(172,96);selection=make_operator_selection(11,(170,100),65,320,200)
    cfg=CandidateDetectorConfig();result=model.propose(image,selection,1400,cfg);assert result
    roi=selection.roi;gray=cv2.cvtColor(image[roi.y:roi.y2,roi.x:roi.x2],cv2.COLOR_BGR2GRAY)
    response=_local_contrast_response(gray,cfg);threshold,_,_=_robust_threshold(response,cfg)
    for c in result:
        b=c.bbox;x,y=b.x-roi.x,b.y-roi.y
        assert c.area_px==int((response[y:y+b.height,x:x+b.width]>=threshold).sum())


@pytest.mark.parametrize('channel',['LINE_RECOVERY','CONTRAST_SPLIT','WINDOW_RECONSTRUCTION'])
def test_untrusted_channels_never_replace_geometry_or_template(channel):
    model,_=ready();before=model.template.tobytes();count=model.update_count
    assert not model.update_trusted(scene(172,96),candidate(172,96,channel),11,400,trusted=True)
    assert model.template.tobytes()==before and model.update_count==count and model.source_frame==10


def test_rejected_normal_observation_does_not_update_template():
    model,_=ready();assert not model.update_trusted(scene(),candidate(),12,1400,trusted=False)
    assert model.source_frame==10


def test_blank_image_cannot_become_an_observation_from_prediction_or_fake_seed():
    model,_=ready();selection=make_operator_selection(11,(160,100),65,320,200)
    result=model.propose(scene(visible=False),selection,1400,CandidateDetectorConfig(),support_candidates=[candidate(channel='LINE_RECOVERY')])
    assert result==() and model.first_proposal_frame is None


def test_larger_seed_context_cannot_produce_window_outside_original_roi():
    model,_=ready();selection=make_operator_selection(11,(160,100),12,320,200)
    assert model.propose(scene(),selection,1400,CandidateDetectorConfig())==()


def test_initial_bank_and_input_arrays_are_unchanged_and_template_is_readonly():
    model,bank=ready();image=scene(172,96);original=image.copy()
    before=hashlib.sha256(pickle.dumps(bank,protocol=5)).hexdigest()
    model.propose(image,make_operator_selection(11,(170,100),65,320,200),1400,CandidateDetectorConfig())
    np.testing.assert_array_equal(image,original)
    assert hashlib.sha256(pickle.dumps(bank,protocol=5)).hexdigest()==before
    with pytest.raises(ValueError):model.template[:]=0


def test_clone_has_independent_trusted_template():
    model,_=ready();clone=model.clone();before=model.template.tobytes()
    assert clone.update_trusted(scene(172,96),candidate(172,96),12,650,trusted=True)
    assert model.source_frame==10 and clone.source_frame==12 and model.template.tobytes()==before


def test_unknown_or_tiny_target_and_thermal_method_fail_closed():
    selection=make_operator_selection(11,(160,100),65,320,200)
    empty=WindowReconstructor(ReferenceBank())
    assert empty.propose(scene(),selection,1400,CandidateDetectorConfig())==()
    model,_=ready()
    assert model.propose(scene(),selection,50,CandidateDetectorConfig())==()
    assert model.propose(scene(),selection,1400,CandidateDetectorConfig(method='thermal_hot_blob'))==()
