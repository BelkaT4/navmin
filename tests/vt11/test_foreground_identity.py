from dataclasses import replace
from unittest.mock import patch
import hashlib
import pickle
import cv2
import numpy as np
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import RoiRect
from navmin.vision.processors.vt11.identity.descriptor import descriptor_from_candidate
from navmin.vision.processors.vt11.identity.reference_bank import ReferenceBank
from navmin.vision.processors.vt11.tracking.foreground_identity import compare_foreground_identity,_weighted_similarity


def ready():
    image=np.full((220,360,3),160,np.uint8)
    cv2.rectangle(image,(155,103),(185,118),(20,40,60),-1)
    cv2.line(image,(132,108),(208,115),(40,40,40),3)
    c=Candidate(1,RoiRect(120,90,100,40),170,110,900,20,80,0,1,1,1)
    descriptor=descriptor_from_candidate(image,c);bank=ReferenceBank(descriptors=[descriptor])
    return image,c,descriptor,bank


def test_foreground_flag_is_disabled_and_loader_supports_opt_in():
    assert not CandidateDetectorConfig().visible_foreground_identity_enabled
    assert config_from_dict({'visible_foreground_identity_enabled':True}).visible_foreground_identity_enabled


def test_weighted_shape_similarity_is_invariant_to_brightness_offset():
    a=np.random.default_rng(4).normal(size=(16,16)).astype(np.float32);w=np.full_like(a,.2);w[4:12,4:12]=1
    assert _weighted_similarity(a,a+7,w,.85)>.9999


def test_flat_shape_does_not_become_perfect_match():
    assert _weighted_similarity(np.zeros((16,16)),np.zeros((16,16)),np.ones((16,16)),.85)==0


def test_local_counterexamples_block_generic_foreground_boost():
    image,c,d,bank=ready();base=replace(bank.similarity(d),total=.4);proposal=replace(base,total=.7)
    with patch.object(bank,'similarity',return_value=base),patch('navmin.vision.processors.vt11.tracking.foreground_identity._best',return_value=(proposal,True)):
        result=compare_foreground_identity(image,c,d,bank,None)
    assert not result.used and result.similarity==base and result.reason=='FOREGROUND_NOT_DISTINCT'


def test_distinct_foreground_can_pass_with_bounded_local_counterexamples():
    image,c,d,bank=ready();base=replace(bank.similarity(d),total=.4)
    proposed=replace(base,total=.7);negative=replace(base,total=.6)
    with patch.object(bank,'similarity',return_value=base),patch('navmin.vision.processors.vt11.tracking.foreground_identity._best',side_effect=[(proposed,True),*[(negative,True)]*4]):
        result=compare_foreground_identity(image,c,d,bank,None)
    assert result.used and result.negative_margin>.09 and result.similarity==proposed


def test_insufficient_local_context_cannot_grant_a_boost():
    image,c,d,bank=ready();small=image[:130,:120];c=replace(c,bbox=RoiRect(0,0,100,100))
    base=replace(bank.similarity(d),total=.4);proposal=replace(base,total=.7)
    with patch.object(bank,'similarity',return_value=base),patch('navmin.vision.processors.vt11.tracking.foreground_identity._best',return_value=(proposal,True)):
        result=compare_foreground_identity(small,c,d,bank,None)
    assert not result.used and result.reason=='INSUFFICIENT_LOCAL_COUNTEREXAMPLES'


def test_foreground_comparison_is_readonly():
    image,c,d,bank=ready();original=image.copy();before=hashlib.sha256(pickle.dumps(bank,protocol=5)).hexdigest()
    compare_foreground_identity(image,c,d,bank,None)
    np.testing.assert_array_equal(image,original)
    assert hashlib.sha256(pickle.dumps(bank,protocol=5)).hexdigest()==before and c.area_px==900
