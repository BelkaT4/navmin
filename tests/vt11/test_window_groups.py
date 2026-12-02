from dataclasses import replace
from types import SimpleNamespace
from navmin.vision.processors.vt11.acquisition.candidate_detector import Candidate,CandidateDetectorConfig,config_from_dict
from navmin.vision.processors.vt11.acquisition.roi import RoiRect
from navmin.vision.processors.vt11.tracking.window_groups import group_window_scores


GROUP=(100,'REGISTERED_DIFFERENCE',95,90,80,30)


def score(x=150,y=120,value=.6,group=GROUP,channel='WINDOW_RECONSTRUCTION',geometry=1.):
    c=Candidate(1,RoiRect(x-50,y-20,100,40),x,y,100,0,0,0,1,0,0,
        detection_channel=channel,window_geometry_ratio=geometry,window_group=group)
    return SimpleNamespace(candidate=c,total_score=value)


def test_grouping_flag_is_disabled_by_default():
    assert not CandidateDetectorConfig().visible_window_grouping_enabled
    assert config_from_dict({'visible_window_grouping_enabled':True}).visible_window_grouping_enabled


def test_same_registered_seed_views_keep_best_identity_rank_not_input_order():
    weak=score(value=.6);strong=score(157,125,.7)
    result,trace=group_window_scores([weak,strong],1880)
    assert result==[strong] and len(trace)==1


def test_normal_rival_is_preserved_even_with_matching_group_and_rectangle():
    normal=score(value=.8,channel='NORMAL');window=score()
    result,trace=group_window_scores([normal,window],1880)
    assert result==[normal,window] and not trace


def test_distinct_registered_regions_are_preserved():
    a=score();b=score(153,120,group=(100,'REGISTERED_DIFFERENCE',98,90,80,30))
    result,trace=group_window_scores([a,b],1880)
    assert len(result)==2 and not trace


def test_distinct_proposals_with_same_extent_are_preserved():
    a=score(group=(*GROUP,0));b=score(153,120,group=(*GROUP,1))
    assert len(group_window_scores([a,b],1880)[0])==2


def test_distinct_image_peaks_in_one_seed_remain_competitors():
    a=score();b=score(175,120)
    assert len(group_window_scores([a,b],1880)[0])==2


def test_unknown_group_or_ordinary_geometry_is_not_collapsed():
    for group,geometry in ((None,1.),(GROUP,None)):
        a=score(group=group,geometry=geometry);b=score(153,120,group=group,geometry=geometry)
        assert len(group_window_scores([a,b],1880)[0])==2


def test_grouping_does_not_merge_transitive_chains():
    a=score(150,value=.8);b=score(158,value=.7);c=score(166,value=.6)
    result,trace=group_window_scores([a,b,c],1880)
    assert result==[a,c] and len(trace)==1
