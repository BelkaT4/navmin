import hashlib
from types import SimpleNamespace
import numpy as np
import cv2
import pytest
from navmin.vision.processors.vt11.tracking.motion_appearance import MotionAppearanceVerifier,MotionAppearanceConfig


BOX=(260,180,80,40)


def scene(second=None,brightness=0):
    frame=np.full((400,640,3),160,np.uint8)
    def body(cx,cy):
        cv2.rectangle(frame,(cx-12,cy-9),(cx+12,cy+9),(30,30,30),-1)
        cv2.line(frame,(cx-31,cy-5),(cx+30,cy+5),(45,45,45),3)
        cv2.circle(frame,(cx-28,cy-5),4,(75,75,75),-1)
        cv2.circle(frame,(cx+27,cy+5),4,(65,65,65),-1)
        cv2.rectangle(frame,(cx-4,cy-7),(cx+3,cy-2),(90,90,90),-1)
    body(300,200)
    if second is not None:body(*second)
    return np.clip(frame.astype(np.int16)+brightness,0,255).astype(np.uint8)


def proposal(x=300,y=200,supported=True,track=1):
    return SimpleNamespace(track_id=track,center=(x,y),bbox=(x-40,y-20,80,40),temporally_supported=supported)


def verifier():
    gate=MotionAppearanceVerifier()
    assert gate.add_reference(scene(),BOX,trusted=True)
    gate.seal();return gate


def test_reference_requires_explicit_trust_and_rejects_flat_region():
    gate=MotionAppearanceVerifier()
    assert not gate.add_reference(scene(),BOX)
    assert not gate.add_reference(np.full((400,640,3),160,np.uint8),BOX,trusted=True)
    result=gate.verify(scene(),[proposal()])
    assert not result[0].compatible and result[0].reason=='NO_TRUSTED_REFERENCE'


def test_clean_target_matches_but_is_never_confirmed():
    result=verifier().verify(scene(),[proposal()])
    assert result[0].compatible,result
    assert result[0].target_score>.9 and not result[0].confirmed


def test_high_appearance_alone_cannot_replace_temporal_support():
    result=verifier().verify(scene(),[proposal(supported=False)])
    assert result[0].target_score>.9 and not result[0].compatible
    assert result[0].reason=='MOTION_NOT_TEMPORALLY_SUPPORTED'


def test_similar_competing_target_rejects_unique_identity_claim():
    image=scene(second=(470,200))
    result=verifier().verify(image,[proposal(),proposal(470,200,track=2)])
    assert len(result)==2 and not any(d.compatible for d in result)
    assert all(d.reason=='COMPETING_OBJECT_TOO_SIMILAR' for d in result)


def test_same_target_in_background_sample_rejects_local_discrimination():
    result=verifier().verify(scene(second=(428,200)),[proposal()])
    assert not result[0].compatible
    assert result[0].reason=='BACKGROUND_TOO_SIMILAR'


def test_a_different_vertical_structure_is_not_accepted():
    image=np.full((400,640,3),160,np.uint8)
    cv2.line(image,(300,170),(300,230),(30,30,30),6)
    result=verifier().verify(image,[proposal()])
    assert not any(d.compatible for d in result)


def test_moderate_global_brightness_shift_preserves_match():
    result=verifier().verify(scene(brightness=18),[proposal()])
    assert result[0].compatible,result


def test_sealed_reference_and_input_images_are_immutable():
    image=scene();original=image.copy();gate=MotionAppearanceVerifier()
    assert gate.add_reference(image,BOX,trusted=True)
    gate.seal()
    def digest():
        ref=gate.references[0]
        return hashlib.sha256(b''.join(a.tobytes() for a in (ref.mask,ref.contrast,ref.appearance,ref.histogram))).hexdigest()
    before=digest();gate.verify(image,[proposal()]);np.testing.assert_array_equal(image,original)
    image[:]=0
    assert digest()==before and not gate.add_reference(scene(),BOX,trusted=True)
    with pytest.raises(ValueError):gate.references[0].mask[:]=0


def test_tiny_frame_with_no_background_context_fails_closed():
    gate=verifier();image=scene()[175:225,255:345]
    result=gate.verify(image,[proposal(45,25)])
    assert not any(d.compatible for d in result)


def test_overlapping_unstable_fragment_cannot_hide_a_stable_hypothesis():
    result=verifier().verify(scene(),[proposal(supported=False,track=2),proposal(track=1)])
    assert len(result)==1 and result[0].track_id==1 and result[0].compatible


@pytest.mark.parametrize('config',[MotionAppearanceConfig(min_score=-.1),MotionAppearanceConfig(scales=(0,)),MotionAppearanceConfig(min_background_samples=0)])
def test_invalid_configuration_rejected(config):
    with pytest.raises(ValueError):MotionAppearanceVerifier(config)


from navmin.vision.processors.vt11.tracking.motion_parts import MotionPartsVerifier


def parts_verifier():
    gate=MotionPartsVerifier()
    assert gate.add_reference(scene(),BOX,trusted=True)
    gate.seal();return gate


def test_parts_clean_target_and_moderate_blur_remain_unconfirmed():
    gate=parts_verifier()
    for kernel in (1,7):
        image=cv2.blur(scene(),(kernel,1))
        result=gate.verify(image,[proposal()])
        assert result[0].compatible,result
        assert result[0].matching_parts>=3 and not result[0].confirmed


def test_parts_one_occluded_band_can_be_ignored():
    gate=parts_verifier();image=scene()
    image[180:220,260:280]=160
    result=gate.verify(image,[proposal()])
    assert result[0].compatible,result
    assert result[0].matching_parts>=3


def test_parts_one_surviving_fragment_is_insufficient():
    image=scene();image[180:220,280:340]=160
    result=parts_verifier().verify(image,[proposal()])
    assert not any(d.compatible for d in result)


def test_parts_identical_competitors_and_temporal_gap_fail_closed():
    gate=parts_verifier()
    result=gate.verify(scene(second=(470,200)),[proposal(),proposal(470,200,track=2)])
    assert not any(d.compatible for d in result)
    assert not gate.verify(scene(),[proposal(supported=False)])[0].compatible


def test_parts_synthetic_variants_are_readonly_and_not_learned():
    gate=parts_verifier()
    before=[(id(ref),ref.appearance.tobytes()) for ref in gate.references]
    image=scene();original=image.copy()
    gate.verify(image,[proposal()])
    assert before==[(id(ref),ref.appearance.tobytes()) for ref in gate.references]
    np.testing.assert_array_equal(image,original)
    for variants in gate._variants.values():
        for ref,mask,*_ in variants:
            assert not ref.flags.writeable and not mask.flags.writeable
    assert not gate.add_reference(image,BOX,trusted=True)


def test_parts_flat_patch_and_vertical_structure_are_rejected():
    gate=parts_verifier();flat=np.full((400,640,3),160,np.uint8)
    assert not any(d.compatible for d in gate.verify(flat,[proposal()]))
    cv2.line(flat,(300,170),(300,230),(30,30,30),6)
    assert not any(d.compatible for d in gate.verify(flat,[proposal()]))


def test_parts_vectorized_scores_match_independent_scalar_calculation():
    from navmin.vision.processors.vt11.tracking.motion_parts import _correlations
    gate=parts_verifier();ref=gate.references[0]
    for width in (1,7,15):
        image=cv2.blur(scene(),(width,1));patch=image[180:220,260:340]
        normalized=cv2.cvtColor(cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
        normalized=(normalized-normalized.mean())/(normalized.std()+8.)
        scores=[]
        for reference,mask,*_ in gate._variants[id(ref)]:
            corr,valid=_correlations(normalized,reference,mask)
            values=corr[valid]
            scores.append(.5+.5*float(np.mean(np.sort(values)[-3:])) if len(values)>=3 else 0.)
        actual,_=gate._parts(patch,ref)
        assert actual[0]==pytest.approx(max(scores),abs=1e-6)


from navmin.vision.processors.vt11.tracking.motion_residual import MotionResidualVerifier,build_residual_mask


def residual_observation(frame=2,reference=1,valid=True,roi=(100,100,440,250),matrix=((1,0,0),(0,1,0))):
    pair=SimpleNamespace(background_valid=valid,transform=matrix,roi=roi,reference_frame=reference,dt_s=.1)
    return SimpleNamespace(frame_index=frame,pairs=[pair])


def residual_verifier():
    gate=MotionResidualVerifier();assert gate.add_reference(scene(),BOX,trusted=True)
    gate.seal();return gate


def prepare_residual(gate,current):
    previous=cv2.warpAffine(scene(),np.float32([[1,0,-14],[0,1,0]]),(640,400),borderValue=(160,160,160))
    gate.prepare_motion_evidence(current,residual_observation(),{1:previous})


def test_residual_registered_static_background_is_suppressed_and_roi_coordinates_are_local():
    rng=np.random.default_rng(812);old=rng.integers(0,256,(400,640),dtype=np.uint8)
    current=cv2.warpAffine(old,np.float32([[1,0,5],[0,1,3]]),(640,400))
    obs=residual_observation(matrix=((1,0,5),(0,1,3)))
    mask=build_residual_mask(current,obs,{1:old})
    assert mask.weights is not None and np.count_nonzero(mask.weights)==0
    current[190:215,290:320]=0
    mask=build_residual_mask(current,obs,{1:old})
    assert mask.weights[95:110,195:215].max()>.5
    assert not mask.weights.flags.writeable


def test_residual_missing_invalid_future_or_stale_pair_never_creates_evidence():
    for obs,history in ((residual_observation(valid=False),{1:scene()}),
                        (residual_observation(),{}),
                        (residual_observation(reference=2),{2:scene()})):
        mask=build_residual_mask(scene(),obs,history)
        assert mask.weights is None
    obs=residual_observation();obs.pairs[0].dt_s=.6
    assert build_residual_mask(scene(),obs,{1:scene()}).weights is None


def test_residual_clean_target_matches_without_modifying_input_or_reference():
    gate=residual_verifier();image=scene();before=image.copy()
    ref=gate.references[0].appearance.tobytes();prepare_residual(gate,image)
    result=gate.verify(image,[proposal()])
    assert result[0].compatible and not result[0].confirmed,result
    assert result[0].motion_pixels>=12 and result[0].motion_coverage>=.10
    np.testing.assert_array_equal(image,before)
    assert gate.references[0].appearance.tobytes()==ref


def test_residual_context_is_single_use_and_bound_to_exact_frame():
    gate=residual_verifier();image=scene();prepare_residual(gate,image)
    assert not gate.verify(image.copy(),[proposal()])[0].compatible
    assert gate.verify(image,[proposal()])[0].reason=='MOTION_MASK_NOT_PREPARED_FOR_FRAME'
    prepare_residual(gate,image);gate.verify(image,[proposal()])
    assert not gate.verify(image,[proposal()])[0].compatible


def test_residual_does_not_claim_static_or_unsupported_target():
    gate=residual_verifier();image=scene()
    gate.prepare_motion_evidence(image,residual_observation(),{1:image.copy()})
    assert gate.verify(image,[proposal()])[0].reason=='INSUFFICIENT_RESIDUAL_IN_TARGET_WINDOW'
    prepare_residual(gate,image)
    assert gate.verify(image,[proposal(supported=False)])[0].reason=='MOTION_NOT_TEMPORALLY_SUPPORTED'


def test_residual_static_background_copy_is_compared_with_same_candidate_pattern():
    gate=residual_verifier();image=scene(second=(428,200))
    prepare_residual(gate,image)
    result=gate.verify(image,[proposal()])
    assert not result[0].compatible and result[0].reason=='BACKGROUND_TOO_SIMILAR',result
    assert result[0].background_score>.9


def test_residual_identical_competitors_are_not_unique_identity():
    gate=residual_verifier();image=scene(second=(470,200));prepare_residual(gate,image)
    result=gate.verify(image,[proposal(),proposal(470,200,track=2)])
    assert not any(d.compatible for d in result)


def test_residual_evidence_outside_registered_roi_cannot_be_used():
    gate=residual_verifier();image=scene();prepare_residual(gate,image)
    result=gate.verify(image,[proposal(70,70)])
    assert not result[0].compatible


def test_residual_two_lags_suppress_a_displaced_old_silhouette():
    current=scene()
    def shifted(dx):
        return cv2.warpAffine(current,np.float32([[1,0,dx],[0,1,0]]),(640,400),borderValue=(160,160,160))
    observation=residual_observation()
    first=observation.pairs[0]
    second=SimpleNamespace(**first.__dict__);second.reference_frame=0;second.dt_s=.2
    history={1:shifted(-40),0:shifted(-80)}
    single=build_residual_mask(current,observation,history)
    observation.pairs.append(second)
    combined=build_residual_mask(current,observation,history)
    assert single.weights[100,160]>.5
    assert combined.weights[100,160]<.1
    assert combined.weights[100,200]>.5
    assert combined.reference_frames==(1,0)


def test_residual_preparation_error_clears_old_mask_and_diagnostic_summary(monkeypatch):
    gate=residual_verifier();image=scene();prepare_residual(gate,image)
    assert gate.last_evidence_summary is not None
    def fail(*args):raise RuntimeError('test mask failure')
    monkeypatch.setattr('navmin.vision.processors.vt11.tracking.motion_residual.build_residual_mask',fail)
    with pytest.raises(RuntimeError):prepare_residual(gate,image)
    assert gate.last_evidence_summary is None
    assert gate.verify(image,[proposal()])[0].reason=='MOTION_MASK_NOT_PREPARED_FOR_FRAME'
