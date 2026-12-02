"""Experimental partial/blur-tolerant appearance scoring. Never accepts a target.

Four spatial bands must supply distributed evidence. Dropping the weakest band
allows one occluder, but cannot make one matching fragment sufficient.
"""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from navmin.vision.processors.vt11.tracking.motion_appearance import MotionAppearanceVerifier, AppearanceDecision, _crop


@dataclass(frozen=True)
class PartsDecision(AppearanceDecision):
    part_correlations: tuple = ()
    informative_parts: int = 0
    matching_parts: int = 0
    part_score: float = 0
    blur_width: int = 1
    blur_axis: str = 'none'
    reference_angle_deg: int = 0
    patch_sharpness: float = 0


def _correlations(candidate, reference, mask):
    # Each band is centred independently: background brightness is not identity.
    a=candidate.reshape(16,4,8).transpose(1,0,2).reshape(4,-1)
    b=reference.reshape(16,4,8).transpose(1,0,2).reshape(4,-1)
    w=(.10+.90*mask).reshape(16,4,8).transpose(1,0,2).reshape(4,-1)
    a=a-(a*w).sum(axis=1,keepdims=True)/w.sum(axis=1,keepdims=True)
    b=b-(b*w).sum(axis=1,keepdims=True)/w.sum(axis=1,keepdims=True)
    informative=(mask.reshape(16,4,8).transpose(1,0,2).reshape(4,-1)>.3).sum(axis=1)>=8
    energy_a=(a*a*w).sum(axis=1);energy_b=(b*b*w).sum(axis=1)
    denominator=np.sqrt(energy_a*energy_b)
    valid=informative&(energy_b>1e-3)
    corr=np.clip((a*b*w).sum(axis=1)/np.maximum(denominator,1e-9),-1,1)
    corr=np.where((energy_a>1e-3)&valid,corr,-1.)
    return corr,valid


class MotionPartsVerifier(MotionAppearanceVerifier):
    """Same trusted-reference and context gates, plus distributed part evidence.

    Synthetic blur/roll variants describe hypotheses, not new observations or
    learned viewpoints. Yaw/pitch, large rotations and severe blur remain open.
    """
    def __init__(self,config=None):
        super().__init__(config)
        self._variants={}
        self._part_cache={}

    def seal(self):
        super().seal()
        for ref in self.references:
            variants=[]
            for width,axis,angle in ((1,'none',0),(3,'x',0),(5,'x',0),(3,'y',0),(1,'none',-10),(1,'none',10)):
                image=ref.appearance.copy();mask=ref.mask.copy()
                if angle:
                    transform=cv2.getRotationMatrix2D((15.5,7.5),angle,1.)
                    image=cv2.warpAffine(image,transform,(32,16),borderMode=cv2.BORDER_REPLICATE)
                    mask=cv2.warpAffine(mask,transform,(32,16),borderMode=cv2.BORDER_CONSTANT)
                if width>1:image=cv2.blur(image,(width,1) if axis=='x' else (1,width))
                image.setflags(write=False);mask.setflags(write=False)
                variants.append((image,mask,width,axis,angle))
            self._variants[id(ref)]=tuple(variants)
            images=np.stack([v[0] for v in variants]);masks=np.stack([v[1] for v in variants])
            bands=lambda a:a.reshape(len(variants),16,4,8).transpose(0,2,1,3).reshape(len(variants),4,-1)
            weights=bands(.10+.90*masks);values=bands(images)
            norms=weights.sum(axis=2,keepdims=True)
            centered=values-(values*weights).sum(axis=2,keepdims=True)/norms
            energy=(centered**2*weights).sum(axis=2)
            valid=((bands(masks)>.3).sum(axis=2)>=8)&(energy>1e-3)
            self._part_cache[id(ref)]=(weights,norms,centered,energy,valid)
            for array in self._part_cache[id(ref)]:array.setflags(write=False)

    def _parts(self,patch,ref):
        image=cv2.cvtColor(cv2.resize(patch,(32,16),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
        image=(image-image.mean())/(image.std()+8.)
        variants=self._variants.get(id(ref),((ref.appearance,ref.mask,1,'none',0),))
        cached=self._part_cache.get(id(ref))
        if cached is None:
            raise RuntimeError('Part verifier must be sealed before scoring')
        weights,norms,centered,energy,valid=cached
        bands=image.reshape(16,4,8).transpose(1,0,2).reshape(1,4,-1)
        a=bands-(bands*weights).sum(axis=2,keepdims=True)/norms
        energy_a=(a*a*weights).sum(axis=2)
        corr=np.clip((a*centered*weights).sum(axis=2)/np.maximum(np.sqrt(energy_a*energy),1e-9),-1,1)
        corr=np.where((energy_a>1e-3)&valid,corr,-1.)
        counts=valid.sum(axis=1)
        # Four available bands drop one worst; three available use all three.
        robust=np.sort(np.where(valid,corr,-1.),axis=1)[:,-3:].mean(axis=1)
        scores=np.where(counts>=3,.5+.5*robust,0.)
        index=int(np.argmax(scores));_,_,width,axis,angle=variants[index]
        best=(float(scores[index]),tuple(float(x) for x in corr[index]),int(counts[index]),
              int(((corr[index]>=.45)&valid[index]).sum()),width,axis,angle)
        sharpness=float(np.mean(np.abs(np.diff(image,axis=1)))+np.mean(np.abs(np.diff(image,axis=0))))
        return best,sharpness

    def _similarity(self,patch,background,ref):
        global_score,features=super()._similarity(patch,background,ref)
        parts,_=self._parts(patch,ref)
        return .4*global_score+.6*parts[0],features

    def verify(self,frame,proposals):
        decisions=super().verify(frame,proposals)
        output=[]
        for d in decisions:
            if d.reference_index<0:
                output.append(PartsDecision(**d.__dict__));continue
            patch=_crop(frame,d.bbox)
            parts,sharpness=self._parts(patch,self.references[d.reference_index])
            score,correlations,count,matching,width,axis,angle=parts
            result=PartsDecision(**d.__dict__,part_correlations=correlations,informative_parts=count,
                matching_parts=matching,part_score=score,blur_width=width,blur_axis=axis,
                reference_angle_deg=angle,patch_sharpness=sharpness)
            if result.compatible and (count<3 or matching<3):
                result=replace(result,compatible=False,reason='INSUFFICIENT_DISTRIBUTED_PART_EVIDENCE')
            output.append(result)
        return tuple(output)
