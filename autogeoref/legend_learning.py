"""Learn color and local print texture from THIS scan's legend swatches.

There are no map names, formation IDs, hand-drawn regions, or checkpoint
coordinates in the classifier. Tree vote margins are not calibrated accuracy.
"""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from .map_digitization import rgb_lab
from .legend_classification import classify_legend_units,swatch_color


def source_features(rgb):
    rgb=np.asarray(rgb,dtype=np.uint8)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    blackhat=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
    neutral=((rgb.max(2).astype(int)-rgb.min(2))<25)&(gray<130)&(blackhat>24)
    # Colored hatch ink is evidence, not neutral text to erase.
    clean=cv2.inpaint(rgb,neutral.astype(np.uint8)*255,3,cv2.INPAINT_TELEA)
    lab=rgb_lab(clean)
    channels=[lab,rgb_lab(cv2.medianBlur(clean,7))]
    for size in (9,19):
        mean=cv2.blur(lab,(size,size))
        deviation=np.sqrt(np.maximum(0,cv2.blur(lab**2,(size,size))-mean**2))
        channels.extend([mean,deviation])
    channels.append(cv2.blur(neutral.astype(np.float32),(15,15))[...,None])
    return np.concatenate(channels,axis=2).astype(np.float32),clean,neutral


def classify_source_legend(image,rgb,mask,entries,pixel_transform,*,trees=80,ink_policy='conservative'):
    entries=[dict(entry) for entry in entries]
    for entry in entries:
        entry.setdefault('unit_key','unit_'+str(entry['unit_id']))
        if 'color_rgb' not in entry:entry['color_rgb']=swatch_color(image,entry['sample_bbox'])
    # Color handles homogeneous formations well. A texture-only classifier can
    # turn neutral road/text footprints into invented pale formations. Keep
    # the color solution and require source-supported colored-pattern evidence
    # before allowing a learned override.
    labels,clean,margin,baseline=classify_legend_units(rgb,mask,entries,ink_policy=ink_policy)
    active=[entry for entry in entries if not entry.get('spectral_parent')]
    scale=1/abs(pixel_transform.a)
    rng=np.random.default_rng(42);training=[];targets=[];sample_counts={};patterns={}
    for entry in active:
        patch=image.crop(tuple(entry['sample_bbox'])).convert('RGB')
        patch=patch.resize((max(9,round(patch.width*scale)),max(9,round(patch.height*scale))),Image.Resampling.LANCZOS)
        pixels=np.asarray(patch);count=0
        hsv=cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV)
        white=float((pixels.min(2)>230).mean())
        colored=float(((hsv[...,1]>80)&(hsv[...,2]>80)).mean())
        if white>.20 and .12<colored<.80:
            hue=((hsv[...,0].astype(int)+15)%180)//30
            counts=[float(((hue==sector)&(hsv[...,1]>80)&(hsv[...,2]>80)).mean()) for sector in range(6)]
            ink_pixels=pixels[(hsv[...,1]>80)&(hsv[...,2]>80)]
            color=np.median(ink_pixels,axis=0).astype(int)
            patterns[entry['unit_id']]={'white_fraction':white,'colored_fraction':colored,'hue_sector':int(np.argmax(counts)),
                                         'pattern_color':'#'+''.join(f'{v:02x}' for v in color),
                                         'display_hatch':'---','display_note':'Generic line motif for a source-detected colored pattern; not exact hatch reconstruction'}
        for gain in (.96,1.,1.04):
            augmented=np.clip(pixels.astype(float)*gain,0,255).astype(np.uint8)
            features,_,_=source_features(augmented)
            # Exclude swatch frame pixels; reflected local windows remain
            # entirely within the source sample even for narrow columns.
            interior=features[3:-3,3:-3].reshape(-1,features.shape[2])
            selected=interior[rng.choice(len(interior),min(500,len(interior)),replace=False)]
            training.append(selected);targets.extend([entry['unit_id']]*len(selected));count+=len(selected)
        sample_counts[entry['unit_id']]=count
    if not active:raise ValueError('No source legend training samples')
    model=ExtraTreesClassifier(n_estimators=trees,max_depth=20,min_samples_leaf=3,
                              class_weight='balanced',random_state=42,n_jobs=2)
    print('Learning color and print texture from source legend samples',flush=True)
    with threadpool_limits(limits=2):model.fit(np.concatenate(training),targets)
    features,_,_=source_features(rgb)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);hue=((hsv[...,0].astype(int)+15)%180)//30
    white=cv2.blur((rgb.min(2)>230).astype(np.float32),(19,19))
    allowed={}
    for unit_id,pattern in patterns.items():
        fraction=cv2.blur(((hue==pattern['hue_sector'])&(hsv[...,1]>80)&(hsv[...,2]>80)).astype(np.float32),(19,19))
        allowed[unit_id]=(white>.40*pattern['white_fraction'])&(fraction>.50*pattern['colored_fraction'])&mask
    eligible=np.logical_or.reduce(list(allowed.values())) if allowed else np.zeros(mask.shape,bool)
    overrides=0
    for top in range(0,len(rgb),100):
        block=features[top:top+100];selected=eligible[top:top+100]
        if not selected.any():continue
        probabilities=model.predict_proba(block[selected]);winner=probabilities.argmax(1)
        predicted=model.classes_[winner];probability=probabilities.max(1)
        current=labels[top:top+100];updated=current[selected].copy()
        for unit_id in patterns:
            keep=(predicted==unit_id)&(probability>=.45)&allowed[unit_id][top:top+100][selected]
            overrides+=int(np.sum(keep&(updated!=unit_id)));updated[keep]=unit_id
        current[selected]=updated
    labels[~mask]=0
    report={'method':'Source color classification plus source-trained ExtraTrees for evidence-gated colored print textures',
            'training_source':'source swatches only; no map checkpoints or hand-labelled map regions',
            'features':19,'trees':trees,'random_seed':42,'training_samples':sample_counts,
            'colored_pattern_source_models':patterns,'texture_override_pixels':overrides,'color_baseline':baseline,
            'class_count':len(entries),'legend_spectral_classes':len(active),
            'margin_measure':'weighted Lab color distance margin; tree votes are not calibrated confidence',
            'accuracy_measured':False}
    return labels,clean,margin,report
