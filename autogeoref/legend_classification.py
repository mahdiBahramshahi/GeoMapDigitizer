"""Classify a single reviewed sheet using its actual geological legend.

Latent color/texture groups never become user-facing geological classes.
Printed map-code evidence resolves same-color legend families where available.
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.cluster import MiniBatchKMeans
from skimage.segmentation import slic, watershed
from threadpoolctl import threadpool_limits

from .map_digitization import rgb_lab


def swatch_color(image, bbox):
    pixels=np.asarray(image.crop(tuple(bbox))).reshape(-1,3)
    if not len(pixels):raise ValueError('Empty source sample')
    bright=pixels[(pixels.max(1)>145)&(pixels.mean(1)>100)]
    # A genuinely dark geological swatch is valid; dark text on a light
    # swatch is excluded only when enough light background remains.
    if len(bright)>=.25*len(pixels):pixels=bright
    quantized=pixels.astype(np.int32)//12
    bins,counts=np.unique(quantized,axis=0,return_counts=True)
    dominant=bins[np.argmax(counts)]
    selected=pixels[np.all(quantized==dominant,axis=1)]
    return np.median(selected,axis=0).astype(int).tolist()


def calibrate_pale_fills(rgb, words, entries):
    """Measure pale printed fill variants beside readable map-code evidence."""
    for entry in entries:
        if entry['unit_key'] != 'gurpi':continue
        samples=[]
        for word in words:
            if word['unit_id']!=entry['unit_id']:continue
            l,t,r,b=map(int,word['bbox'])
            patch=rgb[max(0,t-12):min(rgb.shape[0],b+12),max(0,l-12):min(rgb.shape[1],r+12)]
            hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
            valid=(hsv[:,:,0]>97)&(hsv[:,:,0]<117)&(hsv[:,:,1]>5)&(patch[:,:,0]>180)
            values=patch[valid]
            if len(values)>=12:samples.append(np.median(values,axis=0).astype(int).tolist())
        entry['map_color_prototypes']=samples


def code_key(text):
    text=unicodedata.normalize('NFKC',str(text or '')).translate(str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789'))
    return re.sub(r'[^A-Za-z0-9\u0600-\u06ff]','',text)


def match_unit_code(text, entries):
    """Keep digits and exact case; use case-insensitive OCR only if unique."""
    key=code_key(text)
    if not key:return None
    exact=set();folded=set()
    for entry in entries:
        codes=[entry.get('code_latex') or entry.get('code_raw')]+entry.get('map_code_aliases',[])
        for code in codes:
            if not code:continue
            candidate=code_key(code)
            if candidate==key:exact.add(entry['unit_id'])
            if candidate.casefold()==key.casefold():folded.add(entry['unit_id'])
    if len(exact)==1:return next(iter(exact))
    if not exact and len(folded)==1:return next(iter(folded))
    return None


def read_code_evidence(rgb, entries, output_dir):
    """OCR small black unit codes separately from the colored scan background."""
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    raw_path=output_dir/'map_code_words.json'
    identity=hashlib.sha256(rgb.tobytes()+json.dumps([(e['unit_id'],e.get('code_raw'),e.get('code_latex'),e.get('map_code_aliases')) for e in entries],sort_keys=True).encode()+b'ocr-codes-v3').hexdigest()
    if raw_path.is_file():
        previous=json.loads(raw_path.read_text())
        if isinstance(previous,dict) and previous.get('input_signature')==identity:return previous['words']
    by_key={e['unit_key']:e['unit_id'] for e in entries}
    aliases={}
    if 'agha_jari' in by_key:aliases['al']=by_key['agha_jari']
    if 'dariyan_fahliyan' in by_key:aliases.update({code:by_key['dariyan_fahliyan'] for code in ('drfa','dtfa','drf')})
    # Remove colored fills. This is OCR evidence only; original pixels remain intact.
    binary=np.where((rgb.max(2)<155)&(rgb.min(2)<115),0,255).astype(np.uint8)
    words=[]; height,width=binary.shape
    for top in range(0,height,850):
        for left in range(0,width,850):
            patch=Image.fromarray(binary[top:min(top+1050,height),left:min(left+1050,width)])
            patch=patch.resize((patch.width*2,patch.height*2),Image.Resampling.LANCZOS)
            path=output_dir/f'codes_{left}_{top}.png';patch.save(path)
            result=subprocess.run(['tesseract',str(path),'stdout','-l','eng','--psm','11','-c','tessedit_create_tsv=1','-c','tessedit_create_txt=0'],capture_output=True,timeout=120,check=True)
            tsv=path.with_suffix('.tsv');tsv.write_bytes(result.stdout)
            for row in csv.DictReader(result.stdout.decode().splitlines(),delimiter='\t',quoting=csv.QUOTE_NONE):
                if row.get('level')!='5' or float(row['conf'])<40:continue
                x,y,w,h=[int(row[k])/2 for k in ('left','top','width','height')]
                if not (4<=h<=22 and 3<=w<=100):continue
                text=row['text'];unit_id=match_unit_code(text,entries)
                if unit_id is None:unit_id=aliases.get(code_key(text).casefold())
                if unit_id is None:continue
                bbox=[left+x,top+y,left+x+w,top+y+h]
                if any(np.linalg.norm(np.array([bbox[0],bbox[1]])-np.array(v['bbox'][:2]))<8 for v in words):continue
                words.append({'text':text,'unit_id':unit_id,'bbox':bbox,'ocr_score':float(row['conf'])})
    raw_path.write_text(json.dumps({'input_signature':identity,'words':words},ensure_ascii=False,indent=2))
    return words


def classify_legend_units(rgb, mask, entries, *, min_island_pixels=24, ink_policy='asmari'):
    """Unsupervised micro-clusters, source-legend assignment, spatial cleanup."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    blackhat=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
    source_hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    # Pale cyan drainage/flood hatching has little gray contrast, so a blackhat
    # alone leaves it behind and mistakes it for pale-blue geological fill.
    cyan_ink=((source_hsv[:,:,0]>75)&(source_hsv[:,:,0]<96)&(source_hsv[:,:,1]>8)&mask)
    pale_blue_ink=((source_hsv[:,:,0]>75)&(source_hsv[:,:,0]<120)&(source_hsv[:,:,1]>8)
                   &(rgb.min(2)>170)&(blackhat>5)&mask)
    if ink_policy not in ('asmari','conservative'):
        raise ValueError('Unknown ink policy')
    # The Asmari cyan-ink rule must not erase a cyan geological unit on a
    # different sheet. Other maps opt in only after source-specific review.
    selected_ink=(blackhat>22)
    if ink_policy=='asmari':selected_ink|=cyan_ink|pale_blue_ink
    ink=(selected_ink&mask).astype(np.uint8)*255
    cleaned=cv2.inpaint(rgb,ink,3,cv2.INPAINT_TELEA)
    cleaned=cv2.medianBlur(cleaned,5);cleaned[~mask]=255
    labs=rgb_lab(cleaned)
    # Match the paper/print appearance, not text pixels or arbitrary cluster IDs.
    active=[e for e in entries if not e.get('spectral_parent')]
    references=[rgb_lab(np.array([[e['color_rgb']]+e.get('map_color_prototypes',[])],np.uint8))[0] for e in active]
    weights=np.array([.85,1.,1.15],np.float32)
    print('Learning local color groups inside the map',flush=True)
    stride=max(1,int(np.sqrt(mask.sum()/60000)))
    training=labs[::stride,::stride][mask[::stride,::stride]]
    with threadpool_limits(limits=2):
        group_count=min(80,len(np.unique(np.round(training,1),axis=0)))
        latent=MiniBatchKMeans(n_clusters=group_count,random_state=42,n_init=3,batch_size=4096).fit(training)
        # These are analysis groups only; geology IDs always refer to the legend.
        latent_ids=latent.predict(labs.reshape(-1,3)).reshape(mask.shape)
    center_dist=np.stack([np.linalg.norm((latent.cluster_centers_[:,None]-variants[None])*weights,axis=2).min(1) for variants in references],axis=-1)
    # Per-pixel distances retain narrow units lost by large superpixels.
    distances=np.stack([np.minimum.reduce([np.linalg.norm((labs-r)*weights,axis=2) for r in variants]) for variants in references],axis=-1)
    distances=.7*distances+.3*center_dist[latent_ids]
    winners=distances.argmin(2)
    ids=np.array([e['unit_id'] for e in active],np.uint16)
    labels=ids[winners];labels[~mask]=0
    sorted_dist=np.partition(distances,min(1,len(active)-1),axis=2)
    margin=sorted_dist[:,:,1]-sorted_dist[:,:,0] if len(active)>1 else np.full(mask.shape,np.inf,np.float32)
    del distances,sorted_dist
    # Only small isolated ink remnants are filled. Narrow continuous formations survive.
    remove=np.zeros(mask.shape,bool)
    for unit_id in ids:
        components,n=ndi.label(labels==unit_id)
        sizes=np.bincount(components.ravel());tiny=sizes<min_island_pixels;tiny[0]=False
        remove|=tiny[components]
    if remove.any() and (mask&~remove).any():
        _,indices=ndi.distance_transform_edt(remove,return_indices=True)
        labels[remove]=labels[indices[0][remove],indices[1][remove]]
    # Fine pale-blue flood/stream ink on white paper is an overlay, not a
    # Gurpi outcrop. Retain broad and narrow-but-filled geological ribbons.
    by_key={e['unit_key']:e for e in entries}
    if ink_policy=='asmari' and 'gurpi' in by_key:
        blue_id=by_key['gurpi']['unit_id']
        blue=labels==blue_id
        components,n=ndi.label(blue)
        thickness=ndi.distance_transform_edt(blue)
        maxima=np.asarray(ndi.maximum(thickness,components,np.arange(n+1)))
        counts=np.bincount(components.ravel())
        reject=(maxima<2.3)&(counts<1500);reject[0]=False
        thin=reject[components]
        if thin.any():
            _,index=ndi.distance_transform_edt(thin,return_indices=True)
            labels[thin]=labels[index[0][thin],index[1][thin]]
    return labels,cleaned,margin,{'method':'unsupervised color groups + measured source-legend classes; no cluster names exported',
        'latent_group_count':group_count,'legend_spectral_classes':len(active),'class_count':len(entries),
        'small_island_limit_pixels':min_island_pixels,'accuracy_measured':False}


def resolve_shared_colors(labels, words, entries, cleaned):
    """Use printed map codes only within their same-color geological family."""
    by_key={e['unit_key']:e for e in entries}; accepted=[]
    lab=rgb_lab(cleaned)
    for e in entries:
        parent=e.get('spectral_parent')
        if not parent:continue
        base=by_key[parent]['unit_id'];family=labels==base
        candidates=[]
        for word in words:
            if word['unit_id'] not in (base,e['unit_id']):continue
            l,t,r,b=word['bbox'];x,y=int((l+r)/2),int((t+b)/2)
            if not(0<=y<labels.shape[0] and 0<=x<labels.shape[1]):continue
            y0,y1=max(0,y-15),min(labels.shape[0],y+16);x0,x1=max(0,x-15),min(labels.shape[1],x+16)
            yy,xx=np.nonzero(family[y0:y1,x0:x1])
            if not len(xx):continue
            j=np.argmin((xx+x0-x)**2+(yy+y0-y)**2)
            candidates.append((word,xx[j]+x0,yy[j]+y0))
        if not any(v[0]['unit_id']==e['unit_id'] for v in candidates):continue
        # Components preserve contact gaps; code-less components retain their parent ID.
        components,n=ndi.label(ndi.binary_closing(family,iterations=3))
        for component in set(components[y,x] for _,x,y in candidates):
            if not component:continue
            local=[v for v in candidates if components[v[2],v[1]]==component]
            if not any(v[0]['unit_id']==e['unit_id'] for v in local):continue
            active_mask=(components==component)&family
            markers=np.zeros(labels.shape,np.int32)
            for word,x,y in local:
                markers[y,x]=word['unit_id'];accepted.append(word)
            propagation=watershed(np.zeros(labels.shape,np.float32),markers,mask=components==component)
            labels[active_mask]=propagation[active_mask]
    return labels,accepted
