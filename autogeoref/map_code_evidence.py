"""Bind automatic map-code observations to one scan and one source dictionary.

Reader caches contain model observations, not expert-verified geological labels.
Importing them is local and never sends an image to an external service.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .legend_extraction import image_identity


def code_key(text):
    return re.sub('[^a-z0-9]', '', str(text).casefold())


def dictionary_signature(entries):
    values=sorted((e['unit_id'],e['code_raw'],e.get('code_latex')) for e in entries)
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def component_code(reading,entries):
    """Reconcile separately read base/sub/superscripts, retaining all digits."""
    if reading.get('uncertain'):return None
    base=reading.get('base') or '';upper=reading.get('upper') or '';lower=reading.get('lower') or ''
    variants={base+lower+upper,base+upper+lower}
    if lower and base.endswith(lower):variants.add(base+upper)
    if upper and base.endswith(upper):variants.add(base+lower)
    matches={e['code_raw'] for e in entries if code_key(e['code_raw']) in {code_key(v) for v in variants}}
    return next(iter(matches)) if len(matches)==1 else None


def native_variants(text):
    key=code_key(text);variants={key}
    if key.startswith(('o','0','a')):variants.add('q'+key[1:])
    return variants


def merge_readings(entries,observations,normalized,context,components,fonts,math_fonts):
    bycode={e['code_raw']:e for e in entries};records=[dict(r) for r in context]
    for record in records:
        reading=components.get(record.get('proposal_id'))
        record['reader']='context OCR'
        if reading is not None:
            record['code']=component_code(reading,entries)
            record['accepted']=record['code'] is not None
            record['reader']='isolated glyph component OCR'
    def near(center,record,radius=15):
        return np.linalg.norm(np.array(center)-np.array(record['center']))<radius
    for observation in normalized:
        text=observation['candidates'][0]['text'];key=code_key(text);variants=native_variants(text)
        for value in list(variants):
            if value.startswith('q'):variants.add(value.replace('9','g').replace('5','s'))
        exact=[c for c in bycode if code_key(c) in variants]
        # Only an unambiguous two-letter geological base can complete a
        # clipped script. No arbitrary edit-distance match to formation names.
        if len(exact)!=1:
            prefix=[c for c in bycode if len(key)>=2 and len(key)<=len(code_key(c))+1 and key[:2]==code_key(c)[:2]]
            if len(prefix)==1 and key.startswith(('mp','ej')):exact=prefix
        if len(exact)!=1:continue
        l,t,r,b=observation['bbox'];center=[(l+r)/2,(t+b)/2]
        if any(near(center,q) for q in records if q.get('accepted')):continue
        records.append(dict(code=exact[0],bbox=observation['bbox'],center=center,raw_texts=[text],accepted=True,reader='normalized native OCR'))
    for record in fonts:
        raw=code_key(record['raw']);target=code_key(record['code'])
        compatible=raw.startswith(target[:1]) or (raw.startswith('o') and target.startswith('q'))
        if not compatible or record['score']<.77:continue
        if len(raw)>=3 and len(target)>=3 and raw[:2]!=target[:2] and not (raw[0]=='o' and target[0]=='q' and raw[1:2]==target[1:2]):continue
        l,t,r,b=record['bbox'];center=[(l+r)/2,(t+b)/2]
        records=[q for q in records if not near(center,q)]
        records.append(dict(record,center=center,accepted=True,raw_texts=[record['raw']],reader='source font template'))
    for record in math_fonts:
        entry=bycode.get(record['code'])
        if entry is None:continue
        if not (record['score']>.67 or ('^' in (entry.get('code_latex') or '') and record['score']>.57)):continue
        l,t,r,b=record['bbox'];center=[(l+r)/2,(t+b)/2]
        if any(near(center,q) for q in records if q.get('accepted')):continue
        records.append(dict(record,center=center,accepted=True,raw_texts=[record['code']],reader='full mathematical source-font template'))
    all_observations=observations+normalized
    for record in records:
        record['native_corroboration']=any(
            near([(o['bbox'][0]+o['bbox'][2])/2,(o['bbox'][1]+o['bbox'][3])/2],record,18)
            and any(code_key(record.get('code')) in native_variants(c['text']) for c in o['candidates'])
            for o in all_observations)
    return records


def validate_bundle(bundle,source_sha256,entries,size):
    if bundle.get('schema')!='map-code-evidence-1':raise ValueError('Unsupported map-code evidence schema')
    if bundle.get('image_sha256')!=source_sha256:raise ValueError('Map-code evidence belongs to a different source image')
    if bundle.get('dictionary_signature')!=dictionary_signature(entries):raise ValueError('Map-code evidence dictionary differs from the current legend')
    if list(bundle.get('source_size',[]))!=list(size):raise ValueError('Map-code evidence image dimensions differ')
    allowed={e['code_raw'] for e in entries}
    for record in bundle['observations']+bundle['records']:
        bbox=np.asarray(record['bbox'],float)
        if bbox.shape!=(4,) or not np.isfinite(bbox).all():raise ValueError('Invalid evidence bounding box')
        l,t,r,b=bbox
        if not (0<=l<r<=size[0] and 0<=t<b<=size[1]):raise ValueError('Evidence bounding box is outside the scan')
    for record in bundle['records']:
        if record.get('accepted') and record.get('code') not in allowed:raise ValueError('Evidence code is absent from the legend')
        center=np.asarray(record['center'],float)
        if center.shape!=(2,) or not np.isfinite(center).all():raise ValueError('Invalid evidence center')
        l,t,r,b=record['bbox']
        if not (l<=center[0]<=r and t<=center[1]<=b):raise ValueError('Evidence center is outside its code box')
    return bundle


def import_reader_cache(image_path,entries,cache_dir):
    """Consolidate automatic reader outputs; no manual map controls are read."""
    cache=Path(cache_dir)
    # Historical readers stored source tiles before they had an identity
    # manifest. Verify those actual pixels, rather than stamping any supplied
    # image hash onto potentially unrelated OCR observations.
    with Image.open(image_path) as source:
        source=source.convert('RGB');tiles=list((cache/'ocr_tiles').glob('*.png'))
        if not tiles:raise ValueError('Reader cache has no source tiles to verify image identity')
        for tile in tiles:
            try:left,top=map(int,tile.stem.split('_'))
            except ValueError as exc:raise ValueError('Invalid source OCR tile name') from exc
            with Image.open(tile) as actual:
                width,height=actual.size
                expected=source.crop((left,top,left+width//2,top+height//2)).resize((width,height),Image.Resampling.LANCZOS)
                if not np.array_equal(np.asarray(expected),np.asarray(actual.convert('RGB'))):
                    raise ValueError('Reader cache source tiles belong to a different image')
    def read(name,default=None):
        path=cache/name
        if path.is_file():return json.loads(path.read_text())
        if default is not None:return default
        raise FileNotFoundError(path)
    observations=read('apple_ocr_words.json');normalized=read('apple_ocr_normalized_words.json')
    context=read('code_audit/verified_codes.json')
    components={p.stem:json.loads(p.read_text()) for p in (cache/'code_components').glob('*.json')}
    records=merge_readings(entries,observations,normalized,context,components,
                           read('inline_template_codes_v2.json',[]),read('global_math_codes.json',[]))
    with Image.open(image_path) as image:size=list(image.size)
    bundle={'schema':'map-code-evidence-1','image_sha256':image_identity(image_path)['image_sha256'],
            'source_size':size,'dictionary_signature':dictionary_signature(entries),
            'provenance':{'method':'automatic native OCR, background-normalized OCR, contextual model reads, isolated script reads and source-font matching',
                          'human_map_labels':False,'expert_verified':False,'source_tiles_verified':len(tiles),
                          'note':'Imported automatic reader caches; full cold extraction is a separate stage. Model readings may be wrong.'},
            'observations':observations+normalized,'records':records}
    return validate_bundle(bundle,bundle['image_sha256'],entries,size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map',required=True);parser.add_argument('--profile',required=True)
    parser.add_argument('--reader-cache',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();profile=json.loads(Path(args.profile).read_text())
    bundle=import_reader_cache(args.map,profile['entries'],args.reader_cache)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(bundle,ensure_ascii=False,indent=2))
    print(f'{path}: {len(bundle["records"])} machine code readings; expert review still required')


if __name__=='__main__':main()
