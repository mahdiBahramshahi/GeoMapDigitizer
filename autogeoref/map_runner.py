"""Profile-based testing of one new scanned geological map at a time."""
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
import tempfile

import geopandas as gpd
import numpy as np
from PIL import Image,ImageDraw
from pyproj import CRS
from shapely import coverage_is_valid

from .geo_context import GeoContext,prepare_georeference,rectify_raster
from .grounded_legend import extract_grounded_legend
from .local_legend import prepare_local_legend
from .legend_extraction import image_identity,sample_appearance
from .legend_classification import classify_legend_units,read_code_evidence,resolve_shared_colors,swatch_color
from .map_digitization import (prepare_work_image,polygonize_units,join_attributes,rgb_lab,
                              extract_lines,extract_points,DigitizationConfig)
from .source_features import empty_layer
from .gis_export import export_gis
from .cartographic_layout import export_cartographic_layout
from .vision_client import GroqVision,extract_json
from .region_cleanup import clean_regions
from .classifier_registry import BUILTINS, plugins, classify as classify_plugin


class PreparationRequired(ValueError):
    """Inputs need correction before a meaningful classification can run."""


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_profile(profile,image_path):
    """Reject cross-scan profiles and malformed source-pixel annotations."""
    profile=json.loads(json.dumps(profile))
    identity=image_identity(image_path)
    if profile.get('source',{}).get('image_sha256')!=identity['image_sha256']:
        raise ValueError('Profile belongs to another image. Do not reuse the Asmari profile on a new scan.')
    with Image.open(image_path) as im:width,height=im.size
    entries=profile.get('entries')
    if not isinstance(entries,list) or not entries:raise PreparationRequired('No usable geological units in profile; correct profile.json first.')
    ids=[];keys=[];legend_ids=[]
    for entry in entries:
        unit_id=entry.get('unit_id')
        if isinstance(unit_id,bool) or not isinstance(unit_id,int) or not 1<=unit_id<=65534:raise ValueError('unit_id must be a positive integer below 65535')
        if entry.get('geometry_type','Polygon')!='Polygon':raise ValueError('profile.entries contains geological polygons only; put symbols in symbol_entries')
        if not(entry.get('description_en') or entry.get('description_fa')):raise ValueError('A unit description is required')
        for field in ['sample_bbox','row_bbox']:
            box=entry.get(field) if field=='sample_bbox' else entry.get(field,entry.get('sample_bbox'))
            if not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,(float,int)) and np.isfinite(v) for v in box):raise ValueError(f'Invalid {field}')
            if not(0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):raise ValueError(f'{field} lies outside the original image')
            entry[field]=[math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])]
        entry.setdefault('unit_key',f'unit_{unit_id:03d}');entry.setdefault('legend_id',entry['unit_key'])
        if not entry['unit_key'] or not entry['legend_id']:raise ValueError('Empty unit key or legend ID')
        entry.setdefault('geometry_type','Polygon');entry.setdefault('code_raw',None);entry.setdefault('code_latex',entry['code_raw'])
        entry.setdefault('description_en',None);entry.setdefault('description_fa',None)
        ids.append(unit_id);keys.append(entry['unit_key']);legend_ids.append(entry['legend_id'])
    if len(set(ids))!=len(ids) or len(set(keys))!=len(keys) or len(set(legend_ids))!=len(legend_ids):raise ValueError('Duplicate unit ID, key, or legend ID')
    by_key={e['unit_key']:e for e in entries}
    for entry in entries:
        parent=entry.get('spectral_parent')
        if parent and (parent not in by_key or parent==entry['unit_key'] or by_key[parent].get('spectral_parent')):
            raise ValueError('spectral_parent must refer to another base unit, without cycles')
    for symbol in profile.get('symbol_entries',[]):
        if symbol.get('geometry_type') not in ('LineString','Point'):raise ValueError('Symbol geometry must be LineString or Point')
        box=symbol.get('sample_bbox')
        if not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,(int,float)) and np.isfinite(v) for v in box):raise ValueError('Symbol sample_bbox is required')
        if not(0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):raise ValueError('Symbol sample lies outside image')
        key=symbol.get('legend_id')
        if not key or key in legend_ids:raise ValueError('Symbol legend IDs must be unique')
        legend_ids.append(key)
    profile['source']=identity
    profile.setdefault('map_name',Path(image_path).stem)
    profile.setdefault('map_name_fa',None)
    profile.setdefault('ink_policy','conservative')
    if profile['ink_policy'] not in ['conservative','asmari']:raise ValueError('Invalid ink_policy')
    return profile


def profile_from_legend(payload,image_path):
    """Make an editable candidate profile; never supply another map's rows."""
    identity=image_identity(image_path)
    if payload.get('source',{}).get('image_sha256')!=identity['image_sha256']:raise ValueError('Legend belongs to another image')
    entries=[];symbols=[];excluded=[]
    # One physical swatch cannot independently identify several different
    # printed geological codes. Refuse such automatic selections.
    sample_codes={}
    for raw in payload.get('entries',[]):
        if raw.get('geometry_type')=='Polygon' and raw.get('sample_bbox'):
            key=tuple(raw['sample_bbox']);sample_codes.setdefault(key,set()).add(raw.get('code_latex') or raw.get('code_raw'))
    for raw in payload.get('entries',[]):
        if raw.get('geometry_type')!='Polygon':
            if raw.get('geometry_type') in ['LineString','Point'] and raw.get('sample_bbox'):symbols.append(dict(raw))
            continue
        unsupported=set(raw.get('review_reasons',[]))&{'sample_code_conflicts_with_entry','sample_code_not_independently_read'}
        if raw.get('sample_bbox') and len(sample_codes.get(tuple(raw['sample_bbox']),set()))>1:
            unsupported.add('one_source_sample_assigned_to_multiple_codes')
        if not raw.get('sample_bbox') or not(raw.get('description_en') or raw.get('description_fa')) or unsupported:
            excluded.append({'legend_id':raw.get('legend_id'),'reason':', '.join(sorted(unsupported)) or 'missing source sample or description'});continue
        entry=dict(raw);entry['unit_id']=len(entries)+1;entry['unit_key']=f'unit_{len(entries)+1:03d}'
        entry.setdefault('legend_id',entry['unit_key']);entry.setdefault('code_latex',entry.get('code_raw'))
        entry.setdefault('row_bbox',entry['sample_bbox']);entry['spectral_parent']=None;entry['cartographic_hatch']=None
        entries.append(entry)
    result={'schema':'map-profile-1','source':identity,'map_name':Path(image_path).stem,'map_name_fa':None,
            'review_status':'needs_review','ink_policy':'conservative','entries':entries,'symbol_entries':symbols,
            'map_code_controls':[],'legend_status':payload.get('report',{}).get('status','unknown'),
            'legend_provenance':{'method':'automatic_groq_grounded' if payload.get('source',{}).get('provider')=='Groq' else 'local_ocr_or_supplied_legend',
                                 'source_report':payload.get('report',{}),'expert_verified':False},
            'excluded_rows':excluded,'notice':'Candidate profile. Check every source row, code, sample, and geometry before interpreting the map.'}
    if entries:return checked_profile(result,image_path)
    return result


def write_profile_review(profile,image,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[];esc=lambda v:html.escape(str(v or ''))
    for entry in profile['entries']:
        filename=f'unit_{entry["unit_id"]:03d}.png'
        image.crop(tuple(entry.get('row_bbox') or entry['sample_bbox'])).save(output/filename)
        sample=f'sample_{entry["unit_id"]:03d}.png';image.crop(tuple(entry['sample_bbox'])).save(output/sample)
        rows.append(f'<tr><td>{entry["unit_id"]}</td><td><img width="120" src="{sample}"></td><td>{esc(entry.get("code_latex") or entry.get("code_raw"))}</td><td>{esc(entry.get("description_en"))}</td><td dir="rtl">{esc(entry.get("description_fa"))}</td><td><a href="{filename}">Source row</a></td></tr>')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Source legend review</title><style>body{font:15px sans-serif;margin:25px}td,th{border:1px solid #aaa;padding:8px}table{border-collapse:collapse}</style><h2>Review the source legend before interpreting classifications</h2><p>Edit profile.json: correct names, printed codes and sample_bbox in ORIGINAL image pixels. Remove headings or other non-unit rows.</p><table>'+''.join(rows)+'</table>',encoding='utf-8')


def load_context(image_path,output,*,georef=None,offline=False,datum='WGS84',utm_zone=None,vision=None,root=None):
    path=Path(georef) if georef else Path(output)/'geocontext.json'
    if not georef and not path.is_file() and root:
        # Reuse only independently validated context bound to the exact bytes
        # of this scan, never one picked merely by similar filename.
        candidates=sorted((Path(root)/'outputs'/Path(image_path).stem).glob('*/geocontext.json'))
        reference=Path(root)/'profiles/georeference'/(Path(image_path).stem.lower()+'.json')
        if reference.is_file():candidates.append(reference)
        for candidate in candidates:
            try:
                saved=GeoContext.load(candidate,image_path)
                expected=4326 if datum=='WGS84' else 4230
                if saved.validate_evidence() and (not CRS(saved.crs).is_geographic or CRS(saved.crs).to_epsg()==expected):
                    path=candidate;print('Reusing this exact scan\'s validated coordinate evidence:',path,flush=True);break
            except (ValueError,KeyError):continue
    if path.is_file():context=GeoContext.load(path,image_path)
    elif offline:raise PreparationRequired('No validated georeference. Run online once, or pass --georef /path/to/geocontext.json.')
    else:
        def ask(image,prompt,tokens):
            nonlocal vision
            vision=vision or GroqVision(root,Path(root)/'outputs/shared_vision_cache')
            return vision(image,prompt,tokens)
        context=prepare_georeference(image_path,output,ask,extract_json,datum=datum,utm_zone=utm_zone)
    if not context.validate_evidence():raise PreparationRequired('The georeference must include four independently read coordinate-label pairs.')
    if CRS(context.crs).is_geographic and CRS(context.crs).to_epsg()!=(4326 if datum=='WGS84' else 4230):raise ValueError('Datum differs from georeference; select the actual --datum')
    context.save(Path(output)/'geocontext.json')
    return context


def prepare_map(image_path,root,output,*,profile_path=None,legend_json=None,georef=None,offline=False,datum='WGS84',utm_zone=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    context=load_context(image_path,output,georef=georef,offline=offline,datum=datum,utm_zone=utm_zone,root=root)
    with Image.open(image_path) as source:image=source.convert('RGB')
    if profile_path:profile=checked_profile(read_json(profile_path),image_path)
    else:
        if legend_json:payload=read_json(legend_json)
        elif offline:payload=prepare_local_legend(image_path,context,output/'legend_local',Path(root)/'data/ocr/tessdata')
        else:
            vision=GroqVision(root,Path(root)/'outputs/shared_vision_cache')
            payload=extract_grounded_legend(image_path,context,output/'legend',vision,extract_json,vision.model,tessdata_dir=Path(root)/'data/ocr/tessdata')
        profile=profile_from_legend(payload,image_path)
    # Preserve user edits: a supplied profile stays the editable source of truth.
    if not profile_path or Path(profile_path).resolve()!= (output/'profile.json').resolve():
        if (output/'profile.json').is_file():
            prior=read_json(output/'profile.json')
            if prior!=profile:
                (output/'profile.json').rename(output/('profile_previous_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json'))
        (output/'profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
    write_profile_review(profile,image,output/'profile_review')
    preview=image.copy();preview.thumbnail((1400,1400));draw=ImageDraw.Draw(preview)
    sx,sy=preview.width/image.width,preview.height/image.height
    q=[(context.corners[k][0]*sx,context.corners[k][1]*sy) for k in ['TL','TR','BR','BL','TL']]
    draw.line(q,fill='red',width=3);preview.save(output/'frame_preview.jpg')
    report={'map':str(image_path),'status':'prepared_for_review','profile':str((output/'profile.json').resolve()),
            'legend_input':'supplied_profile' if profile_path else 'supplied_legend_json' if legend_json else 'local_ocr' if offline else 'automatic_groq_grounded',
            'legend_provenance':profile.get('legend_provenance'),
            'georef':str((output/'geocontext.json').resolve()),'frame_preview':str((output/'frame_preview.jpg').resolve()),
            'legend_review':str((output/'profile_review/index.html').resolve()),'unit_count':len(profile['entries']),
            'legend_status':profile.get('legend_status',profile.get('review_status')),'excluded_rows':profile.get('excluded_rows',[])}
    (output/'preparation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return context,profile,report


def digitize_profile(image_path,context,profile,output,*,work_side=2400,overwrite=False,extent=None,extent_crs=None,classifier='legend-learning',code_evidence=None,min_region_area=64,region_contrast=8.0,simplify_pixels=1.0,extract_symbols=False):
    profile=checked_profile(profile,image_path)
    if not context.image_sha256 or context.image_sha256!=profile['source']['image_sha256']:raise ValueError('Georeference belongs to another scan')
    if not context.validate_evidence():raise PreparationRequired('Coordinate evidence is required')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if classifier not in (*BUILTINS,*plugins()):raise ValueError('Unknown classifier')
    if not 0 <= min_region_area <= 1000000 or not 0 <= region_contrast <= 100 or not 0 <= simplify_pixels <= 10:raise ValueError('Invalid region cleanup or simplification settings')
    evidence=read_json(code_evidence) if code_evidence is not None else None
    if classifier=='map-adaptive' and evidence is None:raise PreparationRequired('map-adaptive needs --code-evidence from automatic code readers for this exact scan; color-only fallback is not used silently')
    signature=hashlib.sha256(json.dumps([profile,context.to_dict(),work_side,extent,extent_crs,classifier,evidence,min_region_area,region_contrast,simplify_pixels,extract_symbols],sort_keys=True).encode()+b''.join(Path(__file__).with_name(name).read_bytes() for name in ['map_runner.py','map_digitization.py','region_cleanup.py','classifier_registry.py','legend_classification.py','legend_learning.py','scan_adaptive.py','map_code_evidence.py','cartographic_layout.py','gis_export.py'])).hexdigest()
    final=output/'digital'
    if (final/'delivery.json').is_file():
        old=read_json(final/'delivery.json')
        if classifier in BUILTINS and old.get('input_signature')==signature and all(Path(old[k]).is_file() for k in ['geopackage','classified_raster','qa_report']) and Path(old['layout']['pdf']).is_file():return old
        if not overwrite:raise FileExistsError('Different results already exist; choose another --run-id or use --overwrite to keep a timestamped backup')
    staging=Path(tempfile.mkdtemp(prefix='.profile-build-',dir=output))
    with Image.open(image_path) as source:image=source.convert('RGB')
    for entry in profile['entries']:
        entry['color_rgb']=swatch_color(image,entry['sample_bbox']);entry['color_hex']='#'+''.join(f'{v:02x}' for v in entry['color_rgb'])
    recovered={}
    if classifier=='map-adaptive':
        from .scan_adaptive import source_palette
        colors,recovered=source_palette(image,profile['entries'])
        for entry,color in zip(profile['entries'],colors):
            entry['color_rgb']=color.astype(int).tolist();entry['color_hex']='#'+''.join(f'{v:02x}' for v in color)
    rgb,mask,transform=prepare_work_image(image,context,work_side)
    print('Classifying using this image\'s legend samples',flush=True)
    if classifier=='map-adaptive':
        from .scan_adaptive import classify_scan_adaptive
        labels,cleaned,margin,algorithm,landmarks=classify_scan_adaptive(image,rgb,mask,profile['entries'],transform,evidence,source_sha256=profile['source']['image_sha256'],ink_policy=profile.get('ink_policy','conservative'))
        algorithm['mixed_source_swatch_recovery']=recovered
        (staging/'code_landmarks.json').write_text(json.dumps(landmarks,ensure_ascii=False,indent=2))
        (staging/'code_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    elif classifier=='legend-learning':
        from .legend_learning import classify_source_legend
        labels,cleaned,margin,algorithm=classify_source_legend(image,rgb,mask,profile['entries'],transform,ink_policy=profile.get('ink_policy','conservative'))
    elif classifier=='color':
        labels,cleaned,margin,algorithm=classify_legend_units(rgb,mask,profile['entries'],ink_policy=profile.get('ink_policy','conservative'))
    else:
        labels,cleaned,margin,algorithm=classify_plugin(classifier,image=image,rgb=rgb,mask=mask,entries=profile['entries'],transform=transform,ink_policy=profile.get('ink_policy','conservative'))
    for entry in profile['entries']:
        patterns=algorithm.get('colored_pattern_source_models',algorithm.get('baseline',{}).get('colored_pattern_source_models',{}))
        pattern=patterns.get(entry['unit_id'])
        if pattern and not entry.get('cartographic_hatch'):
            entry['cartographic_hatch']=pattern['display_hatch'];entry['pattern_color']=pattern['pattern_color']
            entry['display_pattern_provenance']=pattern['display_note']
    shared=any(e.get('spectral_parent') for e in profile['entries'])
    if shared:
        words=read_code_evidence(rgb,profile['entries'],output/'code_evidence')
        by_key={e['unit_key']:e['unit_id'] for e in profile['entries']};inverse=~transform
        for control in profile.get('map_code_controls',[]):
            l,t,r,b=control['source_bbox'];l,t=inverse*(l,t);r,b=inverse*(r,b)
            words.append({'unit_id':by_key[control['unit_key']],'text':control['text'],'bbox':[l,t,r,b]})
        labels,_=resolve_shared_colors(labels,words,profile['entries'],cleaned)
    labels,region_report=clean_regions(labels,cleaned,mask,min_area=min_region_area,contrast_limit=region_contrast)
    algorithm['region_cleanup']=region_report
    palette={e['unit_id']:{'cluster_id':e['unit_id'],'color_rgb':e['color_rgb'],'color_hex':e['color_hex'],
        'lab':rgb_lab(np.array([[e['color_rgb']]],np.uint8))[0,0].tolist(),'pixel_count':int((labels==e['unit_id']).sum())} for e in profile['entries']}
    matches={e['unit_id']:{'legend_id':e['legend_id'],'match_status':{'map-adaptive':'source_codes_and_legend_needs_review','legend-learning':'source_legend_learning_needs_review','color':'profile_color_match_needs_review'}.get(classifier,'plugin_classification_needs_review'),'similarity':None,'candidates':[e['legend_id']]} for e in profile['entries']}
    geology=join_attributes(polygonize_units(labels,mask,transform,context,palette,matches,simplify_pixels=simplify_pixels),profile['entries'])
    if not coverage_is_valid(geology.geometry.to_numpy()):raise ValueError('Invalid geological coverage')
    by_id={e['unit_id']:e for e in profile['entries']}
    geology['unit_id']=geology.cluster_id;geology['formation_en']=geology.description_en;geology['formation_fa']=geology.description_fa
    geology['unit_key']=[by_id[k]['unit_key'] for k in geology.cluster_id]
    symbols=profile.get('symbol_entries',[])
    for symbol in symbols:symbol.update(sample_appearance(image.crop(tuple(symbol['sample_bbox'])),symbol['geometry_type']))
    config=DigitizationConfig(work_side=work_side,point_match_threshold=.95,max_points_per_template=100)
    lines=join_attributes(extract_lines(rgb,mask,transform,context,symbols if extract_symbols else [],config),symbols)
    lines['feature_type']='legend_line_candidate'
    points=join_attributes(extract_points(image,rgb,mask,transform,context,symbols if extract_symbols else [],config),symbols)
    points['feature_type']='legend_point_candidate'
    profile['point_symbols']=[e for e in symbols if e.get('geometry_type')=='Point']
    layers={'geology':geology,'lines':lines,'points':points,'inundation':empty_layer(context.crs)}
    metric=geology.estimate_utm_crs();geology['area_m2']=geology.to_crs(metric).area;lines['length_m']=lines.to_crs(metric).length
    qa={'status':'new_map_test_requires_review','accuracy_measured':False,'legend_units':len(profile['entries']),
        'profile_review_status':profile.get('review_status','unknown'),'polygon_coverage_valid':True,'classifier':classifier,'symbol_candidates_enabled':extract_symbols,'simplify_work_pixels':simplify_pixels,
        'legend_provenance':profile.get('legend_provenance',{'method':'supplied_profile; automated legend extraction not demonstrated'}),
        'vector_counts':{name:len(frame) for name,frame in layers.items()},'segmentation':algorithm,
        'low_margin_pixel_fraction':float(((margin<3)&mask).sum()/mask.sum()),'ink_policy':profile.get('ink_policy','conservative'),
        'limitations':['A new map test is not a geological accuracy claim. Check source frame, every legend row and sample, then geographic boundaries.',
        'Legend colors and print textures can coincide across units; this is source-swatch learning, not a geological foundation model. Ambiguities still need independent checking.',
        'Generic line/point outputs are source-template candidates, not an exhaustive feature inventory.',
        'No Asmari coordinates, formation names, fault guides or source-year metadata are reused.']}
    result=export_gis(layers,profile['entries']+symbols,list(palette.values()),staging,{'qa':qa,'source':profile['source'],'georeference':context.to_dict()},layer_types={'inundation':'MultiPolygon'})
    result['classified_raster']=rectify_raster(labels.astype(np.uint16),transform,context,staging/'classified.tif',nearest=True,max_side=work_side,nodata=0)
    np.savez_compressed(staging/'native_classification.npz',labels=labels,mask=mask,transform=np.array(tuple(transform)[:6]))
    result['reference_raster']=rectify_raster(rgb,transform,context,staging/'map_georeferenced.tif')
    result['layout']=export_cartographic_layout(result['geopackage'],profile,staging/'layout.pdf')
    if extent is not None:result['area_layout']=export_cartographic_layout(result['geopackage'],profile,staging/'selected_area.pdf',extent=extent,extent_crs=extent_crs)
    colors=np.full((max(palette)+1,3),255,np.uint8)
    for unit_id,value in palette.items():colors[unit_id]=value['color_rgb']
    classified=Image.fromarray(colors[labels]);classified.thumbnail((1100,1400));classified.save(staging/'classification_preview.png')
    original=Image.fromarray(rgb).resize(classified.size,Image.Resampling.LANCZOS)
    comparison=Image.new('RGB',(classified.width*2,classified.height+30),'white')
    comparison.paste(original,(0,30));comparison.paste(classified,(classified.width,30))
    draw=ImageDraw.Draw(comparison);draw.text((10,8),'SOURCE SCAN',fill='black');draw.text((classified.width+10,8),'PROFILE CLASSIFICATION - REVIEW REQUIRED',fill='black')
    comparison.save(staging/'source_comparison.png');result['source_comparison']=str(staging/'source_comparison.png')
    context.save(staging/'geocontext.json');(staging/'profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2))
    (staging/'quality_report.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))
    result.update(status=qa['status'],input_signature=signature,qa_report=str(staging/'quality_report.json'),source=profile['source'])
    (staging/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for path in staging.rglob('*.json'):path.write_text(path.read_text().replace(str(staging),str(final)))
    if final.exists():final.rename(output/('digital_previous_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
    staging.rename(final)
    return read_json(final/'delivery.json')
