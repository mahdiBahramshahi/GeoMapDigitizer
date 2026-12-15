"""One source-checked Asmari map, held for user acceptance before other sheets."""
import csv
from datetime import datetime,timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from affine import Affine
import geopandas as gpd
import numpy as np
from PIL import Image,ImageDraw
from shapely import coverage_is_valid
from shapely.ops import unary_union

from .geo_context import GeoContext,rectify_raster
from .legend_extraction import image_identity
from .legend_classification import swatch_color,classify_legend_units,read_code_evidence,resolve_shared_colors,calibrate_pale_fills
from .map_digitization import prepare_work_image,polygonize_units,join_attributes,rgb_lab
from .source_features import extract_source_features,empty_layer,THEMES
from .gis_export import export_gis
from .cartographic_layout import export_cartographic_layout


def prepare_asmari(root):
    root=Path(root).resolve();profile=json.loads((root/'profiles/asmari.json').read_text())
    source=root/'data/maps/ASMARI.jpg'
    if image_identity(source)['image_sha256']!=profile['source']['image_sha256']:
        raise ValueError('This pilot is tied to the reviewed ASMARI scan. Review the profile before changing the source.')
    evidence_path=root/'profiles/georeference/asmari.json'
    if not evidence_path.is_file():
        evidence_path=root/'outputs/ASMARI/run_digital_v1/geocontext.json'
    context=GeoContext.load(evidence_path,source)
    context.image_path=str(source)
    if not context.validate_evidence():raise ValueError('Four source coordinate pairs are required')
    image=Image.open(source).convert('RGB')
    for entry in profile['entries']:
        entry['color_rgb']=swatch_color(image,entry['sample_bbox'])
        entry['color_hex']='#'+''.join(f'{v:02x}' for v in entry['color_rgb'])
        entry['review_status']='pending_user_acceptance'
    output=root/'outputs/ASMARI/approval_v1';output.mkdir(parents=True,exist_ok=True)
    context.save(output/'geocontext.json')
    folder=output/'legend';folder.mkdir(exist_ok=True)
    (folder/'samples').mkdir(exist_ok=True);(folder/'rows').mkdir(exist_ok=True)
    for entry in profile['entries']:
        image.crop(tuple(entry['sample_bbox'])).save(folder/'samples'/(entry['legend_id']+'.png'))
        image.crop(tuple(entry['row_bbox'])).save(folder/'rows'/(entry['legend_id']+'.png'))
    payload={'source':profile['source'],'entries':profile['entries'],
             'report':{'status':'source_transcribed_pending_user_acceptance','entry_count':len(profile['entries']),
                       'coverage_verified':False,'scope':'actual geological legend only; no age headings, marginal titles or towns as units',
                       'transcription':'Visually corrected on the source by the assistant; user acceptance is pending',
                       'persian':'Translated formation names; this scan has an English legend'}}
    (folder/'legend.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    with (folder/'legend.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['legend_id','unit_id','code_raw','description_en','description_fa','group_en','spectral_parent','color_hex','review_status']
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(profile['entries'])
    esc=lambda v:html.escape(str(v or ''))
    rows=''.join(f'<tr><td>{e["unit_id"]}</td><td><img width="115" src="samples/{e["legend_id"]}.png"></td><td>{esc(e["code_raw"])}</td><td>{esc(e["description_en"])}</td><td dir="rtl">{esc(e["description_fa"])}</td><td><a href="rows/{e["legend_id"]}.png">اصل ردیف</a></td></tr>' for e in profile['entries'])
    (folder/'legend_review.html').write_text('<!doctype html><meta charset="utf-8"><title>Asmari source legend</title><style>body{font:16px sans-serif;margin:25px}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:9px}</style><h2 dir="rtl">جدول راهنمای اسماری — برای تأیید کاربر</h2><p dir="rtl">نام فارسی، ترجمهٔ مدخل انگلیسی است. عنوان دوره‌ها، گروه بنگستان و متن حاشیه، سازند مستقل محسوب نشده‌اند.</p><table><tr><th>ID</th><th>Source sample</th><th>Code</th><th>Printed English</th><th>فارسی</th><th>Evidence</th></tr>'+rows+'</table>',encoding='utf-8')
    return source,image,context,profile,output,payload


def evaluate_source_checkpoints(labels,transform,profile):
    lookup={e['code_raw'] or e['unit_key']:e for e in profile['entries']}
    inverse=~transform;rows=[]
    for n,point in enumerate(profile.get('visual_checkpoints',[]),1):
        x,y=point['source_pixel'];px,py=inverse*(x+.5,y+.5);px,py=int(np.floor(px)),int(np.floor(py))
        neighborhood=labels[max(0,py-2):py+3,max(0,px-2):px+3]
        predicted=int(np.bincount(neighborhood.ravel()).argmax())
        expected=lookup[point['expected_code']]['unit_id']
        rows.append(dict(checkpoint=n,source_x=x,source_y=y,expected=point['expected_code'],expected_id=expected,
                         predicted_id=predicted,match=predicted==expected,reference_method=point['reference_method']))
    return rows


def run_asmari_pilot(project_root,*,overwrite=True):
    root=Path(project_root).resolve()
    source,image,context,profile,output,legend=prepare_asmari(root)
    files=['asmari_pilot.py','legend_classification.py','source_features.py','cartographic_layout.py','gis_export.py','digital_layout.py']
    signature=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()+b''.join(Path(__file__).with_name(name).read_bytes() for name in files)).hexdigest()
    final=output/'digital'
    if (final/'delivery.json').is_file():
        previous=json.loads((final/'delivery.json').read_text())
        required=[previous[k] for k in ['geopackage','classified_raster','qa_report','source_comparison']]
        required.extend(previous[key]['pdf'] for key in ['layout','sample_layout'])
        if previous.get('input_signature')==signature and all(Path(path).is_file() for path in required):return previous
        if not overwrite:raise FileExistsError('Use overwrite=True to preserve and replace the prior pilot')
    staging=Path(tempfile.mkdtemp(prefix='.approval-build-',dir=output))
    print('ASMARI: classifying against the corrected source legend',flush=True)
    rgb,mask,transform=prepare_work_image(image,context,3300)
    words=read_code_evidence(rgb,profile['entries'],output/'evidence/code_ocr')
    calibrate_pale_fills(rgb,words,profile['entries'])
    labels,cleaned,margin,algorithm=classify_legend_units(rgb,mask,profile['entries'])
    controls=[];inverse=~transform;keys={e['unit_key']:e['unit_id'] for e in profile['entries']}
    for control in profile.get('map_code_controls',[]):
        l,t,r,b=control['source_bbox'];l,t=inverse*(l,t);r,b=inverse*(r,b)
        controls.append({'unit_id':keys[control['unit_key']],'bbox':[l,t,r,b],'text':control['text'],'ocr_score':None,'method':control['method']})
    labels,accepted=resolve_shared_colors(labels,words+controls,profile['entries'],cleaned)
    (output/'code_evidence.json').write_text(json.dumps({'ocr_words':words,'visual_code_controls':controls,'used_shared_color_controls':accepted},ensure_ascii=False,indent=2))
    palette={e['unit_id']:{'cluster_id':e['unit_id'],'color_rgb':e['color_rgb'],'color_hex':e['color_hex'],
             'lab':rgb_lab(np.array([[e['color_rgb']]],np.uint8))[0,0].tolist(),'pixel_count':int((labels==e['unit_id']).sum())} for e in profile['entries']}
    matches={e['unit_id']:{'legend_id':e['legend_id'],'match_status':'source_legend_class','similarity':None,'candidates':[e['legend_id']]} for e in profile['entries']}
    print('ASMARI: building geological units and contact geometry',flush=True)
    geology=join_attributes(polygonize_units(labels,mask,transform,context,palette,matches),profile['entries'])
    if not coverage_is_valid(geology.geometry.to_numpy()):raise ValueError('Non-noded geological coverage')
    by_id={e['unit_id']:e for e in profile['entries']}
    geology['unit_id']=geology.cluster_id
    geology['unit_key']=[by_id[k]['unit_key'] for k in geology.cluster_id]
    geology['formation_en']=geology.description_en;geology['formation_fa']=geology.description_fa
    geology['strat_group']=[by_id[k].get('stratigraphic_group') for k in geology.cluster_id]
    geology['review_status']='pending_user_acceptance'
    geology['area_m2']=geology.to_crs(32639).area
    print('ASMARI: separating structural, water and contour ink',flush=True)
    source_crop=output/'evidence/map_source.png';source_crop.parent.mkdir(exist_ok=True)
    if not (output/'evidence/map_text.tsv').is_file():
        Image.fromarray(rgb).save(source_crop)
        subprocess.run(['tesseract',str(source_crop),str(output/'evidence/map_text'),'-l','eng','--psm','11','-c','tessedit_create_tsv=1','-c','tessedit_create_txt=0'],check=True,capture_output=True,timeout=180)
    # Feature evidence goes beside the stable source OCR, not in a prior run.
    lines,points,flood=extract_source_features(rgb,mask,transform,context,profile,output/'features',geology_labels=labels)
    lines['length_m']=lines.to_crs(32639).length
    contacts=empty_layer(context.crs)
    if not geology.empty:
        contacts=gpd.GeoDataFrame([{'feature_id':'contacts','legend_id':None,'feature_type':'geological_contact',
                                    'description_en':'Mapped geological unit contacts','description_fa':'مرز واحدهای زمین‌شناسی',
                                    'review_status':'pending_user_acceptance','geometry':unary_union(geology.geometry.boundary)}],geometry='geometry',crs=context.crs)
    layers={'geology':geology,'lines':lines,'points':points,'contacts':contacts,'inundation':flood}
    for layer,kind in [('faults','fault'),('fold_axes','anticline'),('drainage','drainage'),('contours','contour'),('unresolved_structures','structure_unspecified')]:
        layers[layer]=lines.loc[lines.feature_type==kind].copy()
    extra_types={name:'MultiLineString' for name in ['contacts','faults','fold_axes','drainage','contours','unresolved_structures']};extra_types['inundation']='MultiPolygon'
    checkpoints=evaluate_source_checkpoints(labels,transform,profile)
    with (output/'source_checkpoints.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(checkpoints[0]));writer.writeheader();writer.writerows(checkpoints)
    qa={'status':'single_map_pending_user_acceptance','accuracy_measured':False,'map':'ASMARI',
        'legend_status':legend['report']['status'],'legend_entries':len(profile['entries']),'legend_coverage_verified':False,
        'coordinate_evidence_verified':context.validate_evidence(),'polygon_coverage_valid':True,
        'work_image_size':[rgb.shape[1],rgb.shape[0]],'native_pixels_per_work_pixel':[transform.a,transform.e],
        'semantic_candidate_pixel_fraction':1.,'unassigned_pixel_fraction':0.,
        'low_color_margin_pixel_fraction':float(((margin<3)&mask).sum()/mask.sum()),
        'source_visual_checkpoints':{'matched':sum(v['match'] for v in checkpoints),'total':len(checkpoints),
              'notice':'Visually interpreted checkpoints, not independent expert ground truth; not a map-wide accuracy estimate.'},
        'vector_counts':{name:len(frame) for name,frame in layers.items()},'segmentation':algorithm,
        'limitations':['One Asmari pilot only; user acceptance is required before other maps.',
                      'Formation names and source swatches are visually corrected; Persian names are translations.',
                      'Same-color Asmari/Jahrum assignments use printed-code controls; other boundary areas still need visual review.',
                      'Unresolved red structures stay separate; they are not labelled as faults.',
                      'Drainage/contours are ink-derived and not a complete semantic inventory; contour elevations remain null.',
                      'Point output is restricted to high-threshold full source-glyph matches; completeness is not established.',
                      'Hatches are display styles inspired by the supplied example, not extracted lithology measurements.',
                      'WGS84 remains the existing georeference assumption; no independent positional accuracy is claimed.']}
    print('ASMARI: writing GIS and Persian cartographic layouts',flush=True)
    theme_entries=[{'legend_id':'asmari_'+key,'geometry_type':'LineString','description_en':key.replace('_',' '),'description_fa':value[0]} for key,value in THEMES.items()]
    theme_entries.append({'legend_id':'asmari_inundation','geometry_type':'Polygon','description_en':'Land subject to inundation','description_fa':'اراضی در معرض آب‌گرفتگی'})
    legend_rows=profile['entries']+theme_entries+profile.get('point_symbols',[])
    result=export_gis(layers,legend_rows,list(palette.values()),staging,{'source':profile['source'],'georeference':context.to_dict(),'profile':profile,'qa':qa},layer_types=extra_types)
    result['classified_raster']=rectify_raster(labels.astype(np.uint16),transform,context,staging/'classified.tif',nearest=True,max_side=3300,nodata=0)
    result['reference_raster']=rectify_raster(rgb,transform,context,staging/'map_georeferenced.tif')
    result['layout']=export_cartographic_layout(result['geopackage'],profile,staging/'ASMARI_full.pdf')
    result['sample_layout']=export_cartographic_layout(result['geopackage'],profile,staging/'ASMARI_sample_extent.pdf',extent=[385500,3486000,403100,3500500])
    colors=np.zeros((len(profile['entries'])+1,3),np.uint8);colors[0]=255
    for e in profile['entries']:colors[e['unit_id']]=e['color_rgb']
    classified=Image.fromarray(colors[labels]);classified.thumbnail((1200,1500));classified.save(staging/'classification_preview.png')
    original=Image.fromarray(rgb);original=original.resize(classified.size,Image.Resampling.LANCZOS)
    comparison=Image.new('RGB',(original.width*2,original.height+35),'white');comparison.paste(original,(0,35));comparison.paste(classified,(original.width,35))
    draw=ImageDraw.Draw(comparison);draw.text((15,10),'SOURCE SCAN',fill='black');draw.text((original.width+15,10),'SOURCE LEGEND UNITS',fill='black')
    comparison.save(staging/'source_comparison.png')
    context.save(staging/'geocontext.json');(staging/'quality_report.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))
    (staging/'legend_profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2))
    np.savez_compressed(staging/'source_classification.npz',labels=labels,mask=mask,transform=np.array(list(transform)[:6]))
    result.update(status=qa['status'],qa_report=str(staging/'quality_report.json'),input_signature=signature,
                  legend_json=str(output/'legend/legend.json'),source=profile['source'],source_comparison=str(staging/'source_comparison.png'))
    (staging/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    # Keep an existing editable project when the source legend/style is the
    # same. Its GeoPackage URI resolves to the newly promoted data file.
    if (final/'legend_profile.json').is_file():
        prior=json.loads((final/'legend_profile.json').read_text())
        style_keys=('unit_id','description_fa','color_hex','cartographic_hatch')
        style=lambda data:[tuple(e.get(k) for k in style_keys) for e in data['entries']]
        if style(prior)==style(profile):
            for path in [*final.glob('*.qml'),final/'ASMARI.qgz',final/'north_rose.svg']:
                if path.is_file():shutil.copy2(path,staging/path.name)
    for path in staging.rglob('*.json'):
        path.write_text(path.read_text().replace(str(staging),str(final)))
    if final.exists():final.rename(output/('digital_previous_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
    staging.rename(final)
    return json.loads((final/'delivery.json').read_text())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Run only the reviewed Asmari pilot; no other map is processed')
    parser.add_argument('--root',type=Path,default=Path.cwd());args=parser.parse_args()
    print(json.dumps(run_asmari_pilot(args.root),ensure_ascii=False,indent=2))
