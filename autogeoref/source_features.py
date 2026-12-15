"""Separate source ink themes without treating all red marks as faults."""
import csv
import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, shape
from rasterio.features import shapes
from affine import Affine

from .map_digitization import trace_skeleton, frame_polygon

THEMES={
 'fault':('گسل','#d52839'),
 'anticline':('محور تاقدیس','#ce3540'),
 'structure_unspecified':('خط ساختاری؛ نوع نیازمند بررسی','#bb5463'),
 'drainage':('آبراهه','#42b4cf'),
 'contour':('خط توپوگرافی','#b49b74'),
}


def empty_layer(crs):
    return gpd.GeoDataFrame({'feature_id':[], 'legend_id':[], 'feature_type':[], 'description_fa':[],
                            'description_en':[], 'color_hex':[], 'review_status':[], 'geometry':[]},geometry='geometry',crs=crs)


def extract_source_features(rgb, mask, transform, context, profile, output_dir, *, geology_labels=None):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    red=(hsv[:,:,1]>75)&((hsv[:,:,0]<10)|(hsv[:,:,0]>173))&(rgb[:,:,0].astype(int)-rgb[:,:,1]>65)&mask
    point_ink=((hsv[:,:,1]>60)&((hsv[:,:,0]<12)|(hsv[:,:,0]>170))
               &(rgb[:,:,0].astype(int)-rgb[:,:,1]>50)&mask).astype(np.float32)
    # Local channel ratios reduce differences caused by the geological fill.
    background=cv2.dilate(rgb,np.ones((9,9),np.uint8)).astype(np.float32)
    transmission=np.clip((rgb.astype(np.float32)+5)/(background+5),0,1)
    residual=np.round(transmission*255).astype(np.uint8)
    ink=cv2.cvtColor(residual,cv2.COLOR_RGB2HSV)
    strength=1-transmission.min(2)
    water=(ink[:,:,0]>75)&(ink[:,:,0]<104)&(ink[:,:,1]>22)&(strength>.035)&mask
    brown=(ink[:,:,0]>1)&(ink[:,:,0]<28)&(ink[:,:,1]>10)&(strength>.025)&(strength<.75)&mask
    if geology_labels is not None:
        contacts=ndi.maximum_filter(geology_labels,3)!=ndi.minimum_filter(geology_labels,3)
        contacts=ndi.binary_dilation(contacts,iterations=2)
        water&=~contacts;brown&=~contacts
    # Parallel horizontal cyan hatch marks are inundation areas, not streams.
    paper=(rgb.mean(2)>225)&(rgb.max(2).astype(int)-rgb.min(2)<45)
    if geology_labels is not None:
        alluvium_id=next(e['unit_id'] for e in profile['entries'] if e['unit_key']=='alluvium')
        paper&=ndi.binary_dilation(geology_labels==alluvium_id,iterations=2)
    hatch=cv2.morphologyEx((water&paper).astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,24),np.uint8)).astype(bool)
    water&=~cv2.dilate(hatch.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    text_path=output_dir.parent/'evidence/map_text.tsv'
    if text_path.is_file():
        for word in csv.DictReader(text_path.open(),delimiter='\t',quoting=csv.QUOTE_NONE):
            if word.get('level')!='5' or float(word['conf'])<45 or len(word['text'])<3:continue
            x,y,w,h=[int(word[k]) for k in ('left','top','width','height')]
            if w>120 or h>35:continue
            for selected in (red,water,brown):
                selected[max(0,y-1):y+h+1,max(0,x-1):x+w+1]=False
    original_guides=[(g,LineString(g['source_points'])) for g in profile.get('structure_guides',[])]
    records=[];frame=frame_polygon(context)
    for theme,selected,min_length,max_thickness in [('structure_unspecified',red,55,8),('drainage',water,30,2.4),('contour',brown,22,2.5)]:
        if theme=='contour':
            selected=cv2.morphologyEx(selected.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool)&mask
        comp,count=ndi.label(selected)
        thickness=ndi.distance_transform_edt(selected)
        maxima=np.asarray(ndi.maximum(thickness,comp,np.arange(count+1)))
        allowed=maxima<=max_thickness;allowed[0]=False
        selected&=(thickness<=max_thickness) if theme=='contour' else allowed[comp]
        ImageMask=np.where(selected,255,0).astype(np.uint8)
        cv2.imwrite(str(output_dir/(theme+'_ink.png')),ImageMask)
        for path in trace_skeleton(selected,min_length=min_length):
            source=np.array([transform*(float(x),float(y)) for x,y in path])
            source_line=LineString(source)
            kind=theme;name_en=None;name_fa=None;reason='source_color_and_line_geometry'
            if theme=='structure_unspecified':
                near=[(source_line.distance(guide),definition) for definition,guide in original_guides]
                if near:
                    distance,definition=min(near,key=lambda item:item[0])
                    # Most of the detected path must follow the labelled source trace.
                    guide=LineString(definition['source_points'])
                    overlap=source_line.intersection(guide.buffer(30)).length/max(source_line.length,1)
                    if distance<25 and overlap>.7:
                        kind=definition['feature_type'];name_en=definition['name_en'];name_fa=definition['name_fa']
                        reason='source_ink_plus_visually_read_name_control'
            x,y=context.pixel_to_world(source[:,0],source[:,1]);line=LineString(np.column_stack([x,y])).intersection(frame)
            if line.is_empty or line.geom_type not in ('LineString','MultiLineString'):continue
            fa,color=THEMES[kind]
            records.append({'feature_id':f'ink_{len(records)+1:06d}','legend_id':'asmari_'+kind,'feature_type':kind,
                'name_en':name_en,'name_fa':name_fa,'description_en':kind.replace('_',' '),'description_fa':fa,
                'color_hex':color,'source_evidence':reason,'review_status':'pending_user_acceptance',
                'elevation_m':None,'geometry':line})
    lines=gpd.GeoDataFrame(records,geometry='geometry',crs=context.crs) if records else empty_layer(context.crs)
    inundation=cv2.morphologyEx(hatch.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))>0
    comp,count=ndi.label(inundation);sizes=np.bincount(comp.ravel());keep=sizes>450;keep[0]=False
    inundation=keep[comp]&mask
    regions=[]
    for geom,value in shapes(inundation.astype(np.uint8),mask=inundation,transform=transform):
        if not value:continue
        from shapely import transform as shp_transform
        polygon=shp_transform(shape(geom),context.pixel_to_world,interleaved=False).intersection(frame)
        if polygon.is_empty or polygon.geom_type not in ('Polygon','MultiPolygon'):continue
        regions.append({'feature_id':f'inundation_{len(regions)+1:04d}','legend_id':'asmari_inundation',
                        'feature_type':'inundation','description_en':'Land subject to inundation',
                        'description_fa':'اراضی در معرض آب‌گرفتگی','color_hex':'#79d5d1',
                        'review_status':'pending_user_acceptance','geometry':polygon})
    inundation_layer=gpd.GeoDataFrame(regions,geometry='geometry',crs=context.crs) if regions else empty_layer(context.crs)
    points=[]
    source_image=Image.open(profile['source']['image_path']).convert('RGB')
    for entry in profile.get('point_symbols',[]):
        sample=np.asarray(source_image.crop(tuple(entry['sample_bbox'])))
        sh=cv2.cvtColor(sample,cv2.COLOR_RGB2HSV)
        proto=(sh[:,:,1]>60)&((sh[:,:,0]<12)|(sh[:,:,0]>170))&(sample[:,:,0].astype(int)-sample[:,:,1]>50)
        yy,xx=np.nonzero(proto)
        if len(xx)<10:continue
        proto=proto[max(0,yy.min()-2):yy.max()+3,max(0,xx.min()-2):xx.max()+3].astype(np.float32)
        candidates=[]
        for factor in (.6,.7,.8,.9,1.,1.1):
            width,height=round(proto.shape[1]*factor),round(proto.shape[0]*factor)
            if min(width,height)<5:continue
            template=cv2.resize(proto,(width,height))
            scores=cv2.matchTemplate(point_ink,template,cv2.TM_CCORR_NORMED)
            peaks=scores==ndi.maximum_filter(scores,size=9)
            ys,xs=np.nonzero(peaks&(scores>=.70))
            candidates.extend((float(scores[y,x]),x+width*.2,y+height*.5) for y,x in zip(ys,xs))
        accepted=[]
        for score,x,y in sorted(candidates,reverse=True):
            if any(np.hypot(x-a[1],y-a[2])<25 for a in accepted):continue
            accepted.append((score,x,y))
        for score,x,y in accepted:
            ox,oy=transform*(x,y);wx,wy=context.pixel_to_world(ox,oy)
            points.append({'feature_id':f'spring_{len(points)+1:04d}','legend_id':entry['legend_id'],
                'feature_type':entry['feature_type'],'description_en':entry['description_en'],'description_fa':entry['description_fa'],
                'code_raw':entry['code_raw'],'color_hex':'#cc2338','similarity':score,
                'source_evidence':'full XSS glyph match; threshold checked against source candidate contact sheet; user acceptance pending',
                'review_status':'pending_user_acceptance','geometry':Point(float(wx),float(wy))})
    point_layer=gpd.GeoDataFrame(points,geometry='geometry',crs=context.crs) if points else empty_layer(context.crs)
    return lines,point_layer,inundation_layer
