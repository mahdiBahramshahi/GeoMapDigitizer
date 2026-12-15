"""Compare an actual delivery to explicit source-check points, outside inference.

These convenience references measure development agreement, not map accuracy.
No reference file is read by the classifier or used to draw output polygons.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from affine import Affine
from PIL import Image,ImageDraw
import rasterio

from .geo_context import GeoContext
from .legend_extraction import image_identity


def compare(image_path,digital,reference_path,output,previous=None):
    digital=Path(digital);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    references=json.loads(Path(reference_path).read_text())
    if references['source_image_sha256']!=image_identity(image_path)['image_sha256']:
        raise ValueError('Review points belong to a different scan')
    profile=json.loads((digital/'profile.json').read_text());entries=profile['entries']
    context=GeoContext.load(digital/'geocontext.json',image_path)
    with np.load(digital/'native_classification.npz') as z:
        labels=z['labels'];mask=z['mask'];transform=Affine(*z['transform'])
    inverse=~transform;source=Image.open(image_path).convert('RGB');previous_labels=None
    if previous is not None:
        with rasterio.open(previous) as ds:
            yy,xx=np.indices(labels.shape)
            sx=xx*transform.a+transform.c+.5;sy=yy*transform.e+transform.f+.5
            wx,wy=context.pixel_to_world(sx,sy)
            mx=((wx-ds.transform.c)/ds.transform.a-.5).astype('float32')
            my=((wy-ds.transform.f)/ds.transform.e-.5).astype('float32')
            previous_labels=cv2.remap(ds.read(1),mx,my,cv2.INTER_NEAREST)
    colors=np.full((max(e['unit_id'] for e in entries)+1,3),255,np.uint8)
    codes={0:'OUTSIDE'}
    for e in entries:colors[e['unit_id']]=e['color_rgb'];codes[e['unit_id']]=e['code_raw']
    selected=[p for p in references['points'] if p['review_status']=='source_checked']
    rows=[];sheet=Image.new('RGB',(900,len(selected)*180),'white');draw=ImageDraw.Draw(sheet)
    for index,point in enumerate(selected):
        sx,sy=point['source_pixel'];x,y=inverse*(sx+.5,sy+.5);x,y=int(x),int(y)
        def vote(a):
            values=a[max(0,y-1):min(len(a),y+2),max(0,x-1):min(a.shape[1],x+2)]
            return codes.get(int(np.bincount(values.ravel()).argmax()),'UNKNOWN')
        predicted=vote(labels);old=vote(previous_labels) if previous_labels is not None else None
        row={'point_id':point['point_id'],'source_x':sx,'source_y':sy,'expected':point['expected_code'],
             'predicted':predicted,'match':predicted==point['expected_code'],
             'previous':old,'previous_match':old==point['expected_code'] if old is not None else None}
        rows.append(row)
        title=f"{point['point_id']}: source {point['expected_code']} | previous {old} | current {predicted} | {'MATCH' if row['match'] else 'MISMATCH'}"
        draw.text((5,index*180+2),title,fill='black')
        native_crop=source.crop((sx-55,sy-45,sx+55,sy+45))
        patches=[('SOURCE',native_crop)]
        for name,a in [('PREVIOUS',previous_labels),('CURRENT',labels)]:
            if a is None:continue
            patch=Image.fromarray(colors[a]).crop((x-round(55/transform.a),y-round(45/transform.e),x+round(55/transform.a),y+round(45/transform.e)))
            patches.append((name,patch))
        for column,(name,patch) in enumerate(patches):
            patch=patch.resize((220,140),Image.Resampling.NEAREST if name!='SOURCE' else Image.Resampling.LANCZOS)
            px=column*300;py=index*180+35;sheet.paste(patch,(px,py))
            draw.text((px,py-15),name,fill='black')
            draw.line((px+106,py+70,px+114,py+70),fill='red',width=1)
            draw.line((px+110,py+66,px+110,py+74),fill='red',width=1)
    # Split long sheets so every source crop stays readable in image viewers.
    for start in range(0,len(rows),13):
        sheet.crop((0,start*180,900,min(len(rows),start+13)*180)).save(output/f'point_review_{start//13+1:02}.png')
    summary={'status':'development_source_agreement_only','map_accuracy_certified':False,
             'reference_method':references['reference_method'],
             'scored_points':len(rows),'matched_points':sum(r['match'] for r in rows),
             'previous_matched_points':sum(r['previous_match'] is True for r in rows) if previous else None,
             'limitations':['Convenience points chosen and reviewed by the assistant, not an independent expert sample.',
                            'Algorithm development used these diagnostic scores; this is not unseen test accuracy.',
                            'Point agreement does not measure contact geometry, all unit areas, faults or omitted features.'],
             'points':rows}
    (output/'source_agreement.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    with (output/'source_agreement.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('points','limitations')},ensure_ascii=False,indent=2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map',required=True);parser.add_argument('--digital',required=True)
    parser.add_argument('--references',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--previous')
    args=parser.parse_args();compare(args.map,args.digital,args.references,args.output,args.previous)


if __name__=='__main__':main()
