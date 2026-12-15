"""Source-code guided geological classification. No map-specific IDs or coordinates.

OCR readings are machine evidence, not ground truth. Geographical correctness
still requires an independent review. Validation checkpoints are never inputs.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.segmentation import slic
from threadpoolctl import threadpool_limits
from PIL import Image

from .map_digitization import rgb_lab
from .legend_classification import swatch_color
from .legend_learning import classify_source_legend
from .map_code_evidence import validate_bundle


def source_palette(source,entries):
    """Recover a distinct saturated strip in a sample mixed with its neighbor.

    Only nearly duplicate dominant palettes are eligible. The alternate must
    occupy a substantial part of the actual source sample and differ from all
    other dominant swatches; it is not an invented class color.
    """
    colors=np.uint8([swatch_color(source,e['sample_bbox']) for e in entries])
    refs=rgb_lab(colors[None])[0];recovered={}
    for i,entry in enumerate(entries):
        distances=np.linalg.norm(refs-refs[i],axis=1);distances[i]=np.inf
        if distances.min()>3:continue
        pixels=np.asarray(source.crop(entry['sample_bbox'])).reshape(-1,3)
        bins,counts=np.unique(pixels.astype(int)//12,axis=0,return_counts=True)
        baseline=cv2.cvtColor(colors[i][None,None],cv2.COLOR_RGB2HSV)[0,0]
        # Colored hatching on a neutral swatch is texture evidence; it must
        # not replace the base fill with the hatch-ink color.
        if baseline[1]<40:continue
        for k in np.argsort(counts)[::-1]:
            if counts[k]<.065*len(pixels):break
            sample=np.median(pixels[np.all(pixels//12==bins[k],axis=1)],axis=0).astype('uint8')
            hsv=cv2.cvtColor(sample[None,None],cv2.COLOR_RGB2HSV)[0,0]
            if int(hsv[1])<int(baseline[1])+15 or hsv[2]<80:continue
            distance=np.linalg.norm(refs-rgb_lab(sample[None,None])[0,0],axis=1)
            distance[i]=np.inf
            if distance.min()<8:continue
            colors[i]=sample;recovered[entry['unit_id']]={'rgb':sample.astype(int).tolist(),'source_fraction':float(counts[k]/len(pixels))}
            break
    return colors,recovered


def glyph_background(image,bbox):
 l,t,r,b=map(int,bbox);l=max(0,l-3);t=max(0,t-3);r=min(image.shape[1],r+3);b=min(image.shape[0],b+3);a=image[t:b,l:r];gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
 black=((a.max(2)<155)&(a.max(2).astype(int)-a.min(2)<90)).astype('uint8')*255
 contours,hierarchy=cv2.findContours(black,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
 candidates=[]
 if hierarchy is not None:
  for i,c in enumerate(contours):
   if hierarchy[0,i,3]<0:continue
   x,y,w,h=cv2.boundingRect(c);area=cv2.contourArea(c)
   if area<2 or min(w,h)<3:continue
   if x+w/2>3+max(7,(r-l-6)*.30):continue
   if x<1 or y<1 or x+w>=len(a[0])-1 or y+h>=len(a)-1:continue
   cx=x+w/2;cy=y+h/2;score=area/(1+.08*(cx-5)**2+.03*(cy-a.shape[0]*.6)**2)
   mask=np.zeros(black.shape,'uint8');cv2.drawContours(mask,[c],-1,255,-1);mask[black>0]=0;values=a[mask>0]
   if not len(values):continue
   # Interior antialias pixels are darker than the paper/fill inside the glyph.
   bright=values[np.mean(values,axis=1)>=np.percentile(np.mean(values,axis=1),55)]
   color=np.median(bright,axis=0).astype(int).tolist();candidates.append((score,color,[l+cx,t+cy],area))
 if candidates:
  score,color,center,area=max(candidates,key=lambda x:x[0]);return dict(rgb=color,source_pixel=center,method='enclosed glyph interior',hole_area=area)
 # Sample the negative space of the FIRST/base glyph, not a superscript
 # or a neighboring lithology visible through a later letter's small hole.
 h=a.shape[0]-6;w=a.shape[1]-6;x0=3;y0=3+max(1,round(h*.24));x1=min(a.shape[1]-3,x0+max(6,round(h*.8)));y1=min(a.shape[0]-3,3+max(3,round(h*.94)))
 roi=a[y0:y1,x0:x1];bb=black[y0:y1,x0:x1];values=roi[bb==0]
 if len(values)<4:
  values=roi.reshape(-1,3);values=values[np.mean(values,axis=1)>=np.percentile(np.mean(values,axis=1),65)]
 color=np.median(values,axis=0).astype(int).tolist()
 return dict(rgb=color,source_pixel=[l+(x0+x1)/2,t+(y0+y1)/2],method='base glyph negative-space background')


def motif_maps(rgb,textmask=None, *, smooth=True):
 ink=((rgb.max(2)<150)&(rgb.max(2).astype(int)-rgb.min(2)<85)).astype('uint8')
 if textmask is not None:ink[textmask>0]=0
 n,labels,stats,cent=cv2.connectedComponentsWithStats(ink,8);maps=np.zeros((*ink.shape,3),'float32')
 for j in range(1,n):
  x,y,w,h,area=stats[j]
  if max(w,h)>9 or min(w,h)<1 or w/h<.4 or w/h>2.5:continue
  cx,cy=cent[j];small=max(w,h)<=3 and area<=8
  medium=3<=w<=7 and 3<=h<=7 and area>=4
  hollow=medium and area/(w*h)<.7
  for k,flag in enumerate([small,medium,hollow]):
   if flag:maps[round(cy),round(cx),k]=1
 if not smooth:return maps
 return np.stack([cv2.blur(maps[...,k],(41,41)) for k in range(3)],axis=2)


def caption_fill(patch,background):
    """Keep a measured caption's hue through lightness/ink-counter variation."""
    lab=rgb_lab(patch);fill=np.linalg.norm(lab-background,axis=2)<8
    chroma=np.linalg.norm(background[1:])
    if chroma>15:
        angle=np.abs((np.arctan2(lab[...,2],lab[...,1])-np.arctan2(background[2],background[1])+np.pi)%(2*np.pi)-np.pi)
        fill|=(angle<np.deg2rad(15))&(np.linalg.norm(lab[...,1:],axis=2)>15)&(np.abs(lab[...,0]-background[0])<20)
    return fill


def refine_hollow_fills(winner,means,measured,refs,source_motifs,ids,protected=None):
    """Resolve repeated hollow motifs locally, preserving the plain neighbor.

    Equal-color diamond fans may touch an unpatterned deposit. Averaging over
    their combined color component destroys the distinction. Each small region
    instead needs positive repetition of the source's hollow printed motif.
    """
    previous=winner.copy()
    if protected is None:protected=np.zeros(len(winner),bool)
    for i in range(len(ids)):
        family=np.flatnonzero(np.linalg.norm(refs-refs[i],axis=1)<5)
        if len(family)<2:continue
        density=source_motifs[family,2]
        if density.max()<.003 or density.min()>.25*density.max():continue
        pattern=family[np.argmax(density)];plain=family[np.argmin(density)]
        color_distance=np.linalg.norm((means-refs[pattern])*[.85,1,1.15],axis=1)
        eligible=np.isin(previous,ids[family])&(color_distance<14)
        positive=measured[:,2]>max(.0018,.25*density.max())
        winner[eligible&positive]=ids[pattern]
        # Missing motifs under a caption are not counter-evidence against
        # an already source-coded component: annotation removal masks them.
        winner[eligible&~positive&~protected]=ids[plain]
    return int((winner!=previous).sum())


def repair_annotation_islands(labels,mask,textmask,ids):
    """Repair tiny ink remnants using a neighbor INSIDE the map frame."""
    repair=np.zeros(mask.shape,bool)
    for unit in ids:
        selected=labels==unit;components,num=ndi.label(selected)
        size=np.bincount(components.ravel());thickness=ndi.distance_transform_edt(selected)
        maximum=np.asarray(ndi.maximum(thickness,components,np.arange(num+1)))
        eligible=(maximum<2.8)&(size<250);eligible[0]=False
        repair|=eligible[components]&(textmask>0)&mask
    if repair.any() and (mask&~repair).any():
        _,nearest=ndi.distance_transform_edt(repair|~mask,return_indices=True)
        labels[repair]=labels[nearest[0][repair],nearest[1][repair]]
    labels[~mask]=0
    return int(repair.sum())


def classify_scan_adaptive(source,rgb,mask,entries,transform,bundle,*,source_sha256,ink_policy='conservative'):
    """Return labels and traceable code landmarks from the current scan only."""
    from .map_code_evidence import code_key
    import hashlib,json
    validate_bundle(bundle,source_sha256,entries,source.size)
    evidence_digest=hashlib.sha256(json.dumps(bundle,sort_keys=True).encode()).hexdigest()
    observations=bundle['observations'];records=bundle['records']
    entries=[dict(e) for e in entries]
    bycode={e['code_raw']:e for e in entries};index={e['unit_id']:i for i,e in enumerate(entries)}
    native=np.asarray(source);inverse=~transform;scale=1/abs(transform.a)
    prior,_,margin,baseline_report=classify_source_legend(source,rgb,mask,entries,transform,ink_policy=ink_policy)
    # Native-DPI analysis preserves small scripts and lithological ribbons.
    # Explicitly remove recognized annotation boxes before segmentation. Glyph
    # counters and thick stems must not become independent geological islands.
    textmask=np.zeros(mask.shape,'uint8')
    for observation in observations:
     l,t,r,b=observation['bbox']
     if r-l>180 or not 4<b-t<35:continue
     x0,y0=inverse*(l-2,t-2);x1,y1=inverse*(r+2,b+2);cv2.rectangle(textmask,(max(0,int(x0)),max(0,int(y0))),(min(rgb.shape[1]-1,int(x1)),min(rgb.shape[0]-1,int(y1))),255,-1)
    text_only=textmask.copy()
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);bh=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((9,9),'uint8'));textmask[((bh>20)&mask)]=255;textmask[~mask]=0
    clean=cv2.inpaint(rgb,textmask,5,cv2.INPAINT_TELEA);clean=cv2.medianBlur(clean,5)
    with threadpool_limits(limits=2):segments=slic(clean,n_segments=max(1,int(mask.sum()/70)),compactness=4,sigma=.7,start_label=1,enforce_connectivity=True,channel_axis=-1,max_num_iter=8)
    segments[~mask]=0;n=int(segments.max())+1;counts=np.bincount(segments.ravel(),minlength=n);cleanlab=rgb_lab(clean);means=np.stack([np.bincount(segments.ravel(),weights=cleanlab[...,j].ravel(),minlength=n)/np.maximum(1,counts) for j in range(3)],axis=1)
    yc,xc=np.indices(mask.shape);cx=np.bincount(segments.ravel(),weights=xc.ravel(),minlength=n)/np.maximum(1,counts);cy=np.bincount(segments.ravel(),weights=yc.ravel(),minlength=n)/np.maximum(1,counts)
    motifs=motif_maps(rgb,text_only);mf=np.stack([np.bincount(segments.ravel(),weights=motifs[...,j].ravel(),minlength=n)/np.maximum(1,counts) for j in range(3)],axis=1)
    source_motifs=np.array([motif_maps(np.array(source.crop(e['sample_bbox']).resize((max(9,round((e['sample_bbox'][2]-e['sample_bbox'][0])*scale)),max(9,round((e['sample_bbox'][3]-e['sample_bbox'][1])*scale))),Image.Resampling.LANCZOS))).mean((0,1)) for e in entries])
    sourcecolors=np.array([e.get('color_rgb') or swatch_color(source,e['sample_bbox']) for e in entries],np.uint8);refs=rgb_lab(sourcecolors[None])[0]
    seeds={};accepted=[]
    for r in records:
     if not r.get('accepted') or r.get('code') not in bycode:continue
     e=bycode[r['code']];idx=index[e['unit_id']];raw=max((code_key(s) for s in r.get('raw_texts',[])),key=len,default='')
     if r.get('reader')=='context OCR' and len(code_key(r['code']))>len(raw)+1 and not r.get('native_corroboration'):continue
     bg=glyph_background(native,r['bbox']);bgrgb=np.uint8(bg['rgb']);background=rgb_lab(bgrgb[None,None])[0,0]
     cs=np.linalg.norm(refs[idx,1:]);cb=np.linalg.norm(background[1:]);hs=np.arctan2(refs[idx,2],refs[idx,1]);hb=np.arctan2(background[2],background[1]);angle=abs((hs-hb+np.pi)%(2*np.pi)-np.pi)
     x,y=inverse*tuple(r['center']);near=np.where(((cx-x)**2+(cy-y)**2)<34**2)[0];near=near[near>0]
     if not len(near):continue
     dsource=np.linalg.norm((means[near]-refs[idx])*[.85,1,1.15],axis=1);db=np.linalg.norm(means[near]-background,axis=1)
     incompatible=(cs>15 and cb>15 and angle>np.deg2rad(85)) or (cs<6 and cb>18)
     if incompatible:
      chroma=np.linalg.norm(means[near,1:],axis=1);hue=np.arctan2(means[near,2],means[near,1]);da=np.abs((hue-hs+np.pi)%(2*np.pi)-np.pi)
      plausible=(da<np.deg2rad(24))&(chroma>12) if cs>=6 else chroma<10
      if not plausible.any():continue
      near=near[plausible];dsource=dsource[plausible];db=np.linalg.norm(means[near]-refs[idx],axis=1)
     score=db+.30*np.sqrt((cx[near]-x)**2+(cy[near]-y)**2)
     # Printed motifs guide a caption back onto the matching nearby outcrop.
     close=np.linalg.norm(refs-refs[idx],axis=1)<5;close[idx]=False
     contrast=np.min(source_motifs[close],axis=0) if close.any() else source_motifs[idx]
     active=np.where((source_motifs[idx]>.003)&(source_motifs[idx]/(contrast+.0002)>4))[0]
     if len(active):
      td=np.mean(np.abs(np.log((mf[near][:,active]+.0002)/(source_motifs[idx,active]+.0002))),axis=1);score+=3.*td
     if dsource.min()<8 and np.min(db)>12:score=dsource+.25*np.sqrt((cx[near]-x)**2+(cy[near]-y)**2)
     k=int(near[np.argmin(score)])
     seeds.setdefault(e['unit_id'],set()).add(k);accepted.append(dict(r,unit_id=e['unit_id'],seed=k,background=bg))
    print('seeds',{next(e['code_raw'] for e in entries if e['unit_id']==k):len(v) for k,v in seeds.items()},flush=True)
    # Merge graph adjacency boundaries once; use appearance as traversal resistance.
    u=np.concatenate([segments[:,:-1][segments[:,:-1]!=segments[:,1:]],segments[:-1,:][segments[:-1,:]!=segments[1:,:]]]);v=np.concatenate([segments[:,1:][segments[:,:-1]!=segments[:,1:]],segments[1:,:][segments[:-1,:]!=segments[1:,:]]]);keep=(u>0)&(v>0);pairs=np.sort(np.column_stack([u[keep],v[keep]]),axis=1);pairs=np.unique(pairs,axis=0);u,v=pairs.T if len(pairs) else (np.array([],int),np.array([],int))
    color=np.linalg.norm((means[u]-means[v])*[.85,1,1.15],axis=1);length=np.maximum(1,np.hypot(cx[u]-cx[v],cy[u]-cy[v]));cost=length*(1+(color/3.)**2)
    graph=csr_matrix((np.r_[cost,cost],(np.r_[u,v],np.r_[v,u])),shape=(n,n))
    # Color-coherent connected components; labels propagate only inside them.
    parents=np.arange(n);mass=counts.astype(float).copy();component_mean=means.copy()
    def find(x):
     while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
     return x
    for edge in np.argsort(color):
     if color[edge]>5:break
     a,b=find(int(u[edge])),find(int(v[edge]))
     if a==b:continue
     if np.linalg.norm((component_mean[a]-component_mean[b])*[.85,1,1.15])>5:continue
     if mass[a]<mass[b]:a,b=b,a
     component_mean[a]=(component_mean[a]*mass[a]+component_mean[b]*mass[b])/(mass[a]+mass[b]);mass[a]+=mass[b];parents[b]=a
    component=np.array([find(i) for i in range(n)])
    ids=np.array([e['unit_id'] for e in entries]);votes=np.stack([np.bincount(segments.ravel(),weights=(prior==unit).ravel(),minlength=n) for unit in ids],axis=1);winner=ids[votes.argmax(1)]
    markers={}
    for unit,nodes in seeds.items():
     for k in nodes:markers.setdefault(component[k],[]).append((k,unit))
    for cc,items in markers.items():
     unique=sorted(set(unit for k,unit in items));nodes=np.flatnonzero(component==cc)
     if len(unique)==1:winner[nodes]=unique[0];continue
     subgraph=graph[nodes][:,nodes];lookup={k:i for i,k in enumerate(nodes)};dist=[]
     for unit in unique:
      starts=[lookup[k] for k,c in items if c==unit]
      dist.append(dijkstra(subgraph,directed=False,indices=starts,min_only=True))
     winner[nodes]=np.array(unique)[np.argmin(dist,axis=0)]
    # A source-coded component supplies a print-calibrated prototype to other
    # components, but only replace a baseline when the fit improves materially.
    calibrated=[]
    for cc,items in markers.items():
     if len(set(c for k,c in items))!=1 or mass[cc]<40:continue
     unit=items[0][1];sources=[r for r in accepted if r['unit_id']==unit and component[r['seed']]==cc]
     support=sum(1 for r in accepted if r['unit_id']==unit and np.linalg.norm(component_mean[component[r['seed']]]-component_mean[cc])<5)
     global_font=any(r['reader']=='full mathematical source-font template' and '^' in (bycode[r['code']].get('code_latex') or '') for r in sources)
     calibrated.append((unit,component_mean[cc],sources,support>=2 or global_font))
    for cc in np.unique(component):
     if cc==0 or cc in markers:continue
     nodes=np.flatnonzero((component==cc)&(counts>0))
     if not len(nodes):continue
     unit=int(ids[np.argmax(np.sum(votes[nodes],axis=0))]);base=np.linalg.norm((component_mean[cc]-refs[index[unit]])*[.85,1,1.15]);best=(base,unit)
     center=np.array([np.average(cx[nodes],weights=counts[nodes]),np.average(cy[nodes],weights=counts[nodes])])
     for c,value,sources,global_ok in calibrated:
      if not global_ok and min(np.linalg.norm(center-np.array(inverse*tuple(r['center']))) for r in sources)>350:continue
      d=np.linalg.norm((component_mean[cc]-value)*[.85,1,1.15])
      if d+3<best[0]:best=(d,c)
     if best[0]<5:winner[nodes]=best[1]
     # Positive repeated black motifs distinguish equal-color source fills.
     color_distance=np.linalg.norm((refs-component_mean[cc])*[.85,1,1.15],axis=1);best_distance=color_distance.min();family=np.flatnonzero(color_distance<min(14,best_distance+5))
     if len(family)<2:continue
     if source_motifs[family,2].max()>.003 and source_motifs[family,2].min()<.25*source_motifs[family,2].max():continue
     measured=np.average(mf[nodes],axis=0,weights=counts[nodes]);spread=np.ptp(source_motifs[family],axis=0);active=np.where(spread>.003)[0]
     if not len(active):continue
     td=np.mean(np.abs(np.log((measured[active]+.0002)/(source_motifs[family][:,active]+.0002))),axis=1);costs=color_distance[family]+3*td;chosen=family[costs.argmin()]
     confident=np.any((source_motifs[chosen,active]>.003)&(measured[active]>np.maximum(.0018,.25*source_motifs[chosen,active])))
     if confident and td.min()<1.8:winner[nodes]=ids[chosen]
    code_supported=np.array([cc in markers for cc in component])
    local_motif_regions=refine_hollow_fills(winner,means,mf,refs,source_motifs,ids,code_supported)
    labels=winner[segments].astype('uint16');labels[~mask]=0
    # Repair thin unsupported ink islands using stable neighbors, not arbitrary
    # source colors. Actual narrow ribbons outside annotations remain unchanged.
    repaired_annotation_pixels=repair_annotation_islands(labels,mask,textmask,ids)
    # Restore printed captions through their measured fill. Inpainting can
    # otherwise leave holes classified as a neighboring unit inside Q/B/K.
    # A caption outside its outcrop must not repaint the adjacent lithology.
    caption_restored=0
    for reading in accepted:
        unit=reading['unit_id'];ref=refs[index[unit]]
        background=rgb_lab(np.uint8(reading['background']['rgb'])[None,None])[0,0]
        cs=np.linalg.norm(ref[1:]);cb=np.linalg.norm(background[1:])
        angle=abs((np.arctan2(ref[2],ref[1])-np.arctan2(background[2],background[1])+np.pi)%(2*np.pi)-np.pi)
        if (cs>15 and cb>15 and angle>np.deg2rad(40)) or (cs<6 and cb>18):continue
        l,t,r,b=reading['bbox'];x0,y0=inverse*(l-2,t-2);x1,y1=inverse*(r+2,b+2)
        x0,y0=max(0,int(x0)),max(0,int(y0));x1,y1=min(rgb.shape[1],int(x1)+1),min(rgb.shape[0],int(y1)+1)
        if x0>=x1 or y0>=y1:continue
        patch=rgb[y0:y1,x0:x1];valid=mask[y0:y1,x0:x1]
        fill=caption_fill(patch,background)
        if (fill&valid).sum()<.3*valid.size:continue
        black=(patch.max(2)<155)&(patch.max(2).astype(int)-patch.min(2)<90)
        restore=(fill|black)&valid
        current=labels[y0:y1,x0:x1];caption_restored+=int((restore&(current!=unit)).sum());current[restore]=unit
    labels[~mask]=0


    changed=(labels!=prior)&mask
    margin=margin.copy();margin[changed]=0
    report={
        'method':'Source legend baseline; annotation-aware SLIC; color-coherent graph propagation from printed codes; repeated motif checks',
        'training_source':'Source legend swatches and machine-read map codes only; no validation coordinates or manual map polygons',
        'accuracy_measured':False,
        'code_evidence_sha256':evidence_digest,
        'accepted_landmarks':len(accepted),
        'code_supported_units':sorted(seeds),
        'units_without_code_support':[int(c) for c in ids if c not in seeds],
        'color_components':int(len(np.unique(component))),
        'seeded_components':len(markers),
        'changed_baseline_pixels':int(changed.sum()),
        'caption_restored_pixels':caption_restored,
        'hollow_motif_refined_regions':local_motif_regions,
        'repaired_annotation_pixels':repaired_annotation_pixels,
        'margin_measure':'Baseline Lab margin; forced to zero after a code/motif override. This is not accuracy or confidence.',
        'baseline':baseline_report,
        'limits':['Machine code readings can be incorrect.',
                  'Narrow contacts and indistinguishable pale fills still require review.',
                  'This method has not demonstrated map-wide geological accuracy.']}
    return labels,clean,margin,report,accepted
