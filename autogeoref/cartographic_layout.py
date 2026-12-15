"""A map-first layout with Persian legend, matching the user's supplied example."""
from pathlib import Path
import json
import math

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as PlotPolygon
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator,ScalarFormatter
from shapely.geometry import box

from .digital_layout import display_text


def _north_rose(ax):
    cx,cy=.067,.918;r=.047
    ax.add_patch(Rectangle((cx-.062,cy-.077),.125,.151,transform=ax.transAxes,fc='white',ec='black',lw=.5,zorder=20))
    for i in range(8):
        angle=math.pi/2+i*math.pi/4
        outer=(cx+r*math.cos(angle),cy+r*math.sin(angle))
        left=(cx+.014*math.cos(angle+.7),cy+.014*math.sin(angle+.7))
        right=(cx+.014*math.cos(angle-.7),cy+.014*math.sin(angle-.7))
        ax.add_patch(PlotPolygon([outer,left,(cx,cy)],transform=ax.transAxes,fc='black',ec='black',lw=.3,zorder=21))
        ax.add_patch(PlotPolygon([outer,(cx,cy),right],transform=ax.transAxes,fc='white',ec='black',lw=.3,zorder=21))
    for text,dx,dy in [('N',0,.061),('S',0,-.061),('W',-.055,0),('E',.055,0)]:
        ax.text(cx+dx,cy+dy,text,transform=ax.transAxes,ha='center',va='center',fontsize=8,zorder=22)


def _scale(ax,bounds):
    xmin,ymin,xmax,ymax=bounds;width=xmax-xmin;height=ymax-ymin
    desired=width*.34;power=10**int(math.floor(math.log10(desired)))
    length=max(v*power for v in (1,2,5,10) if v*power<=desired)
    start=xmin+.018*width;base=ymin+.022*height;bar_h=.007*height
    ax.add_patch(Rectangle((xmin,ymin),length+.10*width,.072*height,fc='white',ec='black',lw=.4,zorder=25))
    for i in range(4):
        ax.add_patch(Rectangle((start+i*length/4,base),length/4,bar_h,fc='black' if i%2==0 else 'white',ec='black',lw=.4,zorder=26))
        ax.text(start+i*length/4,base+bar_h*1.8,f'{i*length/4000:g}',ha='center',fontsize=7,zorder=26)
    ax.text(start+length,base+bar_h*1.8,f'{length/1000:g}',ha='center',fontsize=7,zorder=26)
    ax.text(start+length+.012*width,base,display_text('کیلومتر'),fontsize=7,zorder=26)


def export_cartographic_layout(gpkg,profile,output_path,*,extent=None,extent_crs=None,dpi=220):
    gpkg,output_path=Path(gpkg),Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    geology=gpd.read_file(gpkg,layer='geology')
    extent_crs=extent_crs or geology.estimate_utm_crs().to_string()
    geology=geology.to_crs(extent_crs)
    lines=gpd.read_file(gpkg,layer='lines').to_crs(extent_crs)
    points=gpd.read_file(gpkg,layer='points').to_crs(extent_crs)
    inundation=gpd.read_file(gpkg,layer='inundation').to_crs(extent_crs)
    if extent is not None:
        extent=list(map(float,extent))
        if len(extent)!=4 or not(extent[0]<extent[2] and extent[1]<extent[3]):raise ValueError('Invalid map extent')
        clipping=box(*extent)
        geology=geology.loc[geology.intersects(clipping)].copy();geology.geometry=geology.geometry.intersection(clipping)
        geology=geology.loc[geology.geometry.map(lambda g:g.area>0)]
        lines=lines.loc[lines.intersects(clipping)].copy();lines.geometry=lines.geometry.intersection(clipping)
        lines=lines.loc[lines.geometry.map(lambda g:g.length>0)]
        points=points.loc[points.intersects(clipping)].copy()
        inundation=inundation.loc[inundation.intersects(clipping)].copy();inundation.geometry=inundation.geometry.intersection(clipping)
    else:extent=geology.total_bounds.tolist()
    if geology.empty:raise ValueError('Extent outside the map')
    xmin,ymin,xmax,ymax=extent;aspect=(xmax-xmin)/(ymax-ymin)
    page_width=11.69;map_width=8.65;map_height=map_width/aspect
    page_height=map_height+.65
    fig=plt.figure(figsize=(page_width,page_height))
    bottom=.30/page_height;left=.35/page_width
    ax=fig.add_axes([left,bottom,map_width/page_width,map_height/page_height])
    legend_ax=fig.add_axes([(map_width+.45)/page_width,bottom,2.48/page_width,map_height/page_height])
    legend_ax.set_xlim(0,1);legend_ax.set_ylim(0,1);legend_ax.set_xticks([]);legend_ax.set_yticks([])
    for spine in legend_ax.spines.values():spine.set_linewidth(.65)
    entries={e['unit_id']:e for e in profile['entries']};visible=set(int(v) for v in geology.cluster_id)
    with matplotlib.rc_context({'hatch.linewidth':.15}):
        for unit_id in sorted(visible):
            entry=entries[unit_id];layer=geology.loc[geology.cluster_id==unit_id]
            hatch=entry.get('cartographic_hatch')
            # '~' is not a Matplotlib hatch. The original wavy motif is kept
            # in source samples, while a sparse line pattern identifies Tukak.
            if hatch=='~':hatch='---'
            layer.plot(ax=ax,color=entry['color_hex'],edgecolor='#252925',linewidth=.19,hatch=None if entry.get('pattern_color') else hatch,zorder=1)
            if entry.get('pattern_color') and hatch:
                layer.plot(ax=ax,facecolor='none',edgecolor=entry['pattern_color'],linewidth=0,hatch=hatch,zorder=1.1)
    styles={
        'contour':('#a7906c',.22,'-','خط توپوگرافی'),
        'drainage':('#159fc6',.36,'-','آبراهه'),
        'structure_unspecified':('#bd6971',.38,':','خط ساختاری؛ نوع نامشخص'),
        'anticline':('#ce2236',.65,'--','محور تاقدیس'),
        'fault':('#c7192c',.85,'-','گسل'),
        'legend_line_candidate':('#6d5964',.45,'-','خطوط راهنما؛ نیازمند بررسی'),
    }
    for kind,(color,width,style,label) in styles.items():
        part=lines.loc[lines.feature_type==kind]
        if not part.empty:
            colors=part['color_hex'].fillna(color) if kind=='legend_line_candidate' else color
            part.plot(ax=ax,color=colors,linewidth=width,linestyle=style,zorder=5 if kind in ['fault','anticline'] else 2)
    if not inundation.empty:
        inundation.plot(ax=ax,facecolor='none',edgecolor='#64cfc9',linewidth=0,hatch='---',zorder=3)
    if not points.empty:points.plot(ax=ax,color='#cc2338',marker='x',markersize=12,linewidth=.65,zorder=9)
    # Labels are real source codes, with no arbitrary cluster numbers.
    map_area=(xmax-xmin)*(ymax-ymin)
    for unit_id in sorted(visible):
        entry=entries[unit_id];code=entry.get('code_raw')
        if not code:continue
        part=geology.loc[geology.cluster_id==unit_id].copy();part['area']=part.geometry.area
        for _,row in part.nlargest(3,'area').iterrows():
            if row['area']<map_area*.001:continue
            point=row.geometry.representative_point()
            ax.text(point.x,point.y,code,fontsize=6.5,ha='center',va='center',fontstyle='italic',zorder=8)
    ax.set_xlim(xmin,xmax);ax.set_ylim(ymin,ymax);ax.set_aspect('equal')
    target=(xmax-xmin)/6;power=10**math.floor(math.log10(target));grid=min((1,2,3,5,10),key=lambda v:abs(v*power-target))*power
    ax.xaxis.set_major_locator(MultipleLocator(grid));ax.yaxis.set_major_locator(MultipleLocator(grid))
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False));ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain',useOffset=False);ax.tick_params(labelsize=7,direction='out',top=True,right=True,length=4,pad=2)
    ax.tick_params(axis='y',labelrotation=90)
    ax.grid(color='#777777',linewidth=.35,alpha=.65,zorder=7)
    for spine in ax.spines.values():spine.set_linewidth(.7)
    _north_rose(ax);_scale(ax,extent)
    # Sidebar: line symbols and stratigraphically ordered formations.
    legend_ax.text(.5,.977,display_text('راهنمای نقشه'),ha='center',va='top',fontsize=12,fontweight='bold')
    y=.925;dy=min(.034, .40/max(1,len(visible)))
    line_kinds=[kind for kind in ['drainage','contour','fault','anticline','structure_unspecified','legend_line_candidate'] if kind in set(lines.feature_type)]
    for kind in line_kinds:
        color,width,style,label=styles[kind]
        legend_ax.plot([.06,.30],[y,y],color=color,lw=max(.5,width),linestyle=style)
        legend_ax.text(.95,y,display_text(label),ha='right',va='center',fontsize=8.1)
        y-=dy
    if not inundation.empty:
        legend_ax.add_patch(Rectangle((.06,y-.009),.24,.018,fc='white',ec='#64cfc9',hatch='---',lw=.3))
        legend_ax.text(.95,y,display_text('اراضی آب‌گرفتگی'),ha='right',va='center',fontsize=8.1);y-=dy
    if not points.empty:
        legend_ax.plot([.18],[y],color='#cc2338',marker='x',ms=4)
        point_names={e.get('description_fa') or e.get('description_en') for e in profile.get('point_symbols',[])}-{None}
        point_label=next(iter(point_names)) if len(point_names)==1 else 'نمادهای نقطه‌ای'
        legend_ax.text(.95,y,display_text(point_label),ha='right',va='center',fontsize=8.1);y-=dy
    y-=.012
    legend_ax.text(.5,y,display_text('واحدهای زمین‌شناسی'),ha='center',va='center',fontsize=10.2,fontweight='bold');y-=.034
    for entry in profile['entries']:
        if entry['unit_id'] not in visible:continue
        hatch=entry.get('cartographic_hatch');hatch='---' if hatch=='~' else hatch
        legend_ax.add_patch(Rectangle((.06,y-.010),.24,.022,fc=entry['color_hex'],ec='black',hatch=None if entry.get('pattern_color') else hatch,lw=.4))
        if entry.get('pattern_color') and hatch:
            legend_ax.add_patch(Rectangle((.06,y-.010),.24,.022,fc='none',ec=entry['pattern_color'],hatch=hatch,lw=0))
        label=entry.get('description_fa') or entry.get('description_en') or entry.get('code_raw') or entry['unit_key']
        legend_ax.text(.95,y+.001,display_text(label),ha='right',va='center',fontsize=8.0)
        y-=dy*1.08
    map_name=profile.get('map_name_fa') or profile.get('map_name') or gpkg.stem
    legend_ax.text(.5,.055,display_text(map_name),ha='center',fontsize=8.5,fontweight='bold')
    source_note=' | '.join(str(v) for v in (profile.get('source_scale'),profile.get('source_year')) if v)
    legend_ax.text(.5,.033,source_note,ha='center',fontsize=7.5)
    legend_ax.text(.5,.014,str(extent_crs),ha='center',fontsize=7)
    fig.text(left,.07/page_height,display_text(f'{map_name} — برای بازبینی و تأیید'),fontsize=7,color='#555555')
    output_path=output_path.resolve();fig.savefig(output_path,format='pdf',dpi=dpi)
    fig.savefig(output_path.with_suffix('.svg'),format='svg',dpi=dpi)
    fig.savefig(output_path.with_suffix('.png'),format='png',dpi=dpi)
    plt.close(fig)
    result={'pdf':str(output_path),'svg':str(output_path.with_suffix('.svg')),'png':str(output_path.with_suffix('.png')),
            'extent':extent,'extent_crs':extent_crs,'visible_units':sorted(visible),'vector_only':True,
            'layout_reference':profile.get('layout_reference'),'review_status':'pending_user_acceptance'}
    output_path.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result
