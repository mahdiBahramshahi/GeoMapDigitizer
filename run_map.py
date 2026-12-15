#!/usr/bin/env python3
"""Single-command entry point for the notebook workflow and new-map tests.

Examples:
  .venv/bin/python run_map.py
  .venv/bin/python run_map.py --map NEW.jpg --run-id test_01 --prepare-only
  .venv/bin/python run_map.py --map NEW.jpg --run-id test_01 --profile outputs/NEW/test_01/profile.json --offline
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'autogeoref-matplotlib'))


def resolve_file(value,root,*,map_file=False):
    path=Path(value).expanduser()
    choices=[path] if path.is_absolute() else ([root/path,root/'data/maps'/path] if map_file else [root/path])
    for candidate in choices:
        if candidate.is_file():return candidate.resolve()
    raise FileNotFoundError(f'File not found: {value}')


def build_parser():
    parser=argparse.ArgumentParser(description='Run the Asmari notebook workflow, or test ONE new map with its own coordinate evidence and source legend.')
    parser.add_argument('--root',type=Path,default=ROOT,help='Project root; defaults to this script directory, not the terminal working directory')
    parser.add_argument('--map',dest='map_file',help='Image filename in data/maps, project-relative path, or absolute path. Default: the Asmari notebook workflow')
    parser.add_argument('--run-id',help='Separate output folder for a new-map test; default test_01')
    parser.add_argument('--profile',help='This image\'s editable profile.json; never another image\'s profile')
    parser.add_argument('--refresh-profile',action='store_true',help='Regenerate a prepared profile; preserve the previous JSON under a timestamped backup')
    parser.add_argument('--georef',help='Previously validated geocontext.json for this exact image')
    parser.add_argument('--legend-json',help='Previously extracted legend.json for this image; use without API calls to regenerate a profile')
    parser.add_argument('--prepare-only',action='store_true',help='Write frame preview, editable profile and source-row review; stop before classification')
    parser.add_argument('--offline',action='store_true',help='No API calls. Requires existing coordinate evidence; absent profile/legend produces local OCR candidates')
    parser.add_argument('--allow-incomplete-legend',action='store_true',help='Explicitly allow a draft legend test; output is marked incomplete/unreviewed')
    parser.add_argument('--datum',choices=['WGS84','ED50'],default='WGS84',help='Actual source datum, not a detected or verified default')
    parser.add_argument('--utm-zone',type=int,choices=range(1,61),metavar='1..60',help='Required when printed coordinates are a projected UTM grid')
    parser.add_argument('--work-side',type=int,help='Longest analysis image side for new maps; default 2400. Does not set geological accuracy')
    parser.add_argument('--classifier',default='legend-learning',help='map-adaptive, legend-learning, color, or a classifier registered in classifier_plugins.json')
    parser.add_argument('--code-evidence',help='Source-bound automatic map-code reader JSON for --classifier map-adaptive')
    parser.add_argument('--min-region-area',type=int,default=64,help='Clean small low-contrast regions below this area in working pixels; 0 disables')
    parser.add_argument('--region-contrast',type=float,default=8.0,help='Retain small regions with at least this Lab color difference')
    parser.add_argument('--simplify-pixels',type=float,default=1.0,help='Shared-boundary simplification tolerance in working pixels')
    parser.add_argument('--extract-symbols',action='store_true',help='Generate unverified line and point symbol candidates')
    parser.add_argument('--overwrite',action='store_true',help='Keep differing previous results under a timestamped backup')
    parser.add_argument('--extent',nargs=4,type=float,metavar=('XMIN','YMIN','XMAX','YMAX'),help='Additional selected-area layout, in a projected metric CRS')
    parser.add_argument('--extent-crs',help='Projected CRS of --extent; default estimated UTM of this map, e.g. EPSG:32640')
    parser.add_argument('--qgis',action='store_true',help='Also rebuild the editable QGIS project for the Asmari notebook mode (installed QGIS required)')
    parser.add_argument('--no-qgis',action='store_true',help='Skip optional installed-QGIS project generation; GIS, layouts and ZIP are still produced')
    return parser


def print_delivery(result):
    print('\nStatus:',result['status'])
    for title,key in [('GeoPackage','geopackage'),('Quality report','qa_report')]:
        print(title+':',result[key])
    if result.get('sample_layout'):print('Sample layout:',result['sample_layout']['pdf'])
    print('Full layout:',result['layout']['pdf'])
    print('Shapefiles:',str(Path(result['geopackage']).parent/'shapefiles'))
    if result.get('review_archive'):print('Review ZIP:',result['review_archive'])
    if result.get('qgis_project'):print('QGIS project:',result['qgis_project'])


def run(args):
    root=args.root.expanduser().resolve()
    if args.refresh_profile and args.profile:raise ValueError('Choose --profile or --refresh-profile, not both')
    if args.work_side is not None and not 128<=args.work_side<=20000:raise ValueError('--work-side must be between 128 and 20000')
    if args.run_id and (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',args.run_id) or '..' in args.run_id):raise ValueError('Use a simple run ID such as test_01')
    if args.extent and not(args.extent[0]<args.extent[2] and args.extent[1]<args.extent[3]):raise ValueError('Invalid extent bounds')
    pilot=not(args.profile or args.refresh_profile or args.georef or args.legend_json or args.run_id or args.work_side or args.code_evidence)
    if args.map_file:
        image=resolve_file(args.map_file,root,map_file=True)
        pilot=pilot and image==(root/'data/maps/ASMARI.jpg').resolve()
    else:
        if not pilot:raise ValueError('Specify --map when using a profile, georeference, run ID or analysis resolution')
        image=root/'data/maps/ASMARI.jpg'
    if args.extent_crs:
        from pyproj import CRS
        crs=CRS(args.extent_crs)
        if not crs.is_projected or not crs.axis_info or abs(crs.axis_info[0].unit_conversion_factor-1)>1e-9:
            raise ValueError('--extent-crs must be projected in metres; use this map\'s UTM CRS')
    if pilot:
        if args.datum!='WGS84' or args.utm_zone:raise ValueError('The stored Asmari notebook georeference uses WGS84; a different datum requires a separately prepared run')
        from autogeoref.asmari_pilot import prepare_asmari,run_asmari_pilot
        print('Running the Asmari notebook workflow; no external API calls.',flush=True)
        if args.prepare_only:
            *_,output,payload=prepare_asmari(root)
            print('Legend review:',output/'legend/legend_review.html');return {'status':'prepared_for_review'}
        # Match DIGITAL_OVERWRITE=True in the notebook: differing prior
        # Asmari outputs are retained under a timestamped backup.
        result=run_asmari_pilot(root,overwrite=True)
        if args.extent:
            from autogeoref.map_runner import read_json
            from autogeoref.cartographic_layout import export_cartographic_layout
            profile=read_json(Path(result['geopackage']).parent/'legend_profile.json')
            result['area_layout']=export_cartographic_layout(result['geopackage'],profile,root/'outputs/ASMARI/approval_v1/layouts/cli_area.pdf',extent=args.extent,extent_crs=args.extent_crs)
        if args.qgis:
            app=Path('/Applications/QGIS-LTR.app/Contents')
            python=app/'MacOS/bin/python3'
            if not python.is_file():raise FileNotFoundError('QGIS bundled Python not found. GIS/PDF outputs are ready; open the GeoPackage in your installed GIS.')
            env=os.environ.copy();env.update(QT_QPA_PLATFORM='offscreen',PROJ_LIB=str(app/'Resources/proj'),
                QGIS_PREFIX_PATH=str(app/'MacOS'),QGIS_CUSTOM_CONFIG_PATH=str(Path(tempfile.gettempdir())/'asmari-qgis-profile'))
            subprocess.run([str(python),'-m','autogeoref.qgis_asmari_project',str(root)],
                           cwd=ROOT,env=env,check=True,timeout=300)
        from autogeoref.delivery_package import complete_delivery
        result=complete_delivery(root,result,qgis=not args.no_qgis,pilot=True)
        print_delivery(result);return result
    from autogeoref.map_runner import prepare_map,digitize_profile,PreparationRequired
    output=root/'outputs'/image.stem/(args.run_id or 'test_01')
    profile_path=resolve_file(args.profile,root) if args.profile else None
    if profile_path is None and not args.refresh_profile and not args.legend_json and (output/'profile.json').is_file():
        profile_path=output/'profile.json'
        print('Using existing editable profile:',profile_path,flush=True)
    legend_json=resolve_file(args.legend_json,root) if args.legend_json else None
    georef=resolve_file(args.georef,root) if args.georef else None
    print('Image:',image,flush=True);print('Output:',output,flush=True)
    context,profile,prepared=prepare_map(image,root,output,profile_path=profile_path,legend_json=legend_json,
        georef=georef,offline=args.offline,datum=args.datum,utm_zone=args.utm_zone)
    print('Frame preview:',prepared['frame_preview']);print('Legend review:',prepared['legend_review']);print('Editable profile:',prepared['profile'])
    if args.prepare_only:return prepared
    status=profile.get('legend_status')
    if (status in ['incomplete','local_ocr_draft_needs_review'] or profile.get('excluded_rows')) and profile.get('review_status')!='reviewed' and not args.allow_incomplete_legend:
        raise PreparationRequired('Legend is incomplete. Continue preparation with --refresh-profile, or correct profile.json and set review_status="reviewed" after reviewing the source rows. Use --allow-incomplete-legend only for an explicit draft test.')
    result=digitize_profile(image,context,profile,output,work_side=args.work_side or 2400,
        overwrite=args.overwrite,extent=args.extent,extent_crs=args.extent_crs,classifier=args.classifier,
        code_evidence=resolve_file(args.code_evidence,root) if args.code_evidence else None,min_region_area=args.min_region_area,
        region_contrast=args.region_contrast,simplify_pixels=args.simplify_pixels,extract_symbols=args.extract_symbols)
    from autogeoref.delivery_package import complete_delivery
    result=complete_delivery(root,result,qgis=not args.no_qgis)
    print_delivery(result);return result


def main(argv=None):
    parser=build_parser();args=parser.parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        print('\nStopped. Completed preparation and API response caches are retained.',file=sys.stderr);return 130
    except Exception as exc:
        print(f'ERROR [{type(exc).__name__}]: {exc}',file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
