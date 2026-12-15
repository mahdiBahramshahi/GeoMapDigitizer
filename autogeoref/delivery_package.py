"""Finalize a reproducible run as a review ZIP; never mark accuracy certified."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from .gis_export import validate_geopackage
from .project_paths import relativize_project


def complete_delivery(root,result,*,qgis=True,pilot=False):
    root=Path(root).resolve()
    folder=Path(result['geopackage']).parent;run=folder.parent
    validate_geopackage(folder/'digital_map.gpkg')
    legacy_program=root/'qgis_delivery.py'
    if (root/'autogeoref/qgis_delivery.py').is_file():
        program=['-m','autogeoref.qgis_delivery']
    elif legacy_program.is_file():
        program=[str(legacy_program)]
    else:
        program=[]
    python=Path(os.getenv('QGIS_PYTHON','/Applications/QGIS-LTR.app/Contents/MacOS/bin/python3'))
    if qgis and not pilot and python.is_file() and program:
        environment=os.environ.copy();environment.update(QT_QPA_PLATFORM='offscreen',
            PROJ_LIB='/Applications/QGIS-LTR.app/Contents/Resources/proj',
            QGIS_PREFIX_PATH='/Applications/QGIS-LTR.app/Contents/MacOS',
            QGIS_CUSTOM_CONFIG_PATH=str(Path(tempfile.gettempdir())/'automatic-qgis-delivery'))
        print('Building and reopening the categorized QGIS project',flush=True)
        with (run/'qgis_build.log').open('w') as log:
            subprocess.run([str(python.absolute()),*program,str(folder.resolve())],
                           cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        validate_geopackage(folder/'digital_map.gpkg')
    result['review_archive']=str(run/(run.parent.name+'_review.zip'))
    qgis_path=folder/('ASMARI.qgz' if pilot else 'digital_map.qgz')
    if qgis_path.is_file():
        relativize_project(qgis_path,folder)
        result['qgis_project']=str(qgis_path)
    (folder/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (run/'README_DELIVERY.txt').write_text(
        'Automatically generated review delivery. Geological accuracy is not certified.\n'
        'Extract the ZIP completely before opening GIS files.\n'
        'Open digital/'+qgis_path.name+' in QGIS when present; source colors are also embedded in the GeoPackage.\n'
        'Open digital/digital_map.gpkg or add the Shapefiles with all their companion files.\n'
        'Check digital/quality_report.json and profile_review/index.html.\n'
        'Input preparation provenance is stored in profile.json. A supplied/manual profile is not automatic legend extraction.\n',encoding='utf-8')
    files=[p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    for extra in ['profile.json','geocontext.json','preparation.json','frame_preview.jpg','README_DELIVERY.txt']:
        if (run/extra).is_file():files.append(run/extra)
    for extra in ['profile_review','legend']:
        if (run/extra).is_dir():files.extend(p for p in (run/extra).rglob('*') if p.is_file())
    archive=Path(result['review_archive']);temporary=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as target:
        for path in sorted(set(files)):target.write(path,path.relative_to(run))
    with zipfile.ZipFile(temporary) as target:
        if target.testzip():raise ValueError('Review archive checksum failure')
        manifest={'files':len(target.namelist()),'zip_crc_valid':True,'archive':str(archive),'bytes':temporary.stat().st_size}
    temporary.replace(archive)
    (run/'package_verification.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return result
