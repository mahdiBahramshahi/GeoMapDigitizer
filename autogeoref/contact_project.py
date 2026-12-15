"""Write portable QGIS project and Shapefile style using the same category field."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET
from uuid import uuid4
import zipfile


def write_project(folder, geology, entries):
    folder = Path(folder)
    style = ET.Element('qgis', version='3.40.0', styleCategories='Symbology|Labeling', labelsEnabled='1')
    renderer = ET.SubElement(style, 'renderer-v2', type='categorizedSymbol', attr='unit_id', symbollevels='0')
    categories = ET.SubElement(renderer, 'categories')
    symbols = ET.SubElement(renderer, 'symbols')
    for i, entry in enumerate(entries):
        title = ' · '.join(str(v) for v in (entry.get('code_raw'), entry.get('description_fa') or entry.get('description_en')) if v)
        ET.SubElement(categories, 'category', value=str(entry['unit_id']), type='long', label=title, symbol=str(i), render='true')
        symbol = ET.SubElement(symbols, 'symbol', name=str(i), type='fill', alpha='1')
        layer = ET.SubElement(symbol, 'layer', {'class': 'SimpleFill', 'enabled': '1'})
        options = ET.SubElement(layer, 'Option', type='Map')
        for name, value in {'color': ','.join(map(str, entry['color_rgb'])) + ',255', 'style': 'solid',
                            'outline_color': '55,48,42,255', 'outline_width': '0.10', 'outline_style': 'solid'}.items():
            ET.SubElement(options, 'Option', name=name, value=value, type='QString')
    settings = ET.SubElement(ET.SubElement(style, 'labeling', type='simple'), 'settings')
    text = ET.SubElement(settings, 'text-style', fieldName='FORMATION', isExpression='0', fontSize='8', textColor='35,32,28,255')
    ET.SubElement(text, 'text-buffer', bufferDraw='1', bufferSize='.6', bufferColor='255,255,255,255')
    ET.SubElement(settings, 'placement', placement='4')
    ET.ElementTree(style).write(folder / 'shapefiles/geology.qml', encoding='utf-8', xml_declaration=True)
    project = ET.Element('qgis', version='3.40.0', projectname='Geological contacts')
    srs = ET.Element('spatialrefsys', nativeFormat='Wkt')
    ET.SubElement(srs, 'wkt').text = geology.crs.to_wkt()
    authority = geology.crs.to_authority()
    if authority:
        ET.SubElement(srs, 'authid').text = ':'.join(authority)
    ET.SubElement(project, 'projectCrs').append(srs)
    projection = ET.SubElement(ET.SubElement(project, 'properties'), 'SpatialRefSys')
    ET.SubElement(projection, 'ProjectionsEnabled', type='int').text = '1'
    tree = ET.SubElement(project, 'layer-tree-group', checked='Qt::Checked', name='', expanded='1')
    layers = ET.SubElement(project, 'projectlayers')
    for key, title, source, kind, provider in [('geology', 'سازندها', './digital_map.gpkg|layername=geology', 'vector', 'ogr'),
                                               ('scan', 'اسکن مرجع', './map_georeferenced.tif', 'raster', 'gdal')]:
        layer_id = key + '_' + uuid4().hex
        ET.SubElement(tree, 'layer-tree-layer', id=layer_id, name=title, source=source, providerKey=provider,
                      checked='Qt::Checked' if key == 'geology' else 'Qt::Unchecked', expanded='1')
        layer = ET.SubElement(layers, 'maplayer', type=kind)
        for field, value in [('id', layer_id), ('layername', title), ('datasource', source), ('provider', provider)]:
            ET.SubElement(layer, field).text = value
        ET.SubElement(layer, 'srs').append(deepcopy(srs))
        if key == 'geology':
            layer.set('geometry', 'Polygon')
            layer.set('labelsEnabled', '1')
            layer.extend(deepcopy(list(style)))
    view = ET.SubElement(project, 'ProjectViewSettings')
    extent = ET.SubElement(view, 'DefaultViewExtent', dict(zip(['xmin', 'ymin', 'xmax', 'ymax'], map(str, geology.total_bounds))))
    extent.append(deepcopy(srs))
    with zipfile.ZipFile(folder / 'geology.qgz', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('geology.qgs', ET.tostring(project, encoding='utf-8', xml_declaration=True))
