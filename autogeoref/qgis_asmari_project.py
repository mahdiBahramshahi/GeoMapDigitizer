"""Build/reopen an editable QGIS project using the installed QGIS Python.

Run with QGIS's bundled Python, not the project's Python environment.
"""
import json
import math
import os
from pathlib import Path
import sys

from qgis.core import (QgsApplication,QgsProject,QgsCoordinateReferenceSystem,QgsCoordinateTransform,QgsReferencedRectangle,
 QgsVectorLayer,QgsFillSymbol,QgsLineSymbol,QgsMarkerSymbol,QgsRendererCategory,QgsCategorizedSymbolRenderer,
 QgsLinePatternFillSymbolLayer,QgsPointPatternFillSymbolLayer,QgsPalLayerSettings,QgsTextFormat,QgsVectorLayerSimpleLabeling,
 QgsPrintLayout,QgsLayoutSize,QgsLayoutPoint,QgsLayoutItemMap,QgsLayoutItemLegend,QgsLegendStyle,QgsLayoutItemScaleBar,
 QgsLayoutItemPicture,QgsLayoutItemMapGrid,QgsRectangle,QgsUnitTypes,QgsLayoutExporter)
from qgis.PyQt.QtGui import QColor,QFont
from qgis.PyQt.QtCore import Qt


def main(root):
    root=Path(root).resolve();folder=root/'outputs/ASMARI/approval_v1/digital'
    profile=json.loads((folder/'legend_profile.json').read_text())
    app=QgsApplication([],False)
    QgsApplication.setPrefixPath('/Applications/QGIS-LTR.app/Contents/MacOS',True)
    app.initQgis()
    project=QgsProject.instance();project.setCrs(QgsCoordinateReferenceSystem('EPSG:32639'));project.setEllipsoid('WGS84')
    names={'geology':'سازندها','faults':'گسل','fold_axes':'محور تاقدیس','drainage':'آبراهه','contours':'توپوگرافی',
           'unresolved_structures':'خطوط ساختاری','inundation':'اراضی آب‌گرفتگی','points':'چشمهٔ گوگردی'}
    layers={}
    for key,name in names.items():
        layer=QgsVectorLayer(str(folder/'digital_map.gpkg')+'|layername='+key,name,'ogr')
        if not layer.isValid():raise RuntimeError('QGIS could not read '+key)
        if not layer.featureCount():continue
        if key=='geology':
            categories=[]
            for entry in profile['entries']:
                symbol=QgsFillSymbol.createSimple({'color':entry['color_hex'],'outline_color':'35,35,35,255','outline_width':'.08'})
                hatch=entry.get('cartographic_hatch')
                if hatch and '.' in hatch:
                    pattern=QgsPointPatternFillSymbolLayer.create({'distance_x':'1.5','distance_y':'1.5'})
                    pattern.setSubSymbol(QgsMarkerSymbol.createSimple({'name':'circle','color':'#282828','size':'.15','outline_style':'no'}))
                    symbol.appendSymbolLayer(pattern)
                elif hatch:
                    for angle in ([0,90] if '+' in hatch else [45] if '/' in hatch else [0]):
                        pattern=QgsLinePatternFillSymbolLayer.create({'angle':str(angle),'distance':'2.0','line_width':'.08','color':'#353535'})
                        symbol.appendSymbolLayer(pattern)
                categories.append(QgsRendererCategory(entry['unit_id'],symbol,entry['description_fa']))
            layer.setRenderer(QgsCategorizedSymbolRenderer('unit_id',categories))
            settings=QgsPalLayerSettings();settings.fieldName='if("area_m2" > 500000, "code_raw", NULL)';settings.isExpression=True
            settings.placement=QgsPalLayerSettings.Horizontal
            fmt=QgsTextFormat();fmt.setFont(QFont('DejaVu Sans',7));fmt.setSize(7)
            settings.setFormat(fmt);layer.setLabeling(QgsVectorLayerSimpleLabeling(settings));layer.setLabelsEnabled(True)
        elif key=='points':
            layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({'name':'cross2','size':'1.8','color':'#cf2338','outline_width':'.25'}))
        elif key=='inundation':
            symbol=QgsFillSymbol.createSimple({'color':'255,255,255,0','outline_style':'no'})
            symbol.appendSymbolLayer(QgsLinePatternFillSymbolLayer.create({'angle':'0','distance':'1','line_width':'.1','color':'#76d5cf'}))
            layer.renderer().setSymbol(symbol)
        else:
            color,width,style={'faults':('#c7192c','.3','solid'),'fold_axes':('#ce2236','.22','dash'),
             'drainage':('#159fc6','.15','solid'),'contours':('#ad956e','.09','solid'),
             'unresolved_structures':('#bb6370','.14','dot')}[key]
            layer.renderer().setSymbol(QgsLineSymbol.createSimple({'line_color':color,'line_width':width,'line_style':style}))
        project.addMapLayer(layer);layers[key]=layer
        layer.saveNamedStyle(str(folder/(key+'.qml')))
    draw_order=[layers[k] for k in ['points','faults','fold_axes','unresolved_structures','drainage','contours','inundation','geology'] if k in layers]
    project.layerTreeRoot().setHasCustomLayerOrder(True);project.layerTreeRoot().setCustomLayerOrder(draw_order)
    transform=QgsCoordinateTransform(layers['geology'].crs(),project.crs(),project)
    extent=transform.transformBoundingBox(layers['geology'].extent())
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent,project.crs()))
    # Compass is a vector asset stored with the editable project.
    compass=folder/'north_rose.svg'
    compass.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="140" viewBox="0 0 120 140"><rect width="120" height="140" fill="white" stroke="black"/><text x="60" y="15" text-anchor="middle" font-size="14">N</text><text x="60" y="136" text-anchor="middle" font-size="14">S</text><text x="9" y="77" text-anchor="middle" font-size="12">W</text><text x="111" y="77" text-anchor="middle" font-size="12">E</text><g transform="translate(60,75)"><path d="M0,-47 L10,-10 L47,0 L10,10 L0,47 L-10,10 L-47,0 L-10,-10 Z" fill="white" stroke="black"/><path d="M0,-47 L0,0 L10,-10 Z M47,0 L0,0 L10,10 Z M0,47 L0,0 L-10,10 Z M-47,0 L0,0 L-10,-10 Z" fill="black"/></g></svg>')
    for title,rect in [('اسماری کامل',extent),('محدودهٔ نمونه',QgsRectangle(385500,3486000,403100,3500500))]:
        layout=QgsPrintLayout(project);layout.initializeDefaults();layout.setName(title)
        map_width=220.;map_height=map_width*rect.height()/rect.width();page_height=max(210.,map_height+20.)
        layout.pageCollection().pages()[0].setPageSize(QgsLayoutSize(297,page_height))
        map_item=QgsLayoutItemMap(layout);layout.addLayoutItem(map_item)
        map_item.attemptMove(QgsLayoutPoint(10,8));map_item.attemptResize(QgsLayoutSize(map_width,map_height))
        map_item.setCrs(project.crs());map_item.setLayers(draw_order);map_item.setKeepLayerSet(True);map_item.zoomToExtent(rect);map_item.setFrameEnabled(True)
        grid=map_item.grid();grid.setEnabled(True);grid.setCrs(project.crs())
        step=3000 if rect.width()<25000 else 10000
        grid.setIntervalX(step);grid.setIntervalY(step);grid.setAnnotationEnabled(True);grid.setAnnotationPrecision(0)
        grid.setAnnotationFont(QFont('DejaVu Sans',7));grid.setLineSymbol(QgsLineSymbol.createSimple({'line_color':'#999999','line_width':'.10'}))
        grid.setAnnotationDirection(QgsLayoutItemMapGrid.Vertical,QgsLayoutItemMapGrid.Left)
        for side in [QgsLayoutItemMapGrid.Top,QgsLayoutItemMapGrid.Right]:
            grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll,side)
        grid.setFrameStyle(QgsLayoutItemMapGrid.ExteriorTicks);grid.setFrameWidth(1.5)
        legend=QgsLayoutItemLegend(layout);layout.addLayoutItem(legend);legend.setTitle('راهنمای نقشه')
        legend.setAutoUpdateModel(False);tree=legend.model().rootGroup();tree.removeAllChildren()
        for key in ['drainage','contours','faults','fold_axes','unresolved_structures','points','inundation','geology']:
            if key in layers:tree.addLayer(layers[key])
        legend.setLinkedMap(map_item);legend.setLegendFilterByMapEnabled(True)
        legend.setStyleFont(QgsLegendStyle.Title,QFont('DejaVu Sans',11,QFont.Bold))
        for style in [QgsLegendStyle.Group,QgsLegendStyle.Subgroup,QgsLegendStyle.SymbolLabel]:legend.setStyleFont(style,QFont('DejaVu Sans',8))
        legend.setTitleAlignment(Qt.AlignHCenter);legend.setSymbolWidth(12);legend.setSymbolHeight(4)
        legend.attemptMove(QgsLayoutPoint(233,8));legend.attemptResize(QgsLayoutSize(60,map_height));legend.setFrameEnabled(True)
        picture=QgsLayoutItemPicture(layout);layout.addLayoutItem(picture);picture.setPicturePath(str(compass))
        picture.attemptMove(QgsLayoutPoint(12,10));picture.attemptResize(QgsLayoutSize(20,24))
        scale=QgsLayoutItemScaleBar(layout);layout.addLayoutItem(scale);scale.setStyle('Single Box');scale.setLinkedMap(map_item)
        scale.setUnits(QgsUnitTypes.DistanceKilometers);scale.setUnitLabel('Kilometers');scale.setNumberOfSegments(4);scale.setNumberOfSegmentsLeft(0)
        scale.setUnitsPerSegment(2 if rect.width()<25000 else 5);scale.setFont(QFont('DejaVu Sans',7))
        scale.setBackgroundEnabled(True);scale.setBackgroundColor(QColor('white'));scale.attemptMove(QgsLayoutPoint(12,8+map_height-12))
        project.layoutManager().addLayout(layout)
    path=folder/'ASMARI.qgz';project.setFileName(str(path))
    if not project.write():raise RuntimeError('Could not save QGIS project')
    # Read it back through QGIS itself rather than assuming XML is valid.
    expected=len(layers);project.clear()
    if not project.read(str(path)):raise RuntimeError('QGIS project readback failed')
    assert len(project.mapLayers())==expected and all(l.isValid() for l in project.mapLayers().values())
    assert len(project.layoutManager().layouts())==2
    # Render the saved, reopened layout to verify its actual symbols and text.
    sample=project.layoutManager().layoutByName('محدودهٔ نمونه')
    image_settings=QgsLayoutExporter.ImageExportSettings();image_settings.dpi=150;image_settings.exportMetadata=False
    preview=folder/'QGIS_sample_preview.png'
    export_status=QgsLayoutExporter(sample).exportToImage(str(preview),image_settings)
    if export_status!=QgsLayoutExporter.Success:raise RuntimeError('QGIS sample layout rendering failed')
    report={'project':str(path),'qgis_readback_valid':True,'layers':expected,'layouts':2,'crs':project.crs().authid(),
            'layout_rendered':True,'preview':str(preview)}
    (folder/'qgis_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    project.clear();app.exitQgis()


if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else Path.cwd())
