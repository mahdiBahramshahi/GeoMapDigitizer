"""Generic categorized project and embedded styles; run with QGIS Python."""
import json
from pathlib import Path
import sqlite3
import sys

from qgis.core import (QgsApplication,QgsProject,QgsVectorLayer,QgsCoordinateReferenceSystem,
 QgsCoordinateTransform,QgsReferencedRectangle,QgsFillSymbol,QgsLineSymbol,QgsMarkerSymbol,
 QgsRendererCategory,QgsCategorizedSymbolRenderer,QgsLinePatternFillSymbolLayer,QgsPalLayerSettings,QgsTextFormat,
 QgsVectorLayerSimpleLabeling,QgsPrintLayout,QgsLayoutSize,QgsLayoutPoint,QgsLayoutItemMap,
 QgsLayoutItemLegend,QgsLayoutItemScaleBar,QgsLayoutItemLabel,QgsLayoutItemMapGrid,
 QgsUnitTypes,QgsRectangle,QgsLayoutExporter,QgsLegendStyle)
from qgis.PyQt.QtGui import QFont
from .project_paths import relativize_project


def build(folder):
    folder=Path(folder).resolve();profile=json.loads((folder/'profile.json').read_text())
    metadata=json.loads((folder/'layout.json').read_text());crs=metadata['extent_crs']
    project=QgsProject.instance();project.clear();project.setCrs(QgsCoordinateReferenceSystem(crs))
    with sqlite3.connect(folder/'digital_map.gpkg') as connection:
        keys=[row[0] for row in connection.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'")]
    names={'geology':'واحدهای زمین‌شناسی','lines':'خطوط کاندید؛ نیازمند بررسی','points':'نمادهای کاندید؛ نیازمند بررسی'}
    layers={};counts={}
    for key in keys:
        layer=QgsVectorLayer(str(folder/'digital_map.gpkg')+'|layername='+key,names.get(key,key),'ogr')
        if not layer.isValid():raise RuntimeError('QGIS cannot open '+key)
        counts[key]=layer.featureCount()
        if not layer.featureCount():continue
        if key=='geology':
            categories=[]
            for entry in profile['entries']:
                symbol=QgsFillSymbol.createSimple({'color':entry['color_hex'],'outline_color':'45,45,45,255','outline_width':'.05'})
                if entry.get('pattern_color'):
                    symbol.appendSymbolLayer(QgsLinePatternFillSymbolLayer.create({'angle':'0','distance':'1.2','line_width':'.10','color':entry['pattern_color']}))
                categories.append(QgsRendererCategory(entry['unit_id'],symbol,(entry.get('code_raw') or '')+' — '+(entry.get('description_fa') or entry.get('description_en') or entry['unit_key'])))
            layer.setRenderer(QgsCategorizedSymbolRenderer('unit_id',categories))
            labels=QgsPalLayerSettings();labels.fieldName='if("area_m2">1000000,"code_raw",NULL)';labels.isExpression=True
            fmt=QgsTextFormat();fmt.setFont(QFont('DejaVu Sans',7));fmt.setSize(7);labels.setFormat(fmt)
            layer.setLabeling(QgsVectorLayerSimpleLabeling(labels));layer.setLabelsEnabled(True)
        elif key=='lines':
            categories=[]
            for entry in profile.get('symbol_entries',[]):
                if entry.get('geometry_type')!='LineString':continue
                symbol=QgsLineSymbol.createSimple({'line_color':entry.get('color_hex') or '#b54c5c','line_width':'.15'})
                categories.append(QgsRendererCategory(entry['legend_id'],symbol,entry.get('description_fa') or entry.get('description_en') or entry['legend_id']))
            if categories:layer.setRenderer(QgsCategorizedSymbolRenderer('legend_id',categories))
        elif key=='points':layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({'name':'circle','size':'1.5','color':'#bb3344'}))
        project.addMapLayer(layer);layers[key]=layer
        layer.saveNamedStyle(str(folder/(key+'.qml')))
        layer.saveNamedStyle(str(folder/'shapefiles'/(key+'.qml')))
        error=layer.saveStyleToDatabase('source_legend','Automatic source-legend style; classifications require review',True,'')
        if error:raise RuntimeError('Could not embed source style: '+str(error))
    order=[layers[key] for key in ['points','lines','inundation','geology'] if key in layers]
    project.layerTreeRoot().setHasCustomLayerOrder(True);project.layerTreeRoot().setCustomLayerOrder(order)
    extent=QgsCoordinateTransform(layers['geology'].crs(),project.crs(),project).transformBoundingBox(layers['geology'].extent())
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent,project.crs()))
    sample=QgsRectangle(extent.xMinimum()+.30*extent.width(),extent.yMinimum()+.36*extent.height(),extent.xMinimum()+.68*extent.width(),extent.yMinimum()+.68*extent.height())
    for title,rect in [('نقشهٔ کامل',extent),('محدودهٔ نمونه',sample)]:
        layout=QgsPrintLayout(project);layout.initializeDefaults();layout.setName(title)
        height=max(185.,220*rect.height()/rect.width());layout.pageCollection().pages()[0].setPageSize(QgsLayoutSize(297,height+20))
        item=QgsLayoutItemMap(layout);layout.addLayoutItem(item);item.attemptMove(QgsLayoutPoint(10,8));item.attemptResize(QgsLayoutSize(220,height))
        item.setCrs(project.crs());item.setLayers(order);item.setKeepLayerSet(True);item.zoomToExtent(rect);item.setFrameEnabled(True)
        grid=item.grid();grid.setEnabled(True);grid.setCrs(project.crs());step=10000 if rect.width()>30000 else 5000
        grid.setIntervalX(step);grid.setIntervalY(step);grid.setAnnotationEnabled(True);grid.setAnnotationPrecision(0);grid.setAnnotationFont(QFont('DejaVu Sans',7))
        grid.setAnnotationDirection(QgsLayoutItemMapGrid.Vertical,QgsLayoutItemMapGrid.Left)
        for side in [QgsLayoutItemMapGrid.Top,QgsLayoutItemMapGrid.Right]:grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll,side)
        legend=QgsLayoutItemLegend(layout);layout.addLayoutItem(legend);legend.setTitle('راهنمای نقشه');legend.setAutoUpdateModel(False)
        tree=legend.model().rootGroup();tree.removeAllChildren()
        for key in ['lines','points','geology']:
            if key in layers:tree.addLayer(layers[key])
        legend.setLinkedMap(item);legend.setLegendFilterByMapEnabled(True);legend.setSymbolWidth(10);legend.setSymbolHeight(3)
        for style in [QgsLegendStyle.Group,QgsLegendStyle.Subgroup,QgsLegendStyle.SymbolLabel]:legend.setStyleFont(style,QFont('DejaVu Sans',6))
        legend.attemptMove(QgsLayoutPoint(233,8));legend.attemptResize(QgsLayoutSize(60,height));legend.setFrameEnabled(True)
        scale=QgsLayoutItemScaleBar(layout);layout.addLayoutItem(scale);scale.setLinkedMap(item);scale.setStyle('Single Box');scale.setUnits(QgsUnitTypes.DistanceKilometers);scale.setUnitLabel('km');scale.setUnitsPerSegment(2);scale.setNumberOfSegments(4);scale.attemptMove(QgsLayoutPoint(14,height-2))
        north=QgsLayoutItemLabel(layout);layout.addLayoutItem(north);north.setText('N\n↑');north.setFont(QFont('DejaVu Sans',20));north.attemptMove(QgsLayoutPoint(14,10));north.adjustSizeToText()
        project.layoutManager().addLayout(layout)
    path=folder/'digital_map.qgz';project.setFileName(str(path))
    if not project.write():raise RuntimeError('Could not save generic QGIS project')
    relativize_project(path,folder)
    del layer,layers,order,legend,tree,item,scale,north,layout
    project.clear()
    if not project.read(str(path)) or not all(layer.isValid() for layer in project.mapLayers().values()):raise RuntimeError('Saved QGIS project does not reopen')
    restored=QgsVectorLayer(str(folder/'digital_map.gpkg')+'|layername=geology','default style readback','ogr')
    if restored.renderer().type()!='categorizedSymbol' or len(restored.renderer().categories())!=len(profile['entries']):raise RuntimeError('Embedded source legend did not reload')
    settings=QgsLayoutExporter.ImageExportSettings();settings.dpi=120;settings.exportMetadata=False
    status=QgsLayoutExporter(project.layoutManager().layoutByName('محدودهٔ نمونه')).exportToImage(str(folder/'QGIS_sample_preview.png'),settings)
    if status!=QgsLayoutExporter.Success:raise RuntimeError('QGIS render failed')
    report={'qgis_readback_valid':True,'project':str(path),'feature_counts':counts,'layouts':2,'embedded_categories':len(restored.renderer().categories()),'embedded_default_style_readback_valid':True,'layout_rendered':True,'crs':crs}
    (folder/'qgis_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    del restored
    project.clear();return report


if __name__=='__main__':
    app=QgsApplication([],False);app.initQgis()
    try:print(json.dumps(build(sys.argv[1]),ensure_ascii=False),flush=True)
    finally:QgsProject.instance().clear();app.exitQgis()
