"""Export vector-only maps and full digital legends for any selected extent."""
import json
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET
import os
import tempfile

import geopandas as gpd
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"autogeoref-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pyproj import CRS, Transformer
from shapely.geometry import box


def display_text(value):
    text = str(value or "")
    if any("\u0600" <= v <= "\u06ff" for v in text):
        # Matplotlib 3.11+ shapes and orders Arabic itself. Applying bidi a
        # second time reverses Persian words in otherwise valid map exports.
        version = tuple(int(v) for v in matplotlib.__version__.split(".")[:2])
        if version >= (3, 11):
            return text
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    return text


def attribute_text(row, key):
    value = row.get(key)
    return value if isinstance(value, str) and value.strip() else None


def unit_label(row):
    return attribute_text(row, "code_latex") or f"Class {int(row['cluster_id'])} — " + ("candidate" if attribute_text(row, "legend_id") else "unassigned")


def write_qgis_styles(layers, output_dir):
    """Categorized QML sidecars; GPKG attributes remain the source of truth."""
    output_dir = Path(output_dir)
    paths = {}
    for name, frame in layers.items():
        qml = ET.Element("qgis", version="3.40.0", styleCategories="Symbology")
        renderer = ET.SubElement(qml, "renderer-v2", type="categorizedSymbol",
                                  attr="cluster_id" if name == "geology" else "legend_id", symbollevels="0")
        categories, symbols = ET.SubElement(renderer, "categories"), ET.SubElement(renderer, "symbols")
        field = "cluster_id" if name == "geology" else "legend_id"
        records = frame.drop_duplicates(field) if field in frame else frame
        for i, (_, row) in enumerate(records.iterrows()):
            value = row.get(field)
            label = attribute_text(row, "code_latex") or attribute_text(row, "description_en") or f"Class {value}"
            ET.SubElement(categories, "category", value=str(value or ""), label=str(label), symbol=str(i), render="true")
            symbol = ET.SubElement(symbols, "symbol", name=str(i), type={"geology": "fill", "lines": "line", "points": "marker"}[name], alpha="1")
            layer = ET.SubElement(symbol, "layer", **{"class": {"geology": "SimpleFill", "lines": "SimpleLine", "points": "SimpleMarker"}[name], "enabled": "1"})
            color = attribute_text(row, "color_hex") or "#555555"
            rgb = ",".join(str(int(color[j:j+2], 16)) for j in (1, 3, 5))+",255"
            ET.SubElement(layer, "prop", k="color" if name != "lines" else "line_color", v=rgb)
            ET.SubElement(layer, "prop", k="outline_width" if name == "geology" else "line_width", v="0.08" if name == "geology" else "0.3")
        path = output_dir/(name+".qml"); ET.ElementTree(qml).write(path, encoding="utf-8", xml_declaration=True)
        paths[name] = str(path)
    return paths


def export_layout(geopackage, output_path, *, extent=None, extent_crs=None, title="Digital geological map", include_full_legend=True):
    """extent=[xmin,ymin,xmax,ymax], in extent_crs or the GeoPackage CRS.

    All visible content is vector geometry and digital text. The scan is not
    embedded in the exported map. Unmatched classes remain explicitly unnamed.
    """
    geopackage, output_path = Path(geopackage), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    layers = {name: gpd.read_file(geopackage, layer=name) for name in ("geology", "lines", "points")}
    source_crs = layers["geology"].crs
    if layers["geology"].empty:
        raise ValueError("Cannot layout an empty geological coverage")
    if extent is not None:
        if len(extent) != 4 or not (extent[0] < extent[2] and extent[1] < extent[3]):
            raise ValueError("Layout extent must have increasing bounds")
        clipping = gpd.GeoSeries([box(*extent)], crs=extent_crs or source_crs).to_crs(source_crs).iloc[0]
        for name, frame in layers.items():
            frame = frame.loc[frame.intersects(clipping)].copy()
            if not frame.empty:
                frame.geometry = frame.geometry.intersection(clipping)
                frame = frame.loc[~frame.is_empty]
                if name == "geology":
                    frame = frame.loc[frame.geometry.map(lambda geometry: geometry.area > 0)]
                elif name == "lines":
                    frame = frame.loc[frame.geometry.map(lambda geometry: geometry.length > 0)]
            layers[name] = frame
        if layers["geology"].empty:
            raise ValueError("The selected extent does not intersect this map")
    metric_crs = layers["geology"].estimate_utm_crs()
    projected = {name: frame.to_crs(metric_crs) for name, frame in layers.items()}
    geology = projected["geology"]
    used = geology.drop_duplicates("cluster_id").sort_values("cluster_id")
    fig, ax = plt.subplots(figsize=(16.54, 11.69))
    fig.subplots_adjust(left=.065, right=.72, bottom=.09, top=.91)
    geology.plot(ax=ax, color=geology["color_hex"].fillna("#dddddd"), edgecolor="#555555", linewidth=.12)
    if not projected["lines"].empty:
        line_colors = projected["lines"]["color_hex"].fillna("#d93252") if "color_hex" in projected["lines"] else "#d93252"
        projected["lines"].plot(ax=ax, color=line_colors, linewidth=.6)
    if not projected["points"].empty:
        projected["points"].plot(ax=ax, color="#222222", markersize=5)
    ax.set_title(display_text(title), fontsize=15, pad=15)
    ax.set_xlabel(f"Easting (m), {metric_crs.to_string()}"); ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False); ax.grid(alpha=.2, linewidth=.5)
    xmin, ymin, xmax, ymax = ax.get_xlim()[0], ax.get_ylim()[0], ax.get_xlim()[1], ax.get_ylim()[1]
    width, height = xmax-xmin, ymax-ymin
    target = width*.2; power = 10**int(__import__("math").floor(__import__("math").log10(target)))
    length = max(v*power for v in (1, 2, 5, 10) if v*power <= target)
    x0, y0 = xmin+.07*width, ymin+.05*height
    ax.plot([x0, x0+length], [y0, y0], "k-", linewidth=3)
    ax.text(x0+length/2, y0+.012*height, f"{length/1000:g} km" if length >= 1000 else f"{length:g} m", ha="center", fontsize=8)
    ax.annotate("N (grid)", xy=(.95, .95), xytext=(.95, .85), xycoords="axes fraction", ha="center", arrowprops={"arrowstyle": "->"})
    handles = []
    for _, row in used.head(26).iterrows():
        label = unit_label(row)
        description = row.get("description_en")
        if isinstance(description, str) and description:
            label += " | "+textwrap.shorten(description, 58)
        handles.append(Patch(facecolor=row["color_hex"], edgecolor="#555", label=display_text(label)))
    if not projected["lines"].empty:
        handles.append(Line2D([0], [0], color="#d93252", label="Line candidates — types require review"))
    if not projected["points"].empty:
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#222222", markersize=4,
                              label="Point-symbol candidates — require review"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.735, .90), fontsize=7, frameon=False,
               title="Digital legend (visible classes)")
    fig.text(.74, .11, "MACHINE EXTRACTED — REVIEW REQUIRED\nSimilarity is not measured accuracy.\nComplete attributes are stored in the GeoPackage.", fontsize=8, color="#8a2433")
    if len(used) > 26:
        fig.text(.74, .15, "Additional visible classes appear in the full legend.", fontsize=8)
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, format="svg")
    with PdfPages(output_path) as pdf:
        pdf.savefig(fig); plt.close(fig)
        if include_full_legend:
            text_rows = []
            for _, row in used.iterrows():
                code = unit_label(row)
                text_rows.append((str(code), row["color_hex"], "heading"))
                for field in ("description_en", "description_fa"):
                    value = row.get(field)
                    if isinstance(value, str) and value:
                        for wrapped in textwrap.wrap(value, 110 if field.endswith("en") else 95):
                            text_rows.append((display_text(wrapped), None, "text"))
                text_rows.append(("", None, "space"))
            for layer_name in ("lines", "points"):
                visible = projected[layer_name]
                if visible.empty:
                    continue
                text_rows.append((layer_name.title()+" — machine candidates, not verified types", None, "heading"))
                for _, row in visible.drop_duplicates("legend_id").iterrows():
                    code = attribute_text(row, "code_latex") or "Unresolved symbol type"
                    text_rows.append((str(code), None, "heading"))
                    for field in ("description_en", "description_fa", "candidate_ids"):
                        value = row.get(field)
                        if isinstance(value, str) and value:
                            for wrapped in textwrap.wrap(value, 105):
                                text_rows.append((display_text(wrapped), None, "text"))
                    text_rows.append(("", None, "space"))
            for start in range(0, len(text_rows), 48):
                page = plt.figure(figsize=(11.69, 16.54))
                page.text(.08, .96, "Complete digital legend — visible classes", fontsize=15)
                for index, (text, color, kind) in enumerate(text_rows[start:start+48]):
                    y = .92-index*.0175
                    if color:
                        page.add_artist(plt.Rectangle((.06, y-.004), .015, .012, transform=page.transFigure, color=color, ec="#555", lw=.5))
                    page.text(.085, y, text, fontsize=9 if kind == "heading" else 8, weight="bold" if kind == "heading" else "normal")
                pdf.savefig(page); plt.close(page)
    manifest = {"geopackage": str(geopackage), "extent": extent, "extent_crs": str(extent_crs or source_crs),
                "visible_classes": [int(v) for v in used["cluster_id"]], "pdf": str(output_path), "svg": str(svg_path),
                "vector_only": True, "review_required": True}
    output_path.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
