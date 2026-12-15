"""Lossless attribute export, GeoPackage tables and Shapefile sidecars."""
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

DBF_SENTINEL = "\u2060"


def _protect_chunk(value):
    # DBF strips trailing spaces. An invisible, non-whitespace sentinel keeps
    # boundaries lossless without changing ordinary IDs/codes used for joins.
    if value and (value[0].isspace() or value[-1].isspace() or value.startswith(DBF_SENTINEL) or value.endswith(DBF_SENTINEL)):
        return DBF_SENTINEL+value+DBF_SENTINEL
    return value


def _restore_chunk(value):
    return value[1:-1] if value.startswith(DBF_SENTINEL) and value.endswith(DBF_SENTINEL) else value


def split_utf8(text, byte_limit=200):
    """DBF widths are bytes: never split a Persian character or truncate text."""
    text = "" if text is None or text is pd.NA else str(text)
    chunks, chunk, size = [], [], 0
    for char in text:
        count = len(char.encode("utf-8"))
        if size+count > byte_limit:
            chunks.append("".join(chunk)); chunk, size = [], 0
        chunk.append(char); size += count
    chunks.append("".join(chunk))
    return chunks


def shapefile_frame(frame):
    aliases = {"feature_id": "feat_id", "cluster_id": "class_id", "legend_id": "legend_id",
               "code_latex": "unit_code", "code_raw": "code_raw", "description_en": "desc_en",
               "description_fa": "desc_fa", "group_en": "group_en", "group_fa": "group_fa",
               "match_status": "match_stat", "review_status": "review", "similarity": "similarity",
               "candidate_ids": "candidates", "color_hex": "color_hex", "area_m2": "area_m2",
               "length_m": "length_m", "pattern_description": "pattern", "unit_id": "unit_id",
               "unit_key": "unit_key", "formation_fa": "form_fa", "formation_en": "form_en",
               "feature_type": "feat_type", "name_fa": "name_fa", "name_en": "name_en",
               "source_evidence": "evidence", "FORMATION": "FORMATION", "candidates": "candidates"}
    result = gpd.GeoDataFrame(geometry=frame.geometry.copy(), crs=frame.crs)
    mapping, used = {}, set()
    for index, name in enumerate(c for c in frame.columns if c != frame.geometry.name):
        alias = aliases.get(name, "f"+str(index))[:10]
        if alias in used:
            alias = f"f{index:04d}"
        values = frame[name]
        if pd.api.types.is_numeric_dtype(values.dtype):
            result[alias] = values.to_numpy(); mapping[name] = [alias]; used.add(alias)
            continue
        values = [None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else str(v) for v in values]
        parts = [split_utf8(v) for v in values]
        count = max([len(v) for v in parts] or [1])
        columns = [alias] if count == 1 else [alias[:6]+f"{i+1:03d}" for i in range(count)]
        for i, column in enumerate(columns):
            if column in used:
                raise ValueError("Shapefile field alias collision")
            result[column] = pd.Series([_protect_chunk(v[i]) if i < len(v) else "" for v in parts], index=result.index, dtype="string")
            used.add(column)
        mapping[name] = columns
    if len(mapping) and len(result.columns) > 255:
        raise ValueError("Descriptions exceed Shapefile field capacity; use the complete GeoPackage")
    return result, mapping


def validate_shapefile(path, source, mapping):
    actual = pyogrio.read_dataframe(path)
    if len(actual) != len(source):
        raise ValueError("Shapefile feature count changed during export")
    for name, columns in mapping.items():
        if pd.api.types.is_numeric_dtype(source[name].dtype):
            continue
        expected = ["" if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else str(v) for v in source[name]]
        observed = ["".join("" if pd.isna(row.get(c)) else _restore_chunk(str(row[c])) for c in columns) for _, row in actual.iterrows()]
        if expected != observed:
            raise ValueError(f"Shapefile round trip lost text in {name}; use GeoPackage and inspect export")
    return True


def _plain_frame(frame):
    frame = frame.copy()
    for column in frame.columns:
        if column == frame.geometry.name:
            continue
        if frame[column].dtype == object:
            frame[column] = pd.Series([json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in frame[column]],
                                      index=frame.index, dtype="string")
    return frame


def _aspatial_table(connection, name, data):
    frame = pd.DataFrame(data)
    if frame.empty:
        frame = pd.DataFrame({"record_id": pd.Series(dtype="str")})
    for column in frame:
        frame[column] = frame[column].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v)
    # Registered GeoPackage attribute tables require an INTEGER PRIMARY KEY.
    # pandas.to_sql(replace) silently omitted it: QGIS tolerated this but the
    # file failed the GeoPackage table contract used by stricter consumers.
    quote = lambda value: '"'+str(value).replace('"','""')+'"'
    if 'fid' in frame.columns:
        raise ValueError('Reserved GeoPackage attribute primary key: fid')
    columns=[]
    for column in frame:
        dtype = 'INTEGER' if pd.api.types.is_integer_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]) else 'REAL' if pd.api.types.is_float_dtype(frame[column]) else 'TEXT'
        columns.append(quote(column)+' '+dtype)
    connection.execute('CREATE TABLE '+quote(name)+' (fid INTEGER PRIMARY KEY AUTOINCREMENT, '+', '.join(columns)+')')
    frame.to_sql(name, connection, if_exists="append", index=False)
    connection.execute("INSERT OR REPLACE INTO gpkg_contents(table_name,data_type,identifier,description,srs_id) VALUES(?,?,?,?,NULL)",
                       (name, "attributes", name, "Source-backed digital map attributes"))


def validate_geopackage(path):
    """Check the SQLite container and keys of every registered GPKG table."""
    with closing(sqlite3.connect('file:'+str(Path(path).resolve())+'?mode=ro',uri=True)) as connection:
        if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise ValueError('GeoPackage SQLite integrity check failed')
        if connection.execute('PRAGMA foreign_key_check').fetchall():
            raise ValueError('GeoPackage foreign key check failed')
        registered=connection.execute('SELECT table_name FROM gpkg_contents').fetchall()
        for (name,) in registered:
            info=connection.execute('PRAGMA table_info("'+name.replace('"','""')+'")').fetchall()
            keys=[column for column in info if column[5]]
            if len(keys)!=1 or keys[0][2].upper()!='INTEGER':
                raise ValueError('GeoPackage table requires one INTEGER PRIMARY KEY: '+name)
    return {'sqlite_integrity':'ok','foreign_keys_valid':True,'registered_table_primary_keys_valid':True,
            'registered_table_count':len(registered)}


def export_gis(layers, legend_entries, class_table, output_dir, metadata, *, layer_types=None):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    shp_dir = output_dir/"shapefiles"; shp_dir.mkdir(exist_ok=True)
    gpkg = output_dir/"digital_map.gpkg"
    if gpkg.exists():
        raise FileExistsError("GIS output already exists; use a new run directory")
    field_maps, paths, counts = {}, {}, {}
    types = {"geology": "MultiPolygon", "lines": "MultiLineString", "points": "Point"}
    types.update(layer_types or {})
    for name, frame in layers.items():
        if name not in types:
            raise ValueError("Unsupported GIS layer name")
        frame = _plain_frame(frame.reset_index(drop=True))
        promote = types[name].startswith("Multi")
        creation_options = {"VERSION": "1.2"} if not gpkg.exists() else None
        pyogrio.write_dataframe(frame, gpkg, layer=name, driver="GPKG", geometry_type=types[name], dataset_options=creation_options,
                                promote_to_multi=promote, layer_options={"SPATIAL_INDEX": "YES"})
        shp_frame, mapping = shapefile_frame(frame)
        shp_path = shp_dir/(name+".shp")
        pyogrio.write_dataframe(shp_frame, shp_path, driver="ESRI Shapefile", geometry_type=types[name],
                                encoding="UTF-8", promote_to_multi=promote)
        validate_shapefile(shp_path, frame, mapping)
        field_maps[name] = mapping; paths[name] = str(shp_path); counts[name] = len(frame)
    with closing(sqlite3.connect(gpkg)) as connection:
        with connection:
            _aspatial_table(connection, "legend", legend_entries)
            _aspatial_table(connection, "classes", class_table)
            _aspatial_table(connection, "run_metadata", [{"metadata_json": json.dumps(metadata, ensure_ascii=False)}])
    validation=validate_geopackage(gpkg)
    (output_dir/'geopackage_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    (output_dir/"shapefile_fields.json").write_text(json.dumps({"layers": field_maps,
        "text_encoding": "UTF-8; edge whitespace protected with U+2060 wrapper; remove one leading/trailing U+2060 pair per chunk before joining"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    # Explicit read-back validates Unicode and layer counts through GDAL.
    for name, expected in counts.items():
        restored = pyogrio.read_dataframe(gpkg, layer=name)
        if len(restored) != expected or restored.crs is None:
            raise ValueError("GeoPackage validation failed")
    return {"geopackage": str(gpkg), "shapefiles": paths, "feature_counts": counts,
            "field_mapping": str(output_dir/"shapefile_fields.json")}
