import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from autogeoref.gis_export import _aspatial_table, validate_geopackage


class GeoPackageContractTests(unittest.TestCase):
    def test_registered_attribute_table_has_integer_primary_key_and_preserves_text(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'tables.gpkg'
            with sqlite3.connect(path) as connection:
                connection.execute('CREATE TABLE gpkg_contents(table_name TEXT PRIMARY KEY,data_type TEXT,identifier TEXT,description TEXT,srs_id INTEGER)')
                _aspatial_table(connection,'legend',[{'legend_id':'Q1','description_fa':'رسوبات نمکی','sample_bbox':[1,2,3,4]}])
                info=connection.execute('PRAGMA table_info(legend)').fetchall()
                self.assertEqual([(r[1],r[2]) for r in info if r[5]],[('fid','INTEGER')])
                row=connection.execute('SELECT description_fa,sample_bbox FROM legend').fetchone()
                self.assertEqual(row[0],'رسوبات نمکی')
                self.assertEqual(json.loads(row[1]),[1,2,3,4])
            self.assertTrue(validate_geopackage(path)['registered_table_primary_keys_valid'])

    def test_previous_pandas_table_without_primary_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'old.gpkg'
            with sqlite3.connect(path) as connection:
                connection.execute('CREATE TABLE gpkg_contents(table_name TEXT)')
                connection.execute('CREATE TABLE legend(code TEXT)')
                connection.execute("INSERT INTO gpkg_contents VALUES('legend')")
            with self.assertRaisesRegex(ValueError,'INTEGER PRIMARY KEY'):
                validate_geopackage(path)


if __name__=='__main__':unittest.main()
