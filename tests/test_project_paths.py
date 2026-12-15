from pathlib import Path
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree
from xml.sax.saxutils import escape
from autogeoref.project_paths import relativize_project


class ProjectPathsTests(unittest.TestCase):
    def test_layout_fallbacks_and_datasources_are_relative_without_altering_qgd(self):
        with tempfile.TemporaryDirectory(prefix='map & data ') as directory:
            folder=Path(directory);project=folder/'map.qgz';prefix=escape(str(folder),{'"':'&quot;'})
            xml=f'<qgis><datasource>{prefix}/digital_map.gpkg</datasource><LayerSet><Layer source="{prefix}/digital_map.gpkg|layername=geology" /></LayerSet></qgis>'
            with zipfile.ZipFile(project,'w') as archive:
                archive.writestr('map.qgs',xml);archive.writestr('map.qgd',b'SQLite\x00unchanged')
            relativize_project(project,folder)
            with zipfile.ZipFile(project) as archive:
                tree=ElementTree.fromstring(archive.read('map.qgs'))
                self.assertEqual(tree.find('datasource').text,'./digital_map.gpkg')
                self.assertTrue(tree.find('LayerSet/Layer').attrib['source'].startswith('./'))
                self.assertEqual(archive.read('map.qgd'),b'SQLite\x00unchanged')


if __name__=='__main__':unittest.main()
