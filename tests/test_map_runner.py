import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import geopandas as gpd
import numpy as np
from PIL import Image,ImageDraw

from autogeoref.geo_context import GeoContext
from autogeoref.legend_extraction import image_identity
from autogeoref.legend_classification import match_unit_code,swatch_color,classify_legend_units
from autogeoref.map_runner import checked_profile,profile_from_legend,PreparationRequired
from run_map import main


def new_map_fixture(folder):
    root=Path(folder);maps=root/'data/maps';maps.mkdir(parents=True)
    image=Image.new('RGB',(500,360),'white');draw=ImageDraw.Draw(image)
    colors=[(245,220,75),(55,210,215),(255,255,255)]
    for (left,right),color in zip([(80,165),(166,251),(252,339)],colors):
        draw.rectangle((left,30,right,329),fill=color)
    path=maps/'NEW TEST.png';entries=[]
    for index,color in enumerate(colors,1):
        y=40+index*60;draw.rectangle((400,y,470,y+30),fill=color,outline='#aaaaaa')
        entries.append({'unit_id':index,'unit_key':f'unit_{index}','legend_id':f'new_{index}',
                        'code_raw':f'Q{index}','description_en':f'New source unit {index}',
                        'description_fa':f'واحد آزمایشی {index}','sample_bbox':[405,y+3,465,y+27],
                        'row_bbox':[395,y-2,480,y+33]})
    image.save(path);identity=image_identity(path)
    corners={'TL':(80,30),'TR':(339,30),'BR':(339,329),'BL':(80,329)}
    ctx=GeoContext.from_corners(path,image.size,corners,{'west':54,'east':54.5,'south':36.5,'north':37},'EPSG:4326',identity['image_sha256'])
    labels={}
    for key,lon,lat in [('TL','54°00′','37°00′'),('TR','54°30′','37°00′'),('BR','54°30′','36°30′'),('BL','54°00′','36°30′')]:
        labels[key]={'corner':list(corners[key]),'raw':{'label_1':lon,'label_2':lat,'corner_near_center':True,'labels_adjacent':True}}
    ctx.coordinate_evidence={'labels':labels};ctx.save(root/'geocontext.json')
    profile={'schema':'map-profile-1','source':identity,'map_name':'NEW TEST','review_status':'reviewed','entries':entries}
    (root/'profile.json').write_text(json.dumps(profile,ensure_ascii=False))
    return root,path,profile


class MapRunnerTests(unittest.TestCase):
    def test_dark_unit_swatch_is_valid(self):
        self.assertEqual(swatch_color(Image.new('RGB',(30,30),(25,30,35)),[1,1,29,29]),[25,30,35])

    def test_single_unit_map_can_be_classified(self):
        rgb=np.full((25,25,3),255,np.uint8)
        labels,_,margin,_=classify_legend_units(rgb,np.ones((25,25),bool),
            [{'unit_id':5,'unit_key':'white','color_rgb':[255,255,255]}],ink_policy='conservative')
        self.assertEqual(set(np.unique(labels)),{5})
        self.assertTrue(np.isinf(margin).all())

    def test_printed_codes_keep_digits_and_case(self):
        entries=[{'unit_id':1,'code_raw':'Q1'},{'unit_id':2,'code_raw':'Q2'},
                 {'unit_id':3,'code_raw':'K'},{'unit_id':4,'code_raw':'k'}]
        self.assertEqual(match_unit_code('Q1',entries),1)
        self.assertEqual(match_unit_code('q2',entries),2)
        self.assertEqual(match_unit_code('Q۲',entries),2)
        self.assertEqual(match_unit_code('K',entries),3)
        self.assertEqual(match_unit_code('k',entries),4)
        self.assertIsNone(match_unit_code('Q',entries))

    def test_profile_cannot_be_reused_on_a_different_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root,path,profile=new_map_fixture(folder)
            Image.new('RGB',(500,360),'black').save(root/'other.png')
            with self.assertRaisesRegex(ValueError,'another image'):checked_profile(profile,root/'other.png')
            profile['entries'][0]['sample_bbox']=[450,10,600,20]
            with self.assertRaisesRegex(ValueError,'outside'):checked_profile(profile,path)

    def test_duplicate_ids_and_parent_cycles_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            _,path,profile=new_map_fixture(folder)
            profile['entries'][1]['unit_id']=1
            with self.assertRaisesRegex(ValueError,'Duplicate'):checked_profile(profile,path)
            profile['entries'][1]['unit_id']=2
            profile['entries'][0]['spectral_parent']='unit_2';profile['entries'][1]['spectral_parent']='unit_1'
            with self.assertRaisesRegex(ValueError,'cycles'):checked_profile(profile,path)

    def test_generated_profile_has_no_asmari_formation_names(self):
        with tempfile.TemporaryDirectory() as folder:
            _,path,profile=new_map_fixture(folder)
            payload={'source':profile['source'],'entries':[dict(profile['entries'][0],geometry_type='Polygon'),
                      {'legend_id':'bad','geometry_type':'Polygon','description_en':'Unreadable sample','sample_bbox':None}],
                     'report':{'status':'incomplete'}}
            generated=profile_from_legend(payload,path)
            self.assertEqual(generated['map_name'],'NEW TEST')
            self.assertEqual(generated['ink_policy'],'conservative')
            self.assertEqual(len(generated['entries']),1)
            self.assertEqual(len(generated['excluded_rows']),1)

    def test_one_automatic_swatch_cannot_identify_two_printed_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            _,path,profile=new_map_fixture(folder)
            first=dict(profile['entries'][0],geometry_type='Polygon')
            second=dict(profile['entries'][1],geometry_type='Polygon',sample_bbox=first['sample_bbox'])
            third=dict(profile['entries'][2],geometry_type='Polygon')
            generated=profile_from_legend({'source':profile['source'],'entries':[first,second,third]},path)
            self.assertEqual(len(generated['entries']),1)
            self.assertEqual(len(generated['excluded_rows']),2)
            self.assertTrue(all('multiple_codes' in row['reason'] for row in generated['excluded_rows']))

    def test_one_command_new_map_offline_exports_and_caches(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,_=new_map_fixture(folder)
            args=['--root',str(root),'--map','NEW TEST.png','--run-id','test_01',
                  '--profile','profile.json','--georef','geocontext.json','--offline','--work-side','400']
            with patch('autogeoref.map_runner.GroqVision',side_effect=AssertionError('Offline must never initialize Groq')):
                with contextlib.redirect_stdout(io.StringIO()):code=main(args)
            self.assertEqual(code,0)
            output=root/'outputs/NEW TEST/test_01'
            delivery=json.loads((output/'digital/delivery.json').read_text())
            geology=gpd.read_file(delivery['geopackage'],layer='geology')
            self.assertEqual(set(geology.unit_id),{1,2,3})
            self.assertTrue(geology.formation_en.str.startswith('New source unit').all())
            self.assertEqual(delivery['layout']['extent_crs'],'EPSG:32640')
            self.assertTrue(Path(delivery['layout']['pdf']).is_file())
            self.assertTrue(Path(delivery['shapefiles']['geology']).is_file())
            self.assertTrue(Path(delivery['source_comparison']).is_file())
            with zipfile.ZipFile(delivery['review_archive']) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn('digital/digital_map.gpkg',archive.namelist())
                self.assertTrue(all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in archive.namelist()))
            profile=json.loads((output/'digital/profile.json').read_text())
            self.assertEqual(profile['map_name'],'NEW TEST')
            self.assertEqual(profile['ink_policy'],'conservative')
            self.assertTrue((output/'profile_review/index.html').is_file())
            stamp=Path(delivery['geopackage']).stat().st_mtime_ns
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(main(args),0)
            self.assertEqual(Path(delivery['geopackage']).stat().st_mtime_ns,stamp)

    def test_offline_missing_coordinates_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,_=new_map_fixture(folder)
            error=io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(error):
                code=main(['--root',str(root),'--map','NEW TEST.png','--profile','profile.json','--offline'])
            self.assertEqual(code,2)
            self.assertIn('--georef',error.getvalue())
            self.assertFalse((root/'outputs/NEW TEST/test_01/digital').exists())

    def test_prepare_only_stops_before_gis(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,_=new_map_fixture(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                code=main(['--root',str(root),'--map','NEW TEST.png','--profile','profile.json',
                           '--georef','geocontext.json','--offline','--prepare-only'])
            self.assertEqual(code,0)
            output=root/'outputs/NEW TEST/test_01'
            self.assertTrue((output/'preparation.json').is_file())
            self.assertTrue((output/'frame_preview.jpg').is_file())
            self.assertFalse((output/'digital').exists())

    def test_incomplete_legend_stops_but_keeps_review_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,profile=new_map_fixture(folder)
            profile.update(review_status='needs_review',legend_status='incomplete')
            (root/'profile.json').write_text(json.dumps(profile))
            error=io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(error):
                code=main(['--root',str(root),'--map','NEW TEST.png','--profile','profile.json',
                           '--georef','geocontext.json','--offline'])
            self.assertEqual(code,2)
            self.assertIn('Legend is incomplete',error.getvalue())
            output=root/'outputs/NEW TEST/test_01'
            self.assertTrue((output/'profile_review/index.html').is_file())
            self.assertFalse((output/'digital').exists())

    def test_rerun_preserves_and_reuses_user_edited_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,_=new_map_fixture(folder)
            base=['--root',str(root),'--map','NEW TEST.png','--offline','--prepare-only']
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(base+['--profile','profile.json','--georef','geocontext.json']),0)
            edited=root/'outputs/NEW TEST/test_01/profile.json'
            profile=json.loads(edited.read_text());profile['entries'][0]['description_en']='User corrected name'
            edited.write_text(json.dumps(profile))
            with patch('autogeoref.map_runner.prepare_local_legend',side_effect=AssertionError('Must reuse user edits')):
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(main(base),0)
            self.assertEqual(json.loads(edited.read_text())['entries'][0]['description_en'],'User corrected name')


if __name__=='__main__':unittest.main()
