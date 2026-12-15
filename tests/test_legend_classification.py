import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
from autogeoref.legend_classification import swatch_color,classify_legend_units,resolve_shared_colors
from autogeoref.digital_layout import display_text


class LegendClassificationTests(unittest.TestCase):
    def test_swatch_ignores_black_printed_code(self):
        image=Image.new('RGB',(60,40),(240,180,80))
        ImageDraw.Draw(image).rectangle((20,8,28,29),fill='black')
        self.assertEqual(swatch_color(image,[1,1,59,39]),[240,180,80])

    def test_output_classes_are_real_legend_ids_and_white_is_preserved(self):
        rgb=np.full((100,180,3),255,np.uint8)
        rgb[:,:60]=[240,180,80];rgb[:,60:120]=[125,200,35]
        rgb[20:22,12:44]=0
        mask=np.ones((100,180),bool);mask[:3]=False
        entries=[{'unit_id':11,'unit_key':'orange','color_rgb':[240,180,80]},
                 {'unit_id':23,'unit_key':'green','color_rgb':[125,200,35]},
                 {'unit_id':37,'unit_key':'alluvium','color_rgb':[255,255,255]}]
        labels,_,_,report=classify_legend_units(rgb,mask,entries)
        self.assertEqual(set(np.unique(labels)),{0,11,23,37})
        self.assertEqual(labels[50,30],11);self.assertEqual(labels[50,90],23);self.assertEqual(labels[50,150],37)
        self.assertTrue(np.all(labels[~mask]==0))
        self.assertFalse(report['accuracy_measured'])

    def test_shared_color_code_only_changes_its_connected_outcrop(self):
        labels=np.full((120,120),2,np.uint16)
        labels[10:45,10:45]=1;labels[70:105,70:105]=1
        entries=[{'unit_key':'parent','unit_id':1}, {'unit_key':'child','unit_id':3,'spectral_parent':'parent'}]
        words=[{'unit_id':3,'bbox':[20,20,26,26],'text':'child'}]
        result,evidence=resolve_shared_colors(labels,words,entries,np.full((120,120,3),180,np.uint8))
        self.assertEqual(result[25,25],3)
        self.assertEqual(result[80,80],1)
        self.assertEqual(result[60,60],2)
        self.assertEqual(len(evidence),1)

    def test_pale_cyan_overlay_does_not_become_blue_formation(self):
        rgb=np.full((100,180,3),255,np.uint8)
        rgb[15:85,10:55]=[201,229,250]
        for y in range(15,85,4):rgb[y:y+2,85:170]=[185,245,240]
        entries=[{'unit_id':1,'unit_key':'alluvium','color_rgb':[255,255,255]},
                 {'unit_id':2,'unit_key':'gurpi','color_rgb':[201,229,250],'map_color_prototypes':[[235,245,255]]}]
        labels,_,_,_=classify_legend_units(rgb,np.ones((100,180),bool),entries)
        self.assertEqual(labels[50,30],2)
        self.assertGreater(float((labels[20:80,90:165]==1).mean()),.95)

    def test_native_matplotlib_rtl_is_not_reversed_twice(self):
        text='راهنمای نقشه'
        with patch('autogeoref.digital_layout.matplotlib.__version__','3.11.2'):
            self.assertEqual(display_text(text),text)

    @unittest.skipUnless((Path(__file__).parent / "fixtures/asmari_water_label.png").is_file(), "Local Asmari crop unavailable")
    def test_actual_cyan_water_name_is_not_a_gurpi_outcrop(self):
        image=Image.open(Path(__file__).parent/'fixtures/asmari_water_label.png').convert('RGB')
        rgb=np.asarray(image)
        entries=[{'unit_id':1,'unit_key':'alluvium','color_rgb':[255,255,255]},
                 {'unit_id':2,'unit_key':'gurpi','color_rgb':[201,229,250],'map_color_prototypes':[[235,245,255]]},
                 {'unit_id':3,'unit_key':'bakhtyari','color_rgb':[250,244,93]}]
        labels,_,_,_=classify_legend_units(rgb,np.ones(rgb.shape[:2],bool),entries)
        self.assertEqual(labels[80,80],1)


if __name__=='__main__':unittest.main()
