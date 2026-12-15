import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from affine import Affine
from PIL import Image,ImageDraw

from autogeoref.map_code_evidence import component_code,dictionary_signature,validate_bundle,import_reader_cache
from autogeoref.scan_adaptive import classify_scan_adaptive,source_palette,motif_maps,caption_fill,refine_hollow_fills,repair_annotation_islands
from autogeoref.map_digitization import rgb_lab


def bundle(entries,size,records=None):
    return {'schema':'map-code-evidence-1','image_sha256':'source-digest',
            'source_size':list(size),'dictionary_signature':dictionary_signature(entries),
            'observations':[],'records':records or []}


class ScanAdaptiveTests(unittest.TestCase):
    def test_ink_repair_at_frame_edge_cannot_borrow_outside_nodata(self):
        mask=np.zeros((10,10),bool);mask[1:9,1:9]=True
        labels=np.where(mask,7,0).astype('uint16');labels[1,1]=91
        annotation=np.zeros(mask.shape,'uint8');annotation[1,1]=255
        repair_annotation_islands(labels,mask,annotation,[7,91])
        self.assertEqual(labels[1,1],7)
        self.assertTrue(np.all(labels[mask]>0));self.assertTrue(np.all(labels[~mask]==0))

    def test_missing_motif_under_caption_cannot_demote_a_code_supported_region(self):
        winner=np.array([91,91]);refs=np.array([[80.,0.,0.],[80.,0.,0.]])
        measured=np.zeros((2,3));source_motifs=np.array([[0.,0.,0.],[0.,.01,.01]])
        refine_hollow_fills(winner,refs,measured,refs,source_motifs,np.array([7,91]),np.array([True,False]))
        np.testing.assert_array_equal(winner,[91,7])

    def test_caption_fill_handles_pale_glyph_counter_without_repainting_adjacent_green(self):
        background=rgb_lab(np.uint8([[[254,255,117]]]))[0,0]
        patch=np.uint8([[[253,255,103],[255,245,40],[80,170,50],[25,25,25]]])
        np.testing.assert_array_equal(caption_fill(patch,background),[[True,True,False,False]])

    def test_import_cannot_stamp_another_image_hash_onto_old_reader_tiles(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'ocr_tiles').mkdir()
            Image.new('RGB',(40,40),'blue').save(root/'source.png')
            Image.new('RGB',(40,40),'red').save(root/'ocr_tiles/0_0.png')
            with self.assertRaisesRegex(ValueError,'different image'):
                import_reader_cache(root/'source.png',[],root)

    def test_evidence_cannot_cross_images_or_dictionaries(self):
        entries=[{'unit_id':9,'code_raw':'Q2','code_latex':'Q_{2}'}]
        evidence=bundle(entries,(200,100))
        validate_bundle(evidence,'source-digest',entries,(200,100))
        with self.assertRaisesRegex(ValueError,'different source'):
            validate_bundle(evidence,'different-digest',entries,(200,100))
        changed=copy.deepcopy(entries);changed[0]['code_raw']='Q1'
        with self.assertRaisesRegex(ValueError,'dictionary'):
            validate_bundle(evidence,'source-digest',changed,(200,100))

    def test_math_scripts_preserve_unit_digits_and_reject_uncertainty(self):
        entries=[{'code_raw':'Qsc1'},{'code_raw':'Qsc2'},{'code_raw':'Mpla'}]
        self.assertEqual(component_code({'base':'Q','upper':'sc','lower':'2'},entries),'Qsc2')
        self.assertEqual(component_code({'base':'Mpl','upper':'a','lower':'l'},entries),'Mpla')
        self.assertIsNone(component_code({'base':'Q','upper':'sc','lower':'','uncertain':True},entries))
        self.assertIsNone(component_code({'base':'Q','upper':'sc','lower':''},entries))

    def test_mixed_adjacent_swatch_recovers_real_child_fill(self):
        source=Image.new('RGB',(120,60),(65,90,173));draw=ImageDraw.Draw(source)
        draw.rectangle((60,0,119,11),fill=(6,76,185))
        entries=[{'unit_id':7,'sample_bbox':[0,0,60,60]},
                 {'unit_id':91,'sample_bbox':[60,0,120,60]}]
        colors,recovered=source_palette(source,entries)
        self.assertEqual(colors[0].tolist(),[65,90,173])
        self.assertEqual(colors[1].tolist(),[6,76,185])
        self.assertEqual(set(recovered),{91})

    def test_colored_hatching_on_white_is_not_a_replacement_base_fill(self):
        source=Image.new('RGB',(120,60),'white');draw=ImageDraw.Draw(source)
        for y in range(3,60,6):draw.line((60,y,119,y),fill=(220,30,30),width=1)
        colors,recovered=source_palette(source,[{'unit_id':7,'sample_bbox':[0,0,60,60]},
                                               {'unit_id':91,'sample_bbox':[60,0,120,60]}])
        np.testing.assert_array_equal(colors,[[255,255,255],[255,255,255]])
        self.assertEqual(recovered,{})

    def test_printed_codes_split_same_color_regions_without_manual_controls(self):
        source=Image.new('RGB',(220,120),(248,245,239));draw=ImageDraw.Draw(source)
        draw.text((85,52),'A1',fill='black');draw.text((180,52),'A2',fill='black')
        entries=[{'unit_id':7,'code_raw':'A1','sample_bbox':[2,10,22,100],'color_rgb':[248,245,239]},
                 {'unit_id':91,'code_raw':'A2','sample_bbox':[30,10,50,100],'color_rgb':[248,245,239]}]
        records=[]
        for code,x in [('A1',85),('A2',180)]:
            records.append({'code':code,'bbox':[x,50,x+15,65],'center':[x+7.5,57.5],
                            'raw_texts':[code],'accepted':True,'reader':'isolated glyph component OCR'})
        rgb=np.array(source)[:,60:];mask=np.ones(rgb.shape[:2],bool);mask[:2]=False
        labels,_,margin,report,landmarks=classify_scan_adaptive(source,rgb,mask,entries,
            Affine.translation(60,0),bundle(entries,source.size,records),source_sha256='source-digest')
        self.assertGreater((labels[30:90,5:40]==7).mean(),.9)
        self.assertGreater((labels[30:90,120:150]==91).mean(),.9)
        self.assertTrue(np.all(labels[~mask]==0));self.assertEqual(len(landmarks),2)
        self.assertEqual(set(report['code_supported_units']),{7,91})
        self.assertFalse(report['accuracy_measured'])
        self.assertTrue(np.all(margin[labels==91]==0))

    def test_repeated_dots_are_evidence_but_masked_text_is_not(self):
        rgb=np.full((90,90,3),245,np.uint8);rgb[5:85:5,5:85:5]=30
        motifs=motif_maps(rgb)
        self.assertGreater(motifs[25:65,25:65,0].mean(),.02)
        self.assertEqual(float(motif_maps(rgb,np.full((90,90),255,np.uint8)).max()),0)

    def test_same_color_pattern_cannot_relabel_the_entire_plain_neighbor(self):
        source=Image.new('RGB',(260,150),(224,195,184));draw=ImageDraw.Draw(source)
        for left,right in [(60,110),(190,260)]:
            for x in range(left+3,right-5,10):
                for y in range(4,145,10):draw.ellipse((x,y,x+4,y+4),outline=(25,25,25))
        entries=[{'unit_id':7,'code_raw':'A1','sample_bbox':[2,5,48,145],'color_rgb':[224,195,184]},
                 {'unit_id':91,'code_raw':'A2','sample_bbox':[62,5,108,145],'color_rgb':[224,195,184]}]
        rgb=np.array(source)[:,120:];mask=np.ones(rgb.shape[:2],bool)
        labels,_,_,_,_=classify_scan_adaptive(source,rgb,mask,entries,Affine.translation(120,0),
            bundle(entries,source.size),source_sha256='source-digest')
        self.assertGreater((labels[25:125,8:40]==7).mean(),.9)
        self.assertGreater((labels[25:125,95:130]==91).mean(),.9)


if __name__=='__main__':unittest.main()
