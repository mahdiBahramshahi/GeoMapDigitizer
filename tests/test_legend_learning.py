import unittest
import numpy as np
from PIL import Image,ImageDraw
from affine import Affine
from autogeoref.legend_learning import classify_source_legend


class SourceLegendLearningTests(unittest.TestCase):
    def test_same_base_fill_with_colored_hatching_is_learned_without_map_controls(self):
        source=Image.new('RGB',(240,100),(250,242,248));draw=ImageDraw.Draw(source)
        for y in range(2,100,6):draw.line((120,y,239,y),fill=(230,90,150),width=2)
        entries=[{'unit_id':17,'sample_bbox':[12,12,72,88]},
                 {'unit_id':39,'sample_bbox':[140,12,200,88]}]
        rgb=np.array(source);mask=np.ones(rgb.shape[:2],bool);mask[:2]=False
        labels,_,_,report=classify_source_legend(source,rgb,mask,entries,Affine.identity(),trees=30)
        self.assertGreater((labels[20:80,20:90]==17).mean(),.95)
        self.assertGreater((labels[20:80,150:220]==39).mean(),.95)
        self.assertTrue(np.all(labels[~mask]==0))
        self.assertEqual(set(np.unique(labels)),{0,17,39})
        self.assertIn('no map checkpoints',report['training_source'])
        self.assertFalse(report['accuracy_measured'])

    def test_single_source_unit_does_not_require_two_probability_columns(self):
        source=Image.new('RGB',(40,40),(70,160,190));rgb=np.asarray(source)
        labels,_,margin,_=classify_source_legend(source,rgb,np.ones((40,40),bool),[{'unit_id':8,'sample_bbox':[2,2,38,38]}],Affine.identity(),trees=10)
        self.assertEqual(set(np.unique(labels)),{8});self.assertTrue(np.isinf(margin).all())


if __name__=='__main__':unittest.main()
