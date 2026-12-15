import json,sys,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'/'evaluator'))
from metric import decode_rle,from_labels,score_instances
from policy import CONTRACT

class DatasetTests(unittest.TestCase):
    def test_fixed_datasets_and_reference_masks(self):
        for root in [ROOT/'environment'/'data',ROOT/'tests'/'hidden_data']:
            rows=json.loads((root/'manifest.json').read_text())['episodes']
            for e in rows:
                with Image.open(root/e['image']) as im:w,h=im.size
                self.assertLessEqual(max(w,h),1024)
                if 'instances' in e:
                    masks=[decode_rle(s,w,h) for s in json.loads((root/e['instances']).read_text())]
                else:
                    labels=tifffile.imread(root/e['mask']);self.assertEqual(labels.shape,(h,w));masks=from_labels(labels)
                    self.assertEqual((w,h),(e['width'],e['height']))
                self.assertTrue(all(len(x)>0 for x in masks))
                self.assertEqual(score_instances(masks,masks)['map'],1.)
                self.assertEqual(score_instances([],masks)['map'],0. if masks else 1.)
    def test_data_counts_and_group_balance(self):
        from collections import Counter
        rows=json.loads((ROOT/'tests'/'hidden_data'/'manifest.json').read_text())['episodes']
        self.assertEqual(len(rows),CONTRACT['heldout_tiles'])
        counts=Counter(e['stratum'] for e in rows)
        self.assertEqual(len(set(counts.values())),1)
        if CONTRACT['navigation_memory']:
            self.assertTrue(any(e['width']==1024 and e['height']==1024 for e in rows))
            self.assertTrue(any(e['width']>e['height'] for e in rows))
            self.assertTrue(any(e['width']<e['height'] for e in rows))

if __name__=='__main__':unittest.main()
