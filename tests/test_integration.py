import os
import unittest
from pathlib import Path

import numpy as np
import torch

from speechlab.common import ROOT
from speechlab.data import Corpus,collate
from speechlab.inference import Predictor
from speechlab.features import load_audio


@unittest.skipUnless((ROOT/'cache/smoke/pca_info.json').exists(),'Run smoke pipeline first')
class RealCacheContracts(unittest.TestCase):
    def test_pca_fitted_only_on_training_speakers(self):
        train=Corpus(ROOT/'cache/smoke','train');valid=Corpus(ROOT/'cache/smoke','val')
        test=Corpus(ROOT/'cache/smoke','test')
        with np.load(ROOT/'cache/smoke/pca.npz') as p:
            self.assertEqual(set(p['train_names']),{r['name'] for r in train.rows})
        self.assertFalse({r['actor'] for r in train.rows}&{r['actor'] for r in valid.rows})
        self.assertFalse({r['actor'] for r in train.rows}&{r['actor'] for r in test.rows})
        for i,candidates in enumerate(train.candidates):
            for j in candidates:
                a,b=train.rows[i],train.rows[j]
                self.assertEqual((a['actor'],a['sentence']),(b['actor'],b['sentence']))
                self.assertNotEqual(a['y'],b['y'])

    @unittest.skipUnless(os.environ.get('HW4_AUDIO'),'Set HW4_AUDIO for online/cache equivalence test')
    def test_online_inference_matches_cached_features(self):
        engine=Predictor(ROOT/'runs/smoke/M4_evidence_s7/best.pt',ROOT/'cache')
        data=Corpus(ROOT/'cache/smoke','val');item=data[0]
        y=load_audio(Path(os.environ['HW4_AUDIO'])/(item['name']+'.wav'))
        online=engine(y);b=collate([item])
        with torch.no_grad():saved=engine.model(b['h'],b['mask'])['logits'].softmax(-1)[0].numpy()
        tolerance=2e-6 if data.manifest.get('device','cpu')=='cpu' else 5e-4
        np.testing.assert_allclose(online['prob'],saved,atol=tolerance)
        for bad in [np.zeros(3000,dtype=np.float32),np.ones(100,dtype=np.float32)]:
            with self.assertRaises(ValueError):engine(bad)


if __name__=='__main__':unittest.main()
