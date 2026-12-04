import unittest

import numpy as np
import torch

from speechlab.common import split_map
from speechlab.features import frame_centers,project
from speechlab.models import SpeechModel,evidence_loss
from speechlab.rl import advantages,clipped_loss


class ModelContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(2)

    def test_padding_does_not_change_prediction(self):
        for kind in ['mean','attention','slots','recurrent']:
            m=SpeechModel(16,kind,4).eval();x=torch.randn(1,9,16);valid=torch.ones(1,9,dtype=torch.bool)
            a=m(x,valid)['logits']
            xp=torch.cat([x,torch.randn(1,12,16)*100],1)
            vp=torch.cat([valid,torch.zeros(1,12,dtype=torch.bool)],1)
            b=m(xp,vp)['logits']
            self.assertTrue(torch.allclose(a,b,atol=1e-6),kind)

    def test_replay_identical_log_probs(self):
        m=SpeechModel(16,'recurrent',4).eval();h=torch.randn(3,12,16);mask=torch.ones(3,12,dtype=torch.bool)
        a=m.rollout(h,mask);b=m.rollout(h,mask,a['actions'],a['answer'])
        self.assertTrue(torch.allclose(a['log_probs'],b['log_probs'],atol=1e-6))

    def test_evidence_gradients_and_missing_negatives(self):
        m=SpeechModel(16,'slots',4).eval();h=torch.randn(2,12,16);mask=torch.ones(2,12,dtype=torch.bool)
        pos=torch.randn(2,16,requires_grad=True);neg=torch.randn(2,3,16,requires_grad=True)
        r=m(h,mask);loss,_=evidence_loss(r,pos,neg,torch.ones(2,3,dtype=torch.bool),torch.tensor([0,1]),margin=2,routing='contrast')
        loss.backward()
        self.assertGreater(m.project[0].weight.grad.abs().sum().item(),0)
        self.assertIsNone(pos.grad);self.assertIsNone(neg.grad)
        # Routing weights must not create a shortcut gradient into class queries.
        self.assertIsNone(m.readout.queries.grad)
        loss,_=evidence_loss(m(h,mask),pos,neg,torch.zeros(2,3,dtype=torch.bool),torch.tensor([0,1]))
        self.assertEqual(loss.item(),0);self.assertTrue(torch.isfinite(loss))

    def test_rl_zero_variance_and_gradient(self):
        reward=torch.tensor([[0.,0.,0.],[1.,0.,1.]])
        adv=advantages(reward)
        self.assertTrue(torch.equal(adv[0],torch.zeros(3)))
        self.assertAlmostEqual(adv[1].mean().item(),0,places=5)
        new=torch.zeros(6,5,requires_grad=True);loss=clipped_loss(new,new.detach(),adv.flatten())
        loss.backward();self.assertGreater(new.grad.abs().sum().item(),0)

    def test_convolution_time_coordinates(self):
        t=frame_centers(3,[10,3,3,3,3,2,2],[5,2,2,2,2,2,2])
        np.testing.assert_allclose(t,[199.5/16000,519.5/16000,839.5/16000])

    def test_projection_and_splits(self):
        x=np.array([[2.,3.]],np.float32)
        np.testing.assert_allclose(project(x,{'mean':np.array([1.,1.]),'components':np.eye(2)}),[[1.,2.]])
        self.assertEqual(len(split_map()),91)


if __name__=='__main__':unittest.main()
