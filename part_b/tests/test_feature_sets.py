from unittest import TestCase
import numpy as np
import torch

from mlp.feature_sets import CORE, OPTIONS, columns, compute, matched
from common import read_result as read_run


class FeaturesTest(TestCase):
    def test_projection(self):
        seq=np.zeros((2,11,2,7))
        seq[:,:,1,5]=4
        seq[:,:,0,2]=5
        seq[:,:,1,2]=np.arange(11)
        old=dict(fwd=np.array([-5.,5.]),dvx=np.array([5.,5.]),tgt_lead_dist=np.array([80.,5.]),
                 tgt_lead_headway=np.array([8.,.5]),d_ref_lane=np.array([3.,2.]),
                 tgt_wid=np.array([2.,2.]),tgt_lat_vel_lane=np.array([-.1,.2]))
        values=compute(seq,np.array([[11,5],[np.nan,np.nan]]),old)
        np.testing.assert_allclose(values[0],[0,10,2/3,25,8,3,.8,.6,0,-.2,0,.4],atol=1e-10)
        self.assertTrue(np.isnan(values[1,[4,5,6,7,9,10]]).all())
        self.assertEqual(values[1,2],0)
        self.assertEqual(values[1,11],0)

    def test_paired_init(self):
        old=read_run('stage6_5_recheck')['data']['names']
        self.assertEqual([len(columns(old,k)) for k in OPTIONS],[76,80,83,77,49,61,87,81,84,88])
        for k in OPTIONS:
            names=columns(old,k)
            self.assertEqual(len(names),len(set(names)))
            self.assertTrue(set(CORE)<=set(names))
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1730)
                model=matched(names,old)(len(names),[64]*3,.3,'gelu',False)
                state=torch.get_rng_state()
                torch.manual_seed(1730)
                ref=matched(old,old)(76,[64]*3,.3,'gelu',False)
                self.assertTrue(torch.equal(state,torch.get_rng_state()))
                for i,name in enumerate(names):
                    w=model.layers[0].weight[:,i]
                    if name in old:
                        self.assertTrue(torch.equal(w,ref.layers[0].weight[:,old.index(name)]))
                    else:
                        self.assertEqual(torch.count_nonzero(w),0)
