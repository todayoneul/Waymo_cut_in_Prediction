import unittest
import numpy as np
from mlp.dataset import TrainData
from mlp.final_fit import partition
from mlp.final_validation import choose, compare_intervals


class FinalValidation(unittest.TestCase):
    def test_decisions(self):
        def outcome(low,high,early,fp):
            return choose({'ap':[0,low,high],'early':[0,early,1]},87,fp)[0]
        self.assertEqual(outcome(.002,.01,-.01,94),'AG')
        self.assertEqual(outcome(-.01,-.001,.01,82),'G')
        self.assertEqual(outcome(-.003,.004,.01,87),'AG')
        self.assertEqual(outcome(-.003,.004,.01,88),'G')
        self.assertEqual(outcome(-.003,.004,0,82),'G')

    def test_partition_disjoint(self):
        d=TrainData(np.zeros((100,2)),np.arange(100)%2,np.arange(100),
                    np.arange(100)//4,['a','b'],'now')
        fit,mon=partition(d)
        self.assertEqual(len(fit)+len(mon),100)
        self.assertFalse(set(d.groups[fit]) & set(d.groups[mon]))
        np.testing.assert_array_equal(mon,partition(d)[1])

    def test_paired_ties(self):
        y=np.tile([1,0],12)
        scores=np.tile([.5,.5],12)
        p={'G':scores,'AG':scores}
        ci=compare_intervals(y,np.arange(24)//2,y==1,p,{k:a>=.5 for k,a in p.items()},repeats=40)
        np.testing.assert_allclose(ci['G']['ap'],[.5,.5,.5])
        for v in ci['delta'].values():
            np.testing.assert_array_equal(v,np.zeros(3))
