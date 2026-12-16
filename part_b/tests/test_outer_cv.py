"""분할과 분류 결과의 집계 단위 확인."""
import unittest
import numpy as np

from mlp.outer_cv import assign_folds, counts, summarize


class OuterAggregation(unittest.TestCase):
    def test_folds(self):
        splits = [(np.roll(np.arange(5),-i)[:3], np.array([(3+i)%5]), np.array([(4+i)%5]))
                  for i in range(5)]
        np.testing.assert_array_equal(assign_folds(5,splits),[2,3,4,5,1])
        with self.assertRaises(ValueError):
            assign_folds(5,splits[:-1]+[splits[0]])

    def test_time_boundaries_and_unknown(self):
        y = np.array([1,1,1,1,1,1,0])
        hit = np.array([1,0,1,0,1,1,1],dtype=bool)
        lead = np.array([1,1.1,2,2.1,3,np.nan,np.nan])
        r = counts(y,hit,lead)
        self.assertEqual(r['bins'],[[1,1],[1,2],[1,2]])
        self.assertEqual((r['tp'],r['fp'],r['fn'],r['missing_lead']),(4,1,2,1))

    def test_pool_not_mean(self):
        class Data:
            y = np.array([1,0,1,0])
        scores = np.array([.9,.8,.3,.2])
        hit = scores>=np.array([.85,.85,.25,.25])
        rows = [dict(average_precision=1.,true_positive=1,true_negative=1,false_positive=0,false_negative=0)]*2
        r = summarize(Data,scores,hit,hit,np.array([1,0,3,0]),rows)
        self.assertAlmostEqual(r['ap'],(1+2/3)/2)
        self.assertEqual(r['fold_mean'],1)
        self.assertEqual(r['f1'],1)
