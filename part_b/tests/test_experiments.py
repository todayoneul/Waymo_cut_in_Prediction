"""작은 합성 데이터만 사용하는 회귀 테스트."""
import unittest

import numpy as np
import torch

from mlp.dataset import preprocess
from mlp.experiments import cap_threshold, details
from mlp.models import MLP


class ExperimentTest(unittest.TestCase):
    def test_ties_and_caps(self):
        y = np.array([0, 1, 0, 0, 1])
        for dtype in [np.float32, np.float64]:
            scores = np.array([.8, .8, .5, .5, .3], dtype=dtype)
            for limit, wanted in [(0, 0), (1, 2), (2, 2), (3, 5)]:
                cut = cap_threshold(y, scores, limit)
                hit = scores.astype(np.float64) >= cut
                self.assertEqual(hit.sum(), wanted)
                self.assertLessEqual(hit[y == 0].sum(), limit)

    def test_time_edges(self):
        y = np.array([1, 1, 1, 1, 0])
        s = np.array([.9, .6, .2, .8, .9])
        lead = np.array([1.005, 2.005, 2.5, np.nan, 2.8])
        stats = details(y, s, s >= .5, (lead, np.array(['a']*5)))
        self.assertEqual(stats["times"], {"0-1":[1,1],"1-2":[1,1],"2-3":[0,1]})
        self.assertEqual(stats["missing_lead"], 1)

    def test_fit_only(self):
        X = np.array([[2.], [4.], [np.nan], [1000.]])
        pipe = preprocess(X, np.arange(3))
        self.assertEqual(pipe[0].statistics_[0], 3.)
        self.assertEqual(pipe[1].mean_[0], 3.)

    def test_output(self):
        for h in [64, [128,64], [128,64,32]]:
            self.assertEqual(MLP(76,h)(torch.zeros(4,76)).shape, (4,))


if __name__ == "__main__":
    unittest.main()
