"""구간 단위 AP 재표집과 동점 처리를 검증한다."""
from unittest import TestCase

import numpy as np
from sklearn.metrics import average_precision_score

from mlp.evaluate import weighted_ap


class GroupTest(TestCase):
    def test_duplicated_segments_and_ties(self):
        y=np.array([1,1,0,1,0,0,0])
        p=np.array([.9,.8,.8,.8,.3,.4,.95])
        groups=np.array([0,1,1,2,0,1,2])
        weights=np.tile([[0,2,1],[3,0,0],[1,1,1],[0,0,3]],(11,1))
        expected=[]
        for counts in weights:
            sample=np.repeat(np.arange(len(y)),counts[groups])
            expected.append(average_precision_score(y[sample],p[sample]))
        np.testing.assert_allclose(weighted_ap(y,p,groups,weights),expected,atol=1e-12,rtol=0)
