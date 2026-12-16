"""합성 데이터로 학습과 평가 경로를 검증한다."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mlp import experiments, final_fit, final_validation, outer_cv
from mlp.candidates import settings
from mlp.dataset import TrainData, partitions
from mlp.feature_sets import make_extra
from common import read_result as read_run


class Reproduction(unittest.TestCase):
    def test_report_configs(self):
        reference = read_run('stage7_outer')
        for label, summary in reference['summary'].items():
            key = label.split('_')[0]
            seed = None if key == 'B0' else (1731 if label.endswith('_1731') else 1730)
            for row in summary['folds']:
                cfg = settings(key, row['fold'], seed)
                self.assertEqual(cfg, row['config'])
                self.assertEqual(cfg['seed'] + row['fold'], row['seed'])
        for key, model in read_run('stage8_validation')['models'].items():
            self.assertEqual(settings(key, 1, 1730), model['config'])

    def test_incomplete_fit_rejected(self):
        with TemporaryDirectory() as folder, patch.object(final_validation, 'RUNS', Path(folder)):
            for tag in ['try-stage8_smoke', 'try-stage8_fit', '../try-stage8_fit']:
                with self.assertRaises(ValueError):
                    final_validation.report(tag)

    def test_train_only_reproduction(self):
        torch.set_num_threads(1)
        names = read_run('stage7_outer')['data']['names']
        rng = np.random.default_rng(42)
        n = 200
        d = TrainData(rng.normal(size=(n, 76)), np.arange(n) % 2, np.arange(n),
                      np.arange(n)//4, names, 'synthetic')
        seq = np.zeros((n, 11, 2, 7))
        seq[:, -1, 1, 5] = 4
        bev = np.zeros((n, 5, 48, 96), dtype=np.uint8)
        bev[:, 0, 24, :] = 1
        extra = make_extra(d, seq, np.packbits(bev, axis=-1))
        self.assertEqual(extra.shape, (n, 12))
        splits = list(partitions(d))
        # 세 시간대에 모두 양성 표본을 배정한다.
        lead = np.arange(n) % 3 + .5
        def short(key, fold, seed):
            return settings(key, fold, seed, smoke=True)
        with TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(experiments, 'HOME', root))
            stack.enter_context(patch.object(outer_cv, 'HOME', root))
            for mod in (outer_cv, final_fit):
                stack.enter_context(patch.object(mod, 'prepare', return_value=(d, splits, {})))
                stack.enter_context(patch.object(mod, 'train_extra', return_value=(extra, {})))
            stack.enter_context(patch.object(outer_cv, 'metadata', return_value=(lead, None)))
            stack.enter_context(patch.object(outer_cv, 'settings', side_effect=short))
            result = outer_cv.run()
            self.assertEqual(len(result['summary']), 7)
            for row in result['summary'].values():
                self.assertEqual(len(row['folds']), 5)
                self.assertEqual(row['tp'] + row['fn'], 100)
            self.assertTrue((root/'runs'/result['run']/'stage7_outer.csv').is_file())
            tag = final_fit.train(smoke_only=True)
            self.assertFalse((root/'runs'/tag/'frozen.json').exists())
            for key in ('G', 'AG'):
                self.assertTrue((root/'runs'/tag/('smoke-'+key)/'best.pt').is_file())
            self.assertFalse((root/'results').exists())

    def test_frozen_pair_and_separate_validation_on_synthetic_data(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(21)
        names = read_run('stage7_outer')['data']['names']

        def sample(start):
            ids = np.arange(start, start + 240)
            d = TrainData(rng.normal(size=(len(ids), 76)), ids % 2, ids,
                          ids//4, names, 'synthetic')
            return d, rng.normal(size=(len(ids), 12))

        train, extra = sample(0)
        val, val_extra = sample(1000)
        with TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(experiments, 'HOME', root))
            stack.enter_context(patch.object(final_validation, 'RUNS', root/'runs'))
            stack.enter_context(patch.object(final_fit, 'prepare', return_value=(train, [], {'created_utc':'synthetic'})))
            stack.enter_context(patch.object(final_fit, 'train_extra', return_value=(extra, {})))
            inputs = stack.enter_context(patch.object(final_validation, 'validation_inputs',
                                                      return_value=(val, val_extra)))
            stack.enter_context(patch.object(final_validation, 'metadata',
                                             return_value=(val.ids % 3 + .5, None)))
            tag = final_fit.train()
            inputs.assert_not_called()
            result = final_validation.report(tag)
            self.assertEqual(result, final_validation.report(tag))
            inputs.assert_called_once()
            for k in ('G', 'AG'):
                self.assertEqual(result['metrics'][k]['threshold'], result['models'][k]['threshold'])
            self.assertTrue((root/'runs'/tag/'stage8_validation.csv').is_file())
            self.assertFalse((root/'results').exists())
