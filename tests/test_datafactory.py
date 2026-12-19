import json
from pathlib import Path
import tempfile
import unittest

from components.datafactory.BatteryLifeDataset import BatteryLifeDatasetFactory
from components.datafactory.BatteryLifeXQDateset import RAW_ROOT, BatteryLifeXQDateset
import numpy as np


class DatasetFactoryLocationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'raw'
        self.splits = self.root / 'splits'
        self.data = self.root / 'batteryLife'
        for directory in (self.raw / 'group', self.splits, self.data / 'Life labels', self.data / 'seen_unseen_labels'):
            directory.mkdir(parents=True)
        (self.raw / 'group' / 'a.pkl').write_bytes(b'')
        (self.raw / 'group' / 'unlisted.pkl').write_bytes(b'')
        (self.splits / 'one.json').write_text(
            json.dumps({'dataset': 'ONE', 'train': ['b.pkl', 'a.pkl'], 'val': [], 'test': ['c.pkl']}), encoding='utf-8')
        (self.data / 'seen_unseen_labels' / 'cal.json').write_text(json.dumps({'c.pkl': 'seen'}), encoding='utf-8')

    def create(self, **overrides):
        params = {
            'dataset': 'ONE', 'eval_cycle_max': 100, 'eval_cycle_min': 1, 'root_path': str(self.data),
            'seq_len': 1, 'charge_discharge_len': 300, 'early_cycle_threshold': 100, 'weighted_loss': False,
            'batch_size': 4, 'num_workers': 0, 'split_dir': str(self.splits), 'data_root': str(self.raw),
        }
        params.update(overrides)
        return BatteryLifeDatasetFactory(**params)

    def test_splits_and_raw_files_come_from_the_configured_directories(self):
        factory = self.create()
        self.assertEqual(factory.get_split_files('ONE'), (['b.pkl', 'a.pkl'], [], ['c.pkl']))
        self.assertTrue((self.data / 'data' / 'a.pkl').is_symlink())
        self.assertEqual((self.data / 'data' / 'a.pkl').resolve(), self.raw / 'group' / 'a.pkl')

    def test_without_a_split_directory_the_project_splits_are_used(self):
        factory = self.create(dataset='MATR', split_dir=None)
        self.assertIsNone(factory.split_dir)
        self.assertTrue(factory.train_files)
        self.assertNotEqual(factory.train_files, ['b.pkl', 'a.pkl'])

    def test_seen_unseen_labels_are_merged_in_memory_without_writing_a_file(self):
        factory = self.create()
        self.assertEqual(factory.seen_unseen_record, {'c.pkl': 'seen'})
        self.assertFalse((self.data / 'seen_unseen_labels' / 'all_seen_unseen_labels.json').exists())


class LossWeightTests(unittest.TestCase):
    """每条样本的权重由所属数据集的样本数决定，并与样本顺序一一对应。"""

    def factory(self, labels, weighted=True):
        factory = BatteryLifeDatasetFactory.__new__(BatteryLifeDatasetFactory)
        factory.total_dataset_ids = labels
        factory.total_charge_discharge_curves = [None] * len(labels)
        factory.weighted_loss, factory.flag = weighted, 'train'
        return factory

    def test_weights_follow_the_sample_order_of_their_dataset(self):
        labels = [3, 0, 3, 0, 3, 17]
        factory = self.factory(labels)
        np.testing.assert_allclose(factory.get_loss_weight('1/n'), [1 / 3, 1 / 2, 1 / 3, 1 / 2, 1 / 3, 1.0])
        np.testing.assert_allclose(
            factory.get_loss_weight('1/log(x+1)'), 1 / np.log([3 / 1 + 1, 2 / 1 + 1, 4, 3, 4, 2]))

    def test_unweighted_or_non_training_loaders_use_unit_weights(self):
        np.testing.assert_array_equal(self.factory([3, 0, 3], weighted=False).get_loss_weight('1/n'), np.ones(3))
        factory = self.factory([3, 0, 3])
        factory.flag = 'test'
        np.testing.assert_array_equal(factory.get_loss_weight('1/n'), np.ones(3))


class XQFactoryLocationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'raw'
        self.splits = self.root / 'splits'
        for directory in (self.raw / 'group', self.splits, self.root / 'data' / 'Life labels',
                          self.root / 'data' / 'seen_unseen_labels'):
            directory.mkdir(parents=True)
        (self.raw / 'group' / 'x.pkl').write_bytes(b'')
        (self.splits / 'one.json').write_text(
            json.dumps({'dataset': 'ONE', 'train': ['x.pkl'], 'val': [], 'test': []}), encoding='utf-8')
        (self.root / 'data' / 'Life labels' / 'one.json').write_text(json.dumps({'x.pkl': 500}), encoding='utf-8')
        (self.root / 'data' / 'seen_unseen_labels' / 'one.json').write_text(
            json.dumps({'x.pkl': 'seen'}), encoding='utf-8')

    def test_splits_and_raw_files_come_from_the_configured_directories(self):
        factory = BatteryLifeXQDateset(
            'ONE', batch_size=4, root_path=str(self.root / 'data'), cache_dir=str(self.root / 'cache'),
            split_dir=str(self.splits), raw_root=str(self.raw))
        self.assertEqual(factory.splits, {'train': ['x.pkl'], 'val': [], 'test': []})
        self.assertEqual(factory.raw_root, self.raw)
        self.assertEqual(list(factory.paths), ['x.pkl'])

    def test_raw_files_default_to_the_platform_directory(self):
        factory = BatteryLifeXQDateset(
            'ONE', batch_size=4, root_path=str(self.root / 'data'), cache_dir=str(self.root / 'cache'),
            split_dir=str(self.splits))
        self.assertEqual(factory.raw_root, RAW_ROOT)


if __name__ == '__main__':
    unittest.main()
