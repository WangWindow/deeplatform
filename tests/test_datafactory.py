import json
import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

from components.datafactory.BatteryLifeDataset import (
    BatteryLifeDatasetFactory, dataset_index, life_class_index, locate_cells,
)
from components.datafactory.BatteryLifeXQDateset import RAW_ROOT, BatteryLifeXQDateset
from components.metric.mae import Mae
from components.metric.rmse import Rmse
from components.validate.batteryLife_validate import BatteryLifeValidate
import numpy as np
from sklearn.preprocessing import StandardScaler
from task.batteryLife_run import BatteryLifeRun
import torch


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
        self.assertEqual(factory.paths, {'a.pkl': self.raw / 'group' / 'a.pkl'})
        self.assertFalse((self.data / 'data').exists())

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


def write_cell(path, cycles=12):
    """一块合成的电芯：每圈先充电后放电，容量随循环缓慢下降。"""
    records = []
    for index in range(cycles):
        current = [0.5] * 20 + [-0.5] * 20
        capacity = np.linspace(0.0, 0.5 - index * 0.01, 40)
        records.append({
            'current_in_A': current,
            'voltage_in_V': np.linspace(3.0, 4.1, 40),
            'charge_capacity_in_Ah': np.where(np.asarray(current) > 0, capacity, 0.5),
            'discharge_capacity_in_Ah': np.where(np.asarray(current) < 0, capacity, 0.5),
            'time_in_s': list(range(40)),
            'cycle_number': index + 1,
        })
    with open(path, 'wb') as stream:
        pickle.dump({'nominal_capacity_in_Ah': 1.0, 'cycle_data': records}, stream)


class DataRootTests(unittest.TestCase):
    """电芯按文件名在 data_root 的子目录中查找，不生成软链接；没有标签的电芯可以只参与预测。"""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'elsewhere'
        self.cells = self.raw / 'cells'
        self.splits = self.root / 'splits'
        self.labels = self.root / 'labels'
        for directory in (self.cells, self.splits, self.labels / 'Life labels', self.labels / 'seen_unseen_labels'):
            directory.mkdir(parents=True)
        for name in ['CALCE_a.pkl', 'OX_b.pkl', 'OX_c.pkl']:
            write_cell(self.cells / name)
        self.write('Life labels/labels.json', {'CALCE_a.pkl': 500, 'OX_b.pkl': 600})
        self.write('seen_unseen_labels/seen.json',
                   {'CALCE_a.pkl': 'seen', 'OX_b.pkl': 'seen', 'OX_c.pkl': 'seen'})
        self.write('../splits/ONE.json',
                   {'dataset': 'ONE', 'train': ['CALCE_a.pkl'], 'val': [], 'test': ['OX_b.pkl', 'OX_c.pkl']})
        self.write('../splits/TWO.json',
                   {'dataset': 'TWO', 'train': ['OX_c.pkl'], 'val': [], 'test': ['CALCE_a.pkl']})
        self.scaler = StandardScaler().fit([[100.], [200.]])

    def write(self, name, value):
        (self.labels / name).write_text(json.dumps(value), encoding='utf-8')

    def create(self, dataset='ONE', **overrides):
        params = {
            'dataset': dataset, 'eval_cycle_max': 8, 'eval_cycle_min': 1, 'root_path': str(self.labels),
            'seq_len': 1, 'charge_discharge_len': 20, 'early_cycle_threshold': 8, 'weighted_loss': False,
            'batch_size': 4, 'num_workers': 0, 'split_dir': str(self.splits),
            'data_root': [str(self.raw)], 'require_labels': False,
        }
        params.update(overrides)
        return BatteryLifeDatasetFactory(**params)

    def test_cells_are_read_from_every_root_without_links(self):
        factory = self.create()
        self.assertFalse((self.labels / 'data').exists())
        data, loader = factory.get_dataset_loader('test', label_scaler=self.scaler, life_class_scaler=self.scaler)
        self.assertEqual(len(data), 16)
        self.assertEqual(sorted(set(data.total_filenames)), ['OX_b.pkl', 'OX_c.pkl'])
        self.assertTrue(np.isnan(data.total_labels[8:]).all())
        self.assertFalse(np.isnan(data.total_labels[:8]).any())
        self.assertEqual(data.total_seen_unseen_IDs, [1] * 16)
        self.assertEqual(data.total_dataset_ids, [-1] * 16)
        self.assertEqual(data.total_labels.shape, (16, 1))
        # 单个目录与目录列表等价
        self.assertEqual(self.create(data_root=str(self.raw)).paths, factory.paths)

    def test_labels_are_required_by_default(self):
        factory = self.create(require_labels=True)
        data, _ = factory.get_dataset_loader('test', label_scaler=self.scaler, life_class_scaler=self.scaler)
        self.assertEqual(sorted(set(data.total_filenames)), ['OX_b.pkl'])
        self.assertEqual(data.total_dataset_ids, [-1] * 8)
        train, _ = factory.get_dataset_loader('train')
        self.assertEqual(len(train), 8)
        self.assertEqual(train.total_dataset_ids, [0] * 8)
        self.assertEqual(train.class_labels, [2] * 8)

    def test_unlabelled_training_cells_are_rejected(self):
        factory = self.create('TWO')
        factory.flag = 'train'
        with self.assertRaisesRegex(ValueError, '没有寿命标签'):
            factory.get_dataset_loader('train')

    def test_same_names_keep_the_newest_file_across_roots(self):
        newer = self.root / 'newer'
        (newer / 'cells').mkdir(parents=True)
        write_cell(newer / 'cells' / 'CALCE_a.pkl')
        os.utime(newer / 'cells' / 'CALCE_a.pkl', (2_000_000_000, 2_000_000_000))
        # 寿命标签目录和隐藏目录中的同名文件不参与查找
        for skipped in ('Life labels', '.cache'):
            (newer / skipped).mkdir()
            write_cell(newer / skipped / {'Life labels': 'OX_b.pkl', '.cache': 'OX_c.pkl'}[skipped])
        roots = [str(self.raw), str(newer)]
        names = ['CALCE_a.pkl', 'OX_b.pkl', 'OX_c.pkl']
        self.assertEqual(locate_cells(roots, names), {
            'CALCE_a.pkl': newer / 'cells' / 'CALCE_a.pkl',
            'OX_b.pkl': self.cells / 'OX_b.pkl',
            'OX_c.pkl': self.cells / 'OX_c.pkl',
        })
        self.assertEqual(locate_cells(roots[0], names), {name: self.cells / name for name in names})

    def test_missing_cells_and_roots_are_reported_when_read(self):
        with self.assertRaisesRegex(FileNotFoundError, '子目录中没有 missing.pkl'):
            self.create().read_cell_data_according_to_prefix('missing.pkl')
        with self.assertRaisesRegex(NotADirectoryError, '数据目录不存在'):
            self.create(data_root=[str(self.root / 'missing')])
        with self.assertRaisesRegex(ValueError, '数据划分'):
            self.create('MISSING')

    def test_empty_groups_give_empty_loaders(self):
        self.write('../splits/EMPTY.json',
                   {'dataset': 'EMPTY', 'train': ['CALCE_a.pkl'], 'val': [], 'test': []})
        factory = self.create('EMPTY')
        for flag in ('val', 'test'):
            data, loader = factory.get_dataset_loader(flag, label_scaler=self.scaler, life_class_scaler=self.scaler)
            self.assertEqual(len(data), 0)
            self.assertEqual(list(loader), [])
        train, _ = factory.get_dataset_loader('train')
        self.assertEqual(len(train), 8)

    def test_training_without_usable_samples_is_rejected(self):
        # OX_c.pkl 没有寿命标签，要求标签时被跳过，训练集因此为空
        self.write('../splits/NONE.json', {'dataset': 'NONE', 'train': ['OX_c.pkl'], 'val': [], 'test': []})
        with self.assertRaisesRegex(ValueError, '训练集没有可用样本'):
            self.create('NONE', require_labels=True).get_dataset_loader('train')

    def test_life_class_of_unlabelled_cells(self):
        classes = {'1': (0, 100), '2': (100, 1000)}
        self.assertEqual(life_class_index(50, classes), 1)
        self.assertEqual(life_class_index(None, classes), -1)
        self.assertEqual(dataset_index('OX_b.pkl'), -1)
        self.assertEqual(dataset_index('CALCE_a.pkl'), 0)


class UnlabelledPredictionTests(unittest.TestCase):
    def test_metrics_ignore_cells_without_truth(self):
        class Model(torch.nn.Module):
            def forward(self, values, mask):
                return values

        accelerator = SimpleNamespace(
            device=torch.device('cpu'), wait_for_everyone=lambda: None,
            gather_for_metrics=lambda values, **keywords: values,
        )
        dataset = SimpleNamespace(label_scaler=SimpleNamespace(var_=np.array([1.]), mean_=np.array([0.])))
        values = torch.tensor([[10.], [20.], [30.]])
        labels = torch.tensor([[100.], [float('nan')], [120.]])
        batch = (values, torch.ones(3, 1), labels, torch.ones(3), torch.zeros(3), torch.ones(3),
                 torch.ones(3), ['a.pkl', 'b.pkl', 'a.pkl'])
        validator = BatteryLifeValidate({'mae': Mae(), 'rmse': Rmse()})
        result, predictions = validator.validate(
            accelerator, Model(), dataset, [batch], compute_seen_unseen=True, return_predictions=True)
        self.assertAlmostEqual(result['mae'], 90.0)
        self.assertAlmostEqual(result['seen_rmse'], 90.0)
        self.assertIsNone(result['unseen_mae'])
        self.assertEqual([item['target'] for item in predictions], [100.0, None, 120.0])

    def test_predictions_without_truth_are_averaged_per_battery(self):
        averaged = BatteryLifeRun.average_battery_predictions([
            {'file_name': 'a.pkl', 'prediction': 1.0, 'target': None},
            {'file_name': 'a.pkl', 'prediction': 3.0, 'target': None},
            {'file_name': 'b.pkl', 'prediction': 5.0, 'target': 4.0},
        ])
        self.assertEqual(averaged, [
            {'file_name': 'a.pkl', 'prediction': 2.0, 'target': None},
            {'file_name': 'b.pkl', 'prediction': 5.0, 'target': 4.0},
        ])
        with self.assertRaises(ValueError):
            BatteryLifeRun.average_battery_predictions([
                {'file_name': 'b.pkl', 'prediction': 1.0, 'target': 4.0},
                {'file_name': 'b.pkl', 'prediction': 2.0, 'target': 5.0},
            ])


if __name__ == '__main__':
    unittest.main()
