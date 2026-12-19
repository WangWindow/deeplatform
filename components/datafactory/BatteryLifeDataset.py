import copy
import json
import os
import pickle
from pathlib import Path

from tqdm import tqdm

from denseweight import DenseWeight
import torch
from core.register.registryhub import R
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.augmentation import BatchAugmentation_battery_revised
from components.datafactory import curves
import numpy as np
import polars as pl


def _unique_split_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f'重复 JSON 字段：{key!r}')
        values[key] = value
    return values


class BatteryLifeDataSplit:
    """加载每个 JSON 中的 dataset、train、val、test 字段。"""

    def __init__(self, split_dir=None):
        self.split_dir = (
            Path(__file__).resolve().parents[2] / 'datasets' / 'batteryLife' / 'data_split'
            if split_dir is None else Path(split_dir).resolve()
        )
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f'数据划分目录不存在或不是目录：{self.split_dir}')
        paths = sorted(self.split_dir.glob('*.json'))
        if not paths:
            raise ValueError(f'数据划分目录中没有 JSON 文件：{self.split_dir}')

        records, owners = {}, {}
        for path in paths:
            try:
                with path.open(encoding='utf-8') as stream:
                    data = json.load(stream, object_pairs_hook=_unique_split_keys)
            except ValueError as exc:
                raise ValueError(f'{path}: 无法解析数据划分 JSON：{exc}') from exc
            dataset, split = self._validate_split(path, data)
            if dataset in records:
                raise ValueError(f'{path}: 数据集 {dataset!r} 与 {owners[dataset]} 重复')
            records[dataset] = split
            owners[dataset] = path
        self.split_record = records

    @staticmethod
    def _validate_split(path, data):
        if not isinstance(data, dict):
            raise ValueError(f'{path}: 顶层必须是包含 dataset、train、val、test 的字典')
        required = {'dataset', 'train', 'val', 'test'}
        if set(data) != required:
            missing = sorted(required - set(data))
            unknown = sorted(set(data) - required)
            raise ValueError(f'{path}: 必须包含 dataset、train、val、test；缺少 {missing}，未知字段 {unknown}')
        dataset = data['dataset']
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError(f'{path}: dataset 必须是非空字符串')
        location = f'{path}: {dataset}'
        owners, split = {}, {}
        for flag in ('train', 'val', 'test'):
            files = data[flag]
            if not isinstance(files, list):
                raise ValueError(f'{location}.{flag}: 必须是文件名列表')
            for index, filename in enumerate(files):
                if not isinstance(filename, str) or not filename.strip():
                    raise ValueError(f'{location}.{flag}[{index}]: 文件名必须是非空字符串')
                if filename in owners:
                    previous = owners[filename]
                    if previous == flag:
                        raise ValueError(f'{location}.{flag}: 文件 {filename!r} 重复')
                    raise ValueError(f'{location}: 文件 {filename!r} 同时出现在 {previous} 和 {flag}')
                owners[filename] = flag
            split[flag] = files
        return dataset, split


# 按文件名查找电芯时跳过的目录，与原来平铺软链接时排除的目录相同
EXCLUDED_DIRECTORIES = ('Life labels', '__pycache__', 'life_bank_cache', 'seen_unseen_labels', 'READMEs')


def locate_cells(data_root, names):
    '''按文件名在 data_root 的各个子目录中查找电芯，返回 {文件名: 路径}。

    data_root 可以是一个目录，也可以是目录列表。电芯位于 <目录>/<子目录>/<文件名>，
    同名文件视为同一块电芯，保留修改时间最新的一份。只查找，不创建软链接。
    '''
    roots = [data_root] if isinstance(data_root, (str, Path)) else list(data_root)
    wanted = set(names)
    found = {}
    for root in roots:
        if not Path(root).is_dir():
            raise NotADirectoryError(f'数据目录不存在或不是目录：{root}')
        for directory in sorted(Path(root).iterdir()):
            if not directory.is_dir() or directory.name.startswith('.') or directory.name in EXCLUDED_DIRECTORIES:
                continue
            for path in sorted(directory.iterdir()):
                if path.name not in wanted or not path.is_file():
                    continue
                previous = found.get(path.name)
                if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
                    found[path.name] = path
    return found


def dataset_index(file_name):
    '''数据集编号只用于按数据集加权。表外的数据集归入 -1，不影响训练。'''
    return datasetName2ids.get(file_name.split('_')[0], -1)


def life_class_index(eol, life_classes):
    '''按寿命区间取类别；没有寿命标签的电芯记为 -1。'''
    if eol is not None:
        for class_label, (low, high) in life_classes.items():
            if low <= eol < high:
                return int(class_label)
    return -1


@R.dataFactory.register
class BatteryLifeDatasetFactory:
    def __init__(self, dataset, eval_cycle_max, eval_cycle_min, root_path, seq_len, charge_discharge_len, early_cycle_threshold,
                 weighted_loss, batch_size, num_workers = 8, split_dir = None, data_root = '/data/BatteryLife_Processed',
                 require_labels = True):
        self.label_scaler = None
        self.raw_labels = None
        self.weights = None
        self.life_class_scaler = None
        self.scaled_life_classes = None
        self.total_filenames = None
        self.total_seen_unseen_IDs = None
        self.total_cj_aug_charge_discharge_curves = None
        self.total_dataset_ids = None
        self.class_labels = None
        self.unique_labels = None
        self.total_labels = None
        self.total_curve_attn_masks = None
        self.total_charge_discharge_curves = None
        self.unseen_seen_record = None
        self.files = None
        self.flag = None
        self.weighted_loss = weighted_loss
        self.dataset = dataset
        self.eval_cycle_min = eval_cycle_min
        self.eval_cycle_max = eval_cycle_max
        self.root_path = root_path
        self.seq_len = seq_len
        self.charge_discharge_len = charge_discharge_len
        self.early_cycle_threshold = early_cycle_threshold
        self.split_dir = split_dir
        # 没有寿命标签的电芯默认跳过；评估和推理可以保留它们，只输出预测
        self.require_labels = require_labels
        with Path(__file__).with_name('life_classes.json').open(encoding='utf-8') as fp:
            self.life_classes = json.load(fp)
        self.KDE_samples = []
        self.aug_helper = BatchAugmentation_battery_revised()
        self.train_files, self.val_files, self.test_files = self.get_split_files(dataset)
        self.batch_size = batch_size
        self.num_workers = num_workers
        #合并 seen_unseen_labels 下的文件。结果只保留在内存中，不改写 root_path 下的文件
        seen_unseen_folder = Path(root_path + '/seen_unseen_labels')
        merged = {}
        for f in sorted(seen_unseen_folder.glob("*.json")):
            if f.name == "all_seen_unseen_labels.json":  # 旧版本写出的合并结果
                continue
            with open(f, encoding="utf-8") as fp:
                data = json.load(fp)
            merged.update(data)
        self.seen_unseen_record = merged
        #按文件名在 data_root 的子目录中查找电芯，不创建软链接；列表外的文件在读取时才报错
        self.data_root = data_root
        self.paths = locate_cells(data_root, self.train_files + self.val_files + self.test_files)
        #合并所有标签
        self.all_file_life_labels = {}
        labels_folder = Path(root_path + '/Life labels')
        for f in sorted(labels_folder.glob("*.json")):
            with open(f, encoding="utf-8") as fp:
                life_label = json.load(fp)
            self.all_file_life_labels.update(life_label)


    def get_split_files(self, dataset):
        split = BatteryLifeDataSplit(getattr(self, 'split_dir', None))
        record = split.split_record.get(dataset)
        if record is None:
            raise ValueError(f'数据划分 {dataset!r} 不在 {split.split_dir} 中')
        return record['train'], record['val'], record['test']


    def get_dataset_loader(self, flag, label_scaler=None, life_class_scaler=None):
        assert flag in ['train', 'test', 'val']
        self.flag = flag
        if flag == 'train':
            self.files = [i for i in self.train_files]
        elif flag == 'val':
            self.files = [i for i in self.val_files]
        elif flag == 'test':
            self.files = [i for i in self.test_files]
            self.unseen_seen_record = self.seen_unseen_record
        (self.total_charge_discharge_curves, self.total_curve_attn_masks, self.total_labels, self.unique_labels, self.class_labels,
         self.total_dataset_ids, self.total_cj_aug_charge_discharge_curves, self.total_seen_unseen_IDs, self.total_filenames) = self.read_data()
        if flag == 'train' and not len(self.total_labels):
            raise ValueError('训练集没有可用样本，请检查划分、寿命标签和观察窗口')
        self.KDE_samples = copy.deepcopy(self.total_labels) if flag == 'train' else []
        self.weights = self.get_loss_weight()
        if flag == 'train' and label_scaler is None:
            self.label_scaler = StandardScaler()
            self.life_class_scaler = StandardScaler()
            self.label_scaler.fit(np.array(self.unique_labels).reshape(-1, 1))
            self.life_class_scaler.fit(np.array(self.class_labels).reshape(-1, 1))
            self.total_labels = self.label_scaler.transform(np.array(self.total_labels).reshape(-1, 1))
            self.scaled_life_classes = np.array(self.class_labels) - 1
        else:
            # validation set or testing set
            assert label_scaler is not None
            self.label_scaler = label_scaler
            self.life_class_scaler = life_class_scaler
            # 空分组（例如没有验证集）没有样本可变换，StandardScaler 不接受空数组
            self.total_labels = (
                self.label_scaler.transform(np.array(self.total_labels).reshape(-1, 1))
                if len(self.total_labels) else np.empty((0, 1))
            )
            self.scaled_life_classes = np.array(self.class_labels) - 1

        dataset = BatteryLifeDataset(self.total_charge_discharge_curves, self.total_curve_attn_masks, self.total_labels, self.class_labels,
                 self.total_dataset_ids, self.total_cj_aug_charge_discharge_curves, self.total_seen_unseen_IDs,self.scaled_life_classes,self.weights,
                 self.label_scaler, self.life_class_scaler, self.total_filenames)

        if flag == 'test' or flag == 'val':
            shuffle_flag = False
            drop_last = False

        else:
            shuffle_flag = True
            drop_last = True

        data_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle_flag,
            num_workers=self.num_workers if len(dataset) else 0,
            drop_last=drop_last,
            collate_fn=batteryLife_collate_fn_baseline
        )

        return dataset, data_loader

    def get_loss_weight(self, method='KDE'):
        '''
        Get the weight for weighted loss
        method can be ['1/n', '1/log(x+1)', 'KDE']
        '''
        if self.weighted_loss and self.flag == 'train':
            if method in ('1/n', '1/log(x+1)'):
                # 窗口函数保持样本顺序；每条样本的权重由它所属数据集的样本数决定
                per_label = (
                    pl.DataFrame({'label': self.total_dataset_ids}, schema={'label': pl.Int64})
                    .with_columns(pl.col('label').count().over('label').alias('per_label'))
                    .to_series(1)
                    .to_numpy()
                )
                if method == '1/n':
                    weights = 1.0 / per_label
                else:
                    normalized_x = np.log(per_label / np.min(per_label) + 1)
                    weights = 1 / normalized_x
            elif method == 'KDE':
                # Define DenseWeight
                dw = DenseWeight(alpha=1.0)
                # Fit DenseWeight and get the weights for the 1000 samples
                dw.fit(self.KDE_samples)
                # Calculate the weight for an arbitrary target value
                weights = []
                for label in self.KDE_samples:
                    single_sample_weight = dw(label)[0]
                    weights.append(single_sample_weight)
            else:
                raise Exception('Not implemented')
            return weights
        else:
            return np.ones(len(self.total_charge_discharge_curves))

    def return_label_scaler(self):
        return self.label_scaler

    def return_life_class_scaler(self):
        return self.life_class_scaler

    def __len__(self):
        return len(self.total_labels)

    def read_data(self):
        '''
        read all data from files
        :return: x_enc, x_cycle_numbers, prompts, charge_data, discharge_data, RPT_masks, labels
        '''

        total_charge_discharge_curves = []
        total_curve_attn_masks = []
        total_labels = []  # RUL
        unique_labels = []
        class_labels = []  # the pseudo class for samples
        total_dataset_ids = []
        total_cj_aug_charge_discharge_curves = []
        total_seen_unseen_IDs = []
        total_filenames = []

        for file_name in tqdm(self.files):
            # if file_name not in BatteryLifeDataSplit.MICH_EXP_test_files and file_name not in BatteryLifeDataSplit.MICH_EXP_train_files and file_name not in split_recorder.MICH_EXP_val_files:
            #     dataset_id = datasetName2ids[file_name.split('_')[0]]
            # else:
            #     dataset_id = datasetName2ids['MICH_EXP']
            dataset_id = dataset_index(file_name)
            charge_discharge_curves, attn_masks, labels, eol, cj_aug_charge_discharge_curves = self.read_samples_from_one_cell(
                file_name)
            if charge_discharge_curves is None:
                # This battery has no life label
                continue

            class_labels += [life_class_index(eol, self.life_classes)] * len(charge_discharge_curves)

            total_charge_discharge_curves += charge_discharge_curves
            total_cj_aug_charge_discharge_curves += cj_aug_charge_discharge_curves
            total_curve_attn_masks += attn_masks
            total_labels += labels
            total_dataset_ids += [dataset_id for _ in range(len(labels))]
            total_filenames += [file_name] * len(labels)
            # total_center_vector_indices += [center_vector_index for _ in range(len(labels))]
            unique_labels.append(eol)
            if self.flag == 'test':
                seen_unseen_id = self.unseen_seen_record[file_name]
                if seen_unseen_id == 'unseen':
                    total_seen_unseen_IDs += [0 for _ in range(len(labels))]
                elif seen_unseen_id == 'seen':
                    total_seen_unseen_IDs += [1 for _ in range(len(labels))]
                else:
                    raise Exception('Check the bug!')
            else:
                total_seen_unseen_IDs += [1 for _ in range(
                    len(labels))]  # 1 indicates seen. This is not used on training or evaluation set
        return total_charge_discharge_curves, total_curve_attn_masks, np.array(
            total_labels), unique_labels, class_labels, total_dataset_ids, total_cj_aug_charge_discharge_curves, total_seen_unseen_IDs, total_filenames

    def read_cell_data_according_to_prefix(self, file_name):
        '''
        Read the battery data and eol according to the file_name
        The dataset is indicated by the prefix of the file_name
        '''
        global data
        path = self.paths.get(file_name)
        if path is None:
            raise FileNotFoundError(f'数据目录 {self.data_root} 的子目录中没有 {file_name}')
        with open(path, 'rb') as fp:
            data = pickle.load(fp)
        if file_name.startswith('Tongji'):
            file_name = file_name.replace('--', '-#')
        life_labels = self.all_file_life_labels
        if file_name in life_labels:
            eol = life_labels[file_name]
            if eol <= 0:
                eol = None
        else:
            eol = None
        return data, eol

    def window_bound(self, eol):
        '''可用循环数的上限：有寿命标签时不超过 EOL，没有标签时取完整的观察窗口。'''
        return self.early_cycle_threshold + 1 if eol is None else eol

    def read_cell_df(self, file_name):
        '''
        Read one cell and resample its charge and discharge curves.
        :param file_name: which file needs to be read
        :return: charge_discharge_curves, eol, nominal_capacity, cj_aug_charge_discharge_curves,
                 or None when the battery has no life label and labels are required
        '''
        data, eol = self.read_cell_data_according_to_prefix(file_name)
        if eol is None and getattr(self, 'require_labels', True):
            # This battery has no life label
            return None
        if eol is None and self.flag == 'train':
            raise ValueError(f'{file_name} 没有寿命标签，只能用于评估或推理')

        # obtain the charge and discahrge curves
        charge_discharge_curves = curves.charge_discharge_curves(
            file_name, data, self.window_bound(eol), self.early_cycle_threshold, self.charge_discharge_len)
        nominal_capacity = curves.nominal_capacity(file_name, data)
        cj_aug_charge_discharge_curves, fm_aug_charge_discharge_curves = self.aug_helper.batch_aug(
            charge_discharge_curves)

        return charge_discharge_curves, eol, nominal_capacity, cj_aug_charge_discharge_curves

    def read_samples_from_one_cell(self, file_name):
        '''
        read all samples using this function
        :param file_name: which file needs to be read
        :return: history_sohs, future_sohs, masks, cycles, prompts, charge_data, discharge_data and RPT_masks in each sample
        '''

        cell = self.read_cell_df(file_name)
        if cell is None:
            print(file_name, True)
            return None, None, None, None, None
        charge_discharge_curves_data, eol, nominal_capacity, cj_aug_charge_discharge_curves = cell
        bound = self.window_bound(eol)
        if bound <= self.early_cycle_threshold:
            print(file_name, False)
            return None, None, None, None, None

        # the charge and discharge data
        charge_discharge_curves = []  # [N, seq_len, fix_charge_resample_len]
        total_cj_aug_charge_discharge_curves = []
        attn_masks = []
        labels = []
        # get the early-life data
        early_charge_discharge_curves_data = charge_discharge_curves_data[:self.early_cycle_threshold]
        early_cj_aug_charge_discharge_curves = cj_aug_charge_discharge_curves[:self.early_cycle_threshold]
        if np.any(np.isnan(early_charge_discharge_curves_data)):
            raise Exception(f'Failure in {file_name} | Early data contains NaN! Cycle life is {eol}!')
        for i in range(self.seq_len, self.early_cycle_threshold + 1):
            if i >= bound:
                # If we encounter a battery whose cycle life is even smaller than early_cycle_threhold
                # We should not include the eol cycle data
                break

            tmp_attn_mask = np.zeros(self.early_cycle_threshold)
            tmp_attn_mask[:i] = 1  # set 1 not to mask

            if self.eval_cycle_max is not None and self.eval_cycle_min is not None:
                if i <= self.eval_cycle_max and i >= self.eval_cycle_min:
                    # Only keep the val and test samples that satisfy the eval_cycle
                    pass
                else:
                    continue

            # tmp_prompt = basic_prompt
            labels.append(eol if eol is not None else np.nan)
            charge_discharge_curves.append(early_charge_discharge_curves_data)
            total_cj_aug_charge_discharge_curves.append(early_cj_aug_charge_discharge_curves)
            attn_masks.append(tmp_attn_mask)

        return charge_discharge_curves, attn_masks, labels, eol, total_cj_aug_charge_discharge_curves


class BatteryLifeDataset(Dataset):
    def __init__(self,total_charge_discharge_curves, total_curve_attn_masks, total_labels, class_labels,
                 total_dataset_ids, total_cj_aug_charge_discharge_curves, total_seen_unseen_IDs,scaled_life_classes,weights,
                 label_scaler, life_class_scaler, total_filenames):
        self.total_charge_discharge_curves = total_charge_discharge_curves
        self.total_curve_attn_masks = total_curve_attn_masks
        self.total_labels = total_labels
        self.class_labels = class_labels
        self.total_dataset_ids = total_dataset_ids
        self.total_cj_aug_charge_discharge_curves = total_cj_aug_charge_discharge_curves
        self.total_seen_unseen_IDs = total_seen_unseen_IDs
        self.scaled_life_classes = scaled_life_classes
        self.weights = weights
        self.total_filenames = total_filenames
        self.label_scaler = label_scaler
        self.life_class_scaler = life_class_scaler

    def __getitem__(self, index):
        sample = {
            'cycle_curve_data': torch.Tensor(self.total_charge_discharge_curves[index]),
            'curve_attn_mask': torch.Tensor(self.total_curve_attn_masks[index]),
            'labels': self.total_labels[index],
            'life_class': self.class_labels[index],
            'scaled_life_class': self.scaled_life_classes[index],
            'weight': self.weights[index],
            'dataset_id': self.total_dataset_ids[index],
            'cj_cycle_curve_data': self.total_cj_aug_charge_discharge_curves[index],
            'seen_unseen_id': self.total_seen_unseen_IDs[index],
            'file_name':self.total_filenames[index]
        }
        return sample

    def return_label_scaler(self):
        return self.label_scaler

    def return_life_class_scaler(self):
        return self.life_class_scaler

    def __len__(self):
        return len(self.total_labels)

datasetName2ids = {
    'CALCE':0,
    'HNEI':1,
    'HUST':2,
    'MATR':3,
    'RWTH':4,
    'SNL':5,
    'MICH':6,
    'MICH_EXP':7,
    'Tongji1':8,
    'Stanford':9,
    'ISU-ILCC':11,
    'XJTU':12,
    'ZN-coin':13,
    'UL-PUR':14,
    'Tongji2':15,
    'Tongji3':16,
    'CALB':17,
    'ZN42':22,
    'ZN2024':23,
    'CALB42':24,
    'CALB2024':25,
    'NA-ion':27,
    'NA-ion42':28,
    'NA-ion2024':29,
    #新增
    'SDU':30,
    'Stanford_2':31,
    'SUNV2':32
}
def batteryLife_collate_fn_baseline(samples):
    cycle_curve_data = torch.stack([i['cycle_curve_data'] for i in samples])
    curve_attn_mask = torch.stack([i['curve_attn_mask'] for i in samples])

    def stack_values(key):
        return torch.as_tensor(np.asarray([i[key] for i in samples], dtype=np.float32))

    life_class = stack_values('life_class')
    labels = stack_values('labels')
    scaled_life_class = stack_values('scaled_life_class')
    # 每条样本一个权重，与逐样本回归 loss 的 [B, 1] 形状对齐。
    weights = stack_values('weight').reshape(-1, 1)
    seen_unseen_ids = stack_values('seen_unseen_id')
    file_names = [sample['file_name'] for sample in samples]

    cycle_curve_data.masked_fill_(curve_attn_mask.eq(0).unsqueeze(-1).unsqueeze(-1), 0)
    return cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights, seen_unseen_ids, file_names
