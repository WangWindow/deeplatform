"""原生 V2.6 曲线。每块电池只有一个前 100 圈样本，数据来自 BatteryLife_Processed。"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

from denseweight import DenseWeight
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from components.datafactory.BatteryLifeDataset import BatteryLifeDataSplit
from core.register.registryhub import R


RAW_ROOT = Path("/data/BatteryLife_Processed")
GRID = np.linspace(0., 1., 128)
CHANNELS = ("V", "I", "Q", "rV", "rI", "rQ")
OBSERVATION_VERSION = "raw_capacity_v1"
FEATURE_VERSION = "xq_v26_reference_f32_v1"


def _key(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def _build_once(path):
    """并行实验只构建一份；读者只能看到完整的 numpy 文件。"""
    if path.is_file():
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            yield None
            return
        with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            yield tmp
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _read_observations(path, cycles):
    with path.open("rb") as stream:
        raw = pickle.load(stream)
    records = raw["cycle_data"][:cycles]
    if len(records) < cycles:
        return np.empty((0, 2, 3, len(GRID)), dtype=np.float32)
    if path.name.startswith("RWTH"):
        nominal = 1.85
    elif path.name.startswith("SNL_18650_NCA_25C_20-80"):
        nominal = 3.2
    else:
        nominal = float(raw["nominal_capacity_in_Ah"])
    del raw
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError(f"{path}: invalid nominal capacity {nominal}")
    out = np.full((cycles, 2, 3, len(GRID)), np.nan, dtype=np.float32)
    for t, record in enumerate(records):
        voltage = np.asarray(record["voltage_in_V"], dtype=np.float64)
        current = np.asarray(record["current_in_A"], dtype=np.float64)
        for h, (sign, field) in enumerate(((1, "charge_capacity_in_Ah"), (-1, "discharge_capacity_in_Ah"))):
            q = np.asarray(record[field], dtype=np.float64)
            if voltage.ndim != 1 or not (voltage.shape == current.shape == q.shape):
                raise ValueError(f"{path.name}, cycle {t + 1}: incompatible V/I/Q shapes")
            keep = (np.isfinite(voltage) & np.isfinite(current) & np.isfinite(q)
                    & (sign * current > .01 * nominal) & (q >= 0))
            unique, group, counts = np.unique(q[keep], return_inverse=True, return_counts=True)
            if unique.size < 2 or unique[-1] - unique[0] <= 1e-8:
                continue
            progress = (unique - unique[0]) / (unique[-1] - unique[0])
            signals = (voltage[keep] / 5., np.log(np.abs(current[keep]) / nominal), q[keep] / nominal)
            for channel, signal in enumerate(signals):
                means = np.bincount(group, weights=signal) / counts
                out[t, h, channel] = np.interp(GRID, progress, means)
    return out


def _absolute_and_delta(path):
    observations = np.load(path, allow_pickle=False)
    # 每个半圈或者覆盖全部 128 点，或者整段缺失。第 6–10 圈按有效半圈取均值。
    refs = observations[5:10]
    counts = np.isfinite(refs[:, :, :1, :1]).sum(axis=0)
    # V2.6 在 float32 观测上求参考圈均值，转换至 float64 后求差和拟合标度。
    reference = np.nansum(refs, axis=0) / np.maximum(counts, 1).astype(np.float32)
    values = observations.astype(np.float64)
    values[:, counts[:, 0, 0] == 0] = np.nan
    return values, values - reference


def _fit_curve_stats(observations):
    count = np.zeros((2, 1, 1), dtype=np.int64)
    total = np.zeros((2, 3, 1), dtype=np.float64)
    squared, drift = np.zeros_like(total), np.zeros_like(total)
    for path in observations:
        values, delta = _absolute_and_delta(path)
        count += np.isfinite(values[:, :, :1, :1]).sum(axis=0) * len(GRID)
        total += np.nansum(values, axis=(0, 3))[..., None]
        squared += np.nansum(values ** 2, axis=(0, 3))[..., None]
        drift += np.nansum(delta ** 2, axis=(0, 3))[..., None]
    if not np.all(count):
        raise ValueError("训练集没有足够的有效充放电参考圈，无法拟合输入标度")
    mean = total / count
    std = np.maximum(np.sqrt(np.maximum(squared / count - mean ** 2, 0)), 1e-4)
    delta_scale = np.maximum(np.sqrt(drift / count), 1e-5)
    return np.stack((mean, std, delta_scale))


def _feature_bank(path, observations, cycles, stats):
    with _build_once(path) as tmp:
        if tmp is not None:
            bank = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                             shape=(len(observations), cycles, 2, 6, len(GRID)))
            mean, std, delta_scale = stats
            for i, obs in enumerate(observations):
                values, delta = _absolute_and_delta(obs)
                bank[i, :, :, :3] = np.nan_to_num(((values - mean) / std).clip(-8, 8))
                bank[i, :, :, 3:] = np.nan_to_num(np.arcsinh(delta / delta_scale).clip(-8, 8))
            bank.flush()
            del bank


class _XQCells(Dataset):
    def __init__(self, bank_path, files, targets, classes, weights, seen, cycles, label_scaler, life_class_scaler):
        self.bank_path = bank_path
        self._bank = None
        self.files = files
        self.labels = label_scaler.transform(targets).astype(np.float32)
        self.classes = np.asarray(classes, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
        self.seen = np.asarray(seen, dtype=np.float32)
        self.mask = torch.ones(cycles)
        self.label_scaler = label_scaler
        self.life_class_scaler = life_class_scaler

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        if self._bank is None:
            # Private mmap: zero-copy tensor slices are writable without changing the cache.
            self._bank = np.load(self.bank_path, mmap_mode="c", allow_pickle=False)
        return (torch.from_numpy(self._bank[index]), self.mask, self.labels[index], self.classes[index],
                np.float32(self.classes[index] - 1), self.weights[index], self.seen[index], self.files[index])

    def return_label_scaler(self):
        return self.label_scaler

    def return_life_class_scaler(self):
        return self.life_class_scaler


def _merge_json(directory, skip=None):
    files = sorted(p for p in directory.glob("*.json") if p.name != skip)
    if not files:
        raise FileNotFoundError(f"No metadata JSONs in {directory}")
    result = {}
    for path in files:
        result.update(json.loads(path.read_text(encoding="utf-8")))
    return result


@R.dataFactory.register("BatteryLifeXQDateset")
class BatteryLifeXQDateset:
    """平台 split / EOL 标签，原始容量轴，train-only 标度，训练验证测试均为每块电池一个样本。"""
    channels = CHANNELS

    def __init__(self, dataset, batch_size=16, num_workers=0, early_cycle_threshold=100,
                 root_path="datasets/batteryLife", cache_dir="/data/BatteryLife_Cache/deeplatform_xq",
                 weighted_loss=False, log_eol=False, split_dir=None, raw_root=None):
        if early_cycle_threshold < 6 or batch_size < 1 or num_workers < 0:
            raise ValueError("At least six cycles, a positive batch size and nonnegative num_workers are required")
        self.early_cycle_threshold = early_cycle_threshold
        self.batch_size, self.workers, self.weighted_loss = batch_size, num_workers, weighted_loss
        self.log_eol = log_eol
        self.cache = Path(cache_dir).resolve() / OBSERVATION_VERSION
        self.splits = BatteryLifeDataSplit(split_dir).split_record[dataset]
        # 原始数据默认取平台约定的目录，也可以由配置指定
        self.raw_root = RAW_ROOT if raw_root is None else Path(raw_root)
        root = Path(root_path)
        self.labels = _merge_json(root / "Life labels")
        self.seen = _merge_json(root / "seen_unseen_labels", skip="all_seen_unseen_labels.json")
        self.classes = json.loads(Path(__file__).with_name("life_classes.json").read_text())
        self.paths = {}
        # 与平台平铺链接的重名规则一致：取较新原始文件，直接从原始目录打开。
        wanted = set().union(*self.splits.values())
        for path in self.raw_root.glob("*/*.pkl"):
            if path.name in wanted:
                previous = self.paths.get(path.name)
                if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
                    self.paths[path.name] = path

    def _split_observations(self, flag):
        files, labels, observations = [], [], []
        for name in tqdm(self.splits[flag], desc=f"XQ {flag} batteries", mininterval=10):
            label_key = name.replace("--", "-#") if name.startswith("Tongji") else name
            eol = self.labels.get(label_key)
            if eol is None or not np.isfinite(eol) or eol <= self.early_cycle_threshold:
                continue
            source = self.paths.get(name)
            if source is None:
                raise FileNotFoundError(f"Missing {name} in {self.raw_root}")
            stat = source.stat()
            key = _key([str(source), stat.st_size, stat.st_mtime_ns, self.early_cycle_threshold])
            obs = self.cache / "observations" / (key + ".npy")
            with _build_once(obs) as tmp:
                if tmp is not None:
                    np.save(tmp, _read_observations(source, self.early_cycle_threshold), allow_pickle=False)
            if np.load(obs, mmap_mode="r", allow_pickle=False).shape[0] == self.early_cycle_threshold:
                files.append(name)
                labels.append(eol)
                observations.append(obs)
        if not files:
            raise ValueError(f"{flag}: no eligible batteries with {self.early_cycle_threshold} cycles")
        return files, labels, observations

    def get_dataset_loader(self, flag, label_scaler=None, life_class_scaler=None):
        files, labels, obs = self._split_observations(flag)
        split_key = _key([FEATURE_VERSION, [p.stem for p in obs]])
        train = flag == "train"
        classes = [next(int(k) for k, (low, high) in self.classes.items() if low <= y < high) for y in labels]
        targets = np.asarray(labels, dtype=np.float64)[:, None]
        if self.log_eol:
            targets = np.log(targets)
        if train and label_scaler is None:
            label_scaler = StandardScaler().fit(targets)
            label_scaler.xq_log_eol_ = self.log_eol
            if self.log_eol:
                # 原生 V2.6 对 log(EOL) 的训练集标准差设 0.05 下限。
                label_scaler.scale_ = np.maximum(np.sqrt(label_scaler.var_), 0.05)
            life_class_scaler = StandardScaler().fit(np.asarray(classes)[:, None])
            path = self.cache / "scalers" / (split_key + ".npy")
            with _build_once(path) as tmp:
                if tmp is not None:
                    np.save(tmp, _fit_curve_stats(obs), allow_pickle=False)
            # BatteryLifeRun persists this object; BatteryLifeEvaluate supplies it on test-only runs.
            label_scaler.xq_curve_stats_ = np.load(path, allow_pickle=False)
            label_scaler.xq_curve_format_ = FEATURE_VERSION
        if getattr(label_scaler, "xq_curve_format_", None) != FEATURE_VERSION or life_class_scaler is None:
            raise ValueError("Validation/test require the label and curve scalers from BatteryLifeXQDateset training")
        if getattr(label_scaler, "xq_log_eol_", False) != self.log_eol:
            raise ValueError("The configured log_eol setting differs from the training checkpoint")
        stats = label_scaler.xq_curve_stats_
        key = _key([split_key, stats.tolist()])
        bank = self.cache / "features" / (key + ".npy")
        _feature_bank(bank, obs, self.early_cycle_threshold, stats)
        weights = np.ones(len(files), dtype=np.float32)
        if train and self.weighted_loss and len(set(labels)) > 1:
            density = DenseWeight(alpha=1.)
            density.fit(np.asarray(labels))
            weights = [float(density(y)[0]) for y in labels]
        seen = [1] * len(files)
        if flag == "test":
            seen = [{"seen": 1, "unseen": 0}[self.seen[name]] for name in files]
        cells = _XQCells(bank, files, targets, classes, weights, seen, self.early_cycle_threshold,
                         label_scaler, life_class_scaler)
        # With one row per cell, smaller datasets can have fewer training cells than a batch.
        loader = DataLoader(cells, batch_size=self.batch_size, shuffle=train, drop_last=False,
                            num_workers=self.workers, persistent_workers=self.workers > 0)
        return cells, loader
