"""保存一次实验的标签标度，供训练类任务写入 checkpoint 目录。"""

import json
from pathlib import Path

import joblib
import numpy as np


def scaler_values(scaler):
    """返回 StandardScaler 的均值、缩放和方差；log(EOL) 训练时另带 log_eol 标记。"""
    values = {
        'mean': np.asarray(scaler.mean_).tolist(),
        'scale': np.asarray(scaler.scale_).tolist(),
        'var': np.asarray(scaler.var_).tolist(),
    }
    log_eol = getattr(scaler, 'xq_log_eol_', None)
    if log_eol is not None:
        values['log_eol'] = bool(log_eol)
    return values


def save_scalers(checkpoint_path, label_scaler, life_class_scaler):
    """保存 joblib 对象，并另存一份只含数值的 scalers.json。

    评估任务继续读取 joblib 对象；外部工具只读取 JSON，不必执行 pickle。
    """
    joblib.dump(label_scaler, f'{checkpoint_path}/label_scaler')
    joblib.dump(life_class_scaler, f'{checkpoint_path}/life_class_scaler')
    values = {
        'label': scaler_values(label_scaler),
        'life_class': scaler_values(life_class_scaler),
    }
    (Path(checkpoint_path) / 'scalers.json').write_text(
        json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8'
    )
