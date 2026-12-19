'''
Author: CornfieldStar cornfield_star@outlook.com
Date: 2026-12-04 10:12:46
LastEditors: CornfieldStar cornfield_star@outlook.com
LastEditTime: 2026-12-04 10:37:24
FilePath: /hai/workspace/deeplatform/task/evaluate.py
Description: 这是默认配置，请设置 fileheader.customMade。
'''
from core.register.registryhub import R
from core.task.Task import Task
import argparse
import torch
import accelerate
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate import DistributedDataParallelKwargs
from torch import nn, optim
from torch.optim import lr_scheduler
import evaluate
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import time
import json
import random
import numpy as np
import os
from pathlib import Path
import math
import json
import datetime
import joblib
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from safetensors.torch import load_file


@R.task.register
class BatteryLifeEvaluate(Task):
    def __init__(self, context, hook_manager):
        super().__init__(context, hook_manager)


    def run(self):
        context = self.context
        hooks = self.hooks
        accelerator = context.accelerator
        device = torch.device(context.device)

        model = context.model
        weights_path = Path(context.pretrain_path) / "model.safetensors"
        model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        model.to(device)

        datafactory = context.datafactory
        label_scaler = joblib.load(weights_path.parent / "label_scaler")
        life_class_scaler = joblib.load(weights_path.parent / "life_class_scaler")
        std, mean_value = np.sqrt(label_scaler.var_[-1]), label_scaler.mean_[-1]
        print("Loading test samples......")
        test_data, test_loader = datafactory.get_dataset_loader('test', label_scaler = label_scaler, life_class_scaler = life_class_scaler)

        test_loader, model = accelerator.prepare(test_loader, model)

        accelerator.print(f'Evaluate started on {accelerator.device}: ' f'{len(test_data)} test samples')

        test_result, test_predictions = context.validate.validate(
            accelerator, model, test_data, test_loader,
            compute_seen_unseen=True, return_predictions=True,
        )

        self.save_best_result(accelerator, test_result, test_predictions)


    def save_best_result(self, accelerator, test_result, test_predictions):
        if not accelerator.is_main_process:
            return
        record = {'test': test_result,
                  'test_predictions_aggregation': 'mean_by_battery',
                  'test_predictions': self.average_battery_predictions(test_predictions)}
        target = Path(self.path) / 'best_result.json'
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record, default=float, ensure_ascii=False,
                                        allow_nan=False, indent=2), encoding='utf-8')
        temporary.replace(target)
        accelerator.print(f'Best epoch results saved in {target}')

    @staticmethod
    def average_battery_predictions(predictions):
        """按文件名对不同观测窗口的预测等权取平均，真实寿命沿用该电池的标签。"""
        batteries = {}
        for prediction in predictions:
            name = prediction['file_name']
            target = prediction['target']
            battery = batteries.setdefault(name, {'target': target, 'predictions': []})
            # 没有真值的电芯没有可核对的标签
            if battery['target'] is None:
                battery['target'] = target
            if target is not None and not math.isclose(battery['target'], target, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f'电池 {name!r} 的真实寿命不一致，无法合并预测')
            battery['predictions'].append(float(prediction['prediction']))
        return [
            {'file_name': name,
             'prediction': math.fsum(battery['predictions']) / len(battery['predictions']),
             'target': battery['target']}
            for name, battery in batteries.items()
        ]



