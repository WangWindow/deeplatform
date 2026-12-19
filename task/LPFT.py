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
from core.experiment.scalers import save_scalers
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from safetensors.torch import load_file


@R.task.register
class LPFT(Task):
    def __init__(self, context, hook_manager, lp_epochs=10, ft_epochs=100):
        super().__init__(context, hook_manager)
        self.lp_epochs = lp_epochs
        self.ft_epochs = ft_epochs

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
        print("Loading training samples......")
        train_data, train_loader = datafactory.get_dataset_loader('train')
        label_scaler = train_data.return_label_scaler()
        life_class_scaler = train_data.return_life_class_scaler()
        print("Loading vali samples......")
        vali_data, vali_loader = datafactory.get_dataset_loader('val', label_scaler = label_scaler, life_class_scaler = life_class_scaler)
        print("Loading test samples......")
        test_data, test_loader = datafactory.get_dataset_loader('test', label_scaler = label_scaler, life_class_scaler = life_class_scaler)
        save_scalers(self.checkpoint_path, label_scaler, life_class_scaler)

        #LP 阶段
        model_optim = context.optimizer_LP.build()
        scheduler = context.scheduler_LP.build(model_optim, len(train_loader))
        compute_loss = context.loss
        early_stop = context.early_stop_LP
        train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
            train_loader, vali_loader, test_loader, model, model_optim, scheduler)

        accelerator.print(f'LP Training started on {accelerator.device}: ' f'{len(train_data)} train, {len(vali_data)} validation, {len(test_data)} test samples')
        hooks.emit('before_train', context)
        for epoch in range(self.lp_epochs):
            hooks.emit('before_epoch', context, epoch)
            total_loss = 0
            model.train()
            for i, (cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights,
                    seen_unseen_ids, file_names) in enumerate(train_loader):
                hooks.emit('before_iter', context, i, (cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights,
                    seen_unseen_ids, file_names))
                with accelerator.accumulate(model):
                    model_optim.zero_grad()
                    cycle_curve_data = cycle_curve_data.float().to(accelerator.device)
                    curve_attn_mask = curve_attn_mask.float().to(accelerator.device) # [B, L]
                    labels = labels.float().to(accelerator.device)
                    outputs = model(cycle_curve_data, curve_attn_mask)
                    loss = compute_loss(outputs, labels)
                    loss = torch.mean(loss * weights)
                    total_loss += loss.detach().float()
                    accelerator.backward(loss)
                    model_optim.step()
                    scheduler.step()
                hooks.emit('after_iter', context, i, loss)
            hooks.emit('after_epoch_train', context, model)
            train_result = {'loss': float(total_loss / len(train_loader))}
            vali_result = context.validate.validate(accelerator, model, vali_data, vali_loader, compute_seen_unseen=False)
            test_result, test_predictions = context.validate.validate(
                accelerator, model, test_data, test_loader,
                compute_seen_unseen=True, return_predictions=True,
            )
            self.log_epoch_result(accelerator, epoch + 1, train_result, vali_result, test_result, stage = 'LP')
            early_stop.check(vali_result, epoch + 1)
            if early_stop.is_best:
                self.LP_weight_path = self.save_checkpoint(model, self.checkpoint_path, accelerator)
                self.save_best_result(accelerator, epoch + 1, train_result, vali_result,
                                      test_result, test_predictions, stage = 'LP')
            hooks.emit('epoch_over', context, train_result, vali_result, test_result)

        #FT阶段
        model.load_state_dict(load_file(str(self.LP_weight_path), device="cpu"), strict=True)
        model_optim = context.optimizer_FT.build()
        scheduler = context.scheduler_FT.build(model_optim, len(train_loader))
        compute_loss = context.loss
        early_stop = context.early_stop_FT
        train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
            train_loader, vali_loader, test_loader, model, model_optim, scheduler)

        accelerator.print(f'FT Training started on {accelerator.device}: ' f'{len(train_data)} train, {len(vali_data)} validation, {len(test_data)} test samples')
        hooks.emit('before_train', context)
        for epoch in range(self.ft_epochs):
            hooks.emit('before_epoch', context, epoch)
            total_loss = 0
            model.train()
            for i, (cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights,
                    seen_unseen_ids, file_names) in enumerate(train_loader):
                hooks.emit('before_iter', context, i, (cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights,
                    seen_unseen_ids, file_names))
                with accelerator.accumulate(model):
                    model_optim.zero_grad()
                    cycle_curve_data = cycle_curve_data.float().to(accelerator.device)
                    curve_attn_mask = curve_attn_mask.float().to(accelerator.device) # [B, L]
                    labels = labels.float().to(accelerator.device)
                    outputs = model(cycle_curve_data, curve_attn_mask)
                    loss = compute_loss(outputs, labels)
                    loss = torch.mean(loss * weights)
                    total_loss += loss.detach().float()
                    accelerator.backward(loss)
                    model_optim.step()
                    scheduler.step()
                hooks.emit('after_iter', context, i, loss)
            hooks.emit('after_epoch_train', context, model)
            train_result = {'loss': float(total_loss / len(train_loader))}
            vali_result = context.validate.validate(accelerator, model, vali_data, vali_loader, compute_seen_unseen=False)
            test_result, test_predictions = context.validate.validate(
                accelerator, model, test_data, test_loader,
                compute_seen_unseen=True, return_predictions=True,
            )
            self.log_epoch_result(accelerator, epoch + 1, train_result, vali_result, test_result, stage = 'FT')
            early_stop.check(vali_result, epoch + 1)
            if early_stop.is_best:
                self.save_checkpoint(model, self.checkpoint_path, accelerator)
                self.save_best_result(accelerator, epoch + 1, train_result, vali_result,
                                      test_result, test_predictions, stage = 'FT')
            hooks.emit('epoch_over', context, train_result, vali_result, test_result)
            if early_stop.should_stop:
                accelerator.print("Early stopping")
                accelerator.set_trigger()
            if accelerator.check_trigger():
                break

        if getattr(context, "save_stopping_checkpoint", False):
            self.save_checkpoint(model, self.checkpoint_path, accelerator)
            self.save_best_result(accelerator, epoch + 1, train_result, vali_result,test_result, test_predictions, stage = 'FT')
        hooks.emit('after_train', context)

    def save_checkpoint(self, model, checkpoint_path, accelerator = None):
        if accelerator is not None:
            accelerator.save_model(model, checkpoint_path)
            accelerator.print(f'The checkpoint is saved in {checkpoint_path}!')
            return checkpoint_path + '/model.safetensors'
        else:
            torch.save(model.state_dict(), checkpoint_path + '/model.pth')
            return checkpoint_path + '/model.pth'

    def log_epoch_result(self, accelerator, epoch, train_result, vali_result, test_result, stage = 'train'):
        accelerator.print(f"epoch:{epoch}\ntrain_result:{train_result}\nvali_result: {vali_result}\ntest_result: {test_result}")
        if accelerator.is_main_process:
            record = {'stage': stage, 'epoch': epoch, 'train': train_result, 'validation': vali_result, 'test': test_result}
            with open(f'{self.path}/metrics.jsonl', 'a', encoding='utf-8') as fp:
                fp.write(json.dumps(record, default=float, ensure_ascii=False) + '\n')

    def save_best_result(self, accelerator, epoch, train_result, vali_result, test_result, test_predictions, stage = 'train'):
        if not accelerator.is_main_process:
            return
        record = {'stage': stage, 'epoch': epoch, 'train': train_result, 'validation': vali_result,
                  'test': test_result,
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



