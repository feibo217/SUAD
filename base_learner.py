"""
Base Learner Module
基学习器：负责模型的训练、验证和测试
"""

import os
import csv
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from typing import Tuple, Optional

from utils import (
    get_logger, test, train, save_val_result, save_val_result_regression,
    get_base_val_result_dir,
)


class BaselearnerTrainer:
    """基学习器训练器"""
    
    def __init__(self, args, model, device, logger, nr_loss=None):
        self.args = args
        self.model = model
        self.device = device
        self.logger = logger
        self.nr_loss = nr_loss
        self.best_model = None
        self.best_epoch = 0
        self.model_task = '_regression' if args.predict_task == 'regression' else ''
        
    def _init_optimizer(self, model):
        """初始化优化器"""
        weight_p, bias_p = [], []
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        for name, p in model.named_parameters():
            if 'bias' in name:
                bias_p += [p]
            else:
                weight_p += [p]
        
        optimizer = optim.AdamW(
            [{'params': weight_p, 'weight_decay': self.args.weight_decay}, 
             {'params': bias_p, 'weight_decay': 0}], 
            lr=self.args.Learning_rate
        )
        
        scheduler = optim.lr_scheduler.CyclicLR(
            optimizer, 
            base_lr=self.args.Learning_rate, 
            max_lr=self.args.Learning_rate*5, 
            cycle_momentum=False,
            step_size_up=100  # 可根据实际调整
        )
        
        return optimizer, scheduler, weight_p, bias_p
    
    def train_source_model(self, train_loader, val_loader, save_path: str) -> Tuple[nn.Module, float]:
        """
        训练源域模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            save_path: 模型保存路径
            
        Returns:
            best_model: 最佳模型
            best_metric: 最佳指标
        """
        optimizer, scheduler, weight_p, bias_p = self._init_optimizer(self.model)
        
        # 初始化结果保存
        best_val_auc, best_mse = 0.0, float('inf')
        if getattr(self.args.AL, 'AL_TASK', False):
            val_result_savepath = get_base_val_result_dir(self.args, self.model_task)
        else:
            val_result_savepath = os.path.join(
                'result', str(self.args.DATA.source_data_name), 'source',
                f'{getattr(self.args, "method", "default")}_{self.args.run_times}'
            )
        os.makedirs(val_result_savepath, exist_ok=True)
        
        # 初始化CSV
        with open(os.path.join(val_result_savepath, 'val_results.csv'), mode='w', newline='') as f:
            writer = csv.writer(f)
            if self.args.predict_task == 'Classification':
                writer.writerow(["epoch", "train_loss", "HSIC_loss", "val_loss", 
                               "valid_AUC", "valid_PRC", "valid_Accuracy", "valid_Precision", 
                               "valid_Sensitivity", "valid_Specificity", "valid_F1", "valid_Recall"])
            else:
                writer.writerow(["epoch", "train_loss", "HSIC_loss", "val_loss", 
                               "valid_mse", "valid_rmse", "valid_mae", "valid_r2", 
                               "valid_pearsonr_rho", "valid_pearsonr_pval", 
                               "valid_spearmanr_rho", "valid_spearmanr_pval"])
        
        # 训练循环
        for epoch in range(1, self.args.Epoch + 1):
            train_loss, hsic_loss = train(
                self.args, self.model, self.device, train_loader, val_loader, 
                optimizer, epoch, self.logger, scheduler=scheduler
            )
            
            if self.args.predict_task == 'Classification':
                valid_Y, valid_P, valid_loss, valid_Accuracy, valid_Precision, valid_Recall, \
                valid_AUC, valid_PRC, valid_Sensitivity, valid_Specificity, valid_F1 = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                
                save_val_result(self.args, val_result_savepath, len(str(self.args.Epoch)), 
                              epoch, self.logger, train_loss, hsic_loss, valid_loss, 
                              valid_AUC, valid_PRC, valid_Accuracy, valid_Precision, 
                              valid_Sensitivity, valid_Specificity, valid_F1, valid_Recall)
                
                if valid_AUC > best_val_auc:
                    best_val_auc = valid_AUC
                    best_mse = valid_loss
                    self.best_epoch = epoch
                    self.best_model = copy.deepcopy(self.model)
                    torch.save(self.best_model.state_dict(), save_path)
            else:
                valid_Y, valid_P, valid_loss, valid_mse, valid_rmse, valid_mae, valid_r2, \
                valid_pearsonr_rho, valid_pearsonr_pval, valid_spearmanr_rho, valid_spearmanr_pval = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                
                save_val_result_regression(self.args, val_result_savepath, len(str(self.args.Epoch)), 
                                         epoch, self.logger, train_loss, hsic_loss, valid_loss, 
                                         valid_mse, valid_rmse, valid_mae, valid_r2, 
                                         valid_pearsonr_rho, valid_pearsonr_pval, 
                                         valid_spearmanr_rho, valid_spearmanr_pval)
                
                if valid_mse < best_mse:
                    best_mse = valid_mse
                    self.best_epoch = epoch
                    self.best_model = copy.deepcopy(self.model)
                    torch.save(self.best_model.state_dict(), save_path)
        
        self.logger.info(f'最佳模型轮数: {self.best_epoch}')
        return self.best_model, best_mse if self.args.predict_task == 'regression' else best_val_auc
    
    def load_model(self, model_path: str):
        """加载预训练模型"""
        if os.path.exists(model_path):
            self.logger.info(f'加载模型: {model_path}')
            self.model.load_state_dict(torch.load(model_path, map_location=self.device), strict=True)
            return self.model
        else:
            self.logger.warning(f'模型不存在: {model_path}')
            return None
