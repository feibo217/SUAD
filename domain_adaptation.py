"""
Domain Adaptation Module
域适应：处理源域到目标域的迁移
"""

import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from typing import Tuple, Optional

import torch.nn.functional as F
from utils import test, fit_youden_threshold, save_val_result, save_val_result_regression


def adapt_bn(args, model, train_loader, device):
    """
    使用目标域数据适配BN统计量，不更新参数
    
    Args:
        args: 配置参数
        model: 模型
        train_loader: 目标域训练数据加载器
        device: 设备
        
    Returns:
        model: 适配后的模型
    """
    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False
    
    # 只让BN层处于train模式
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.train()
    
    # 用目标域数据跑一遍forward
    with torch.no_grad():
        for train_data in tqdm(train_loader):
            _, _, _, _ = model(args, train_data, device)
    
    # 恢复参数可训练状态
    for param in model.parameters():
        param.requires_grad = True
    
    return model


def mmd_loss(source_features: torch.Tensor, target_features: torch.Tensor, 
            kernel_mul: float = 2.0, kernel_num: int = 5, 
            fix_sigma: Optional[float] = None) -> torch.Tensor:
    """
    计算最大均值差异 (MMD) 损失
    
    Args:
        source_features: 源域特征
        target_features: 目标域特征
        kernel_mul: 核函数倍数
        kernel_num: 核函数数量
        fix_sigma: 固定的sigma值
        
    Returns:
        mmd_loss: MMD损失
    """
    source_batch_size = int(source_features.size()[0])
    target_batch_size = int(target_features.size()[0])
    
    # 处理不同的批大小
    min_batch_size = min(source_batch_size, target_batch_size)
    source_features = source_features[:min_batch_size]
    target_features = target_features[:min_batch_size]
    
    kernels = _gaussian_kernel(source_features, target_features, 
                              kernel_mul=kernel_mul, kernel_num=kernel_num, 
                              fix_sigma=fix_sigma)
    
    XX = kernels[:min_batch_size, :min_batch_size]
    YY = kernels[min_batch_size:, min_batch_size:]
    XY = kernels[:min_batch_size, min_batch_size:]
    YX = kernels[min_batch_size:, :min_batch_size]
    
    loss = torch.mean(XX + YY - XY - YX)
    return loss


def _gaussian_kernel(source: torch.Tensor, target: torch.Tensor, 
                    kernel_mul: float = 2.0, kernel_num: int = 5, 
                    fix_sigma: Optional[float] = None) -> torch.Tensor:
    """计算高斯核矩阵"""
    n_samples = int(source.size()[0]) + int(target.size()[0])
    total = torch.cat([source, target], dim=0)
    
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    
    l2_distance = ((total0 - total1) ** 2).sum(2)
    
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(l2_distance) / (n_samples ** 2 - n_samples)
    
    kernel_val = [torch.exp(-l2_distance / (bandwidth * (kernel_mul ** (i - kernel_num // 2)))) 
                  for i in range(kernel_num)]
    
    return sum(kernel_val) / len(kernel_val)


class DATrainer:
    """域适应训练器"""
    
    def __init__(self, args, model, device, logger):
        self.args = args
        self.model = model
        self.device = device
        self.logger = logger
    
    def train_mmd(self, source_loader, target_loader, val_loader, test_loader, 
                  save_path: str) -> nn.Module:
        """
        使用MMD进行域适应训练
        
        Args:
            source_loader: 源域训练数据加载器
            target_loader: 目标域训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            save_path: 模型保存路径
            
        Returns:
            model: 适应后的模型
        """
        self.logger.info('开始MMD域适应训练')
        
        # 初始化优化器
        optimizer = optim.AdamW(self.model.parameters(), lr=self.args.Learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max' if self.args.predict_task == 'Classification' else 'min',
            factor=0.8, patience=5, verbose=True
        )
        
        # 初始化结果保存
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        result_path = os.path.dirname(save_path)
        
        best_metric = -np.inf if self.args.predict_task == 'Classification' else np.inf
        best_model_state = None
        
        # 训练循环
        for epoch in range(1, self.args.DA.MMD_Epoch + 1):
            self.model.train()
            epoch_loss = 0.0
            
            # 创建数据迭代器
            source_iter = iter(source_loader)
            target_iter = iter(target_loader)
            
            num_batches = 0
            while True:
                try:
                    source_data = next(source_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    source_data = next(source_iter)
                
                try:
                    target_data = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    target_data = next(target_iter)
                
                # 前向传播
                source_features, source_pred, _, _ = self.model(self.args, source_data, self.device)
                target_features, target_pred, _, _ = self.model(self.args, target_data, self.device)
                
                # 计算任务损失
                source_label = source_data['label'].squeeze().to(self.device)
                if self.args.predict_task == 'Classification':
                    task_loss = nn.CrossEntropyLoss()(source_pred, source_label)
                else:
                    task_loss = nn.MSELoss()(source_pred[:, 1], source_label)
                
                # 计算MMD损失
                mmd = mmd_loss(source_features, target_features, 
                             fix_sigma=self.args.DA.lambda_mmd)
                
                # 总损失
                total_loss = task_loss + self.args.DA.lambda_mmd * mmd
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                epoch_loss += total_loss.item()
                num_batches += 1
                
                if num_batches >= min(len(source_loader), len(target_loader)):
                    break
            
            epoch_loss /= num_batches
            
            # 验证
            self.model.eval()
            if self.args.predict_task == 'Classification':
                _, _, _, val_Accuracy, val_Precision, val_Recall, val_AUC, val_PRC, \
                val_Sensitivity, val_Specificity, val_F1 = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                current_metric = val_AUC
                val_threshold = fit_youden_threshold(
                    self.args, self.model, self.device, val_loader
                )
                _, _, _, test_Accuracy, test_Precision, test_Recall, test_AUC, test_PRC, \
                test_Sensitivity, test_Specificity, test_F1 = \
                    test(
                        self.args, self.model, self.device, test_loader, split="test",
                        decision_threshold=val_threshold,
                    )
                
                self.logger.info(f'Epoch {epoch}/{self.args.DA.MMD_Epoch} - Loss: {epoch_loss:.4f}, '
                               f'Val AUC: {val_AUC:.4f}, Test AUC: {test_AUC:.4f}')
            else:
                _, _, _, val_mse, val_rmse, val_mae, val_r2, val_pearsonr_rho, val_pearsonr_pval, \
                val_spearmanr_rho, val_spearmanr_pval = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                current_metric = -val_mse
                
                _, _, _, test_mse, test_rmse, test_mae, test_r2, test_pearsonr_rho, test_pearsonr_pval, \
                test_spearmanr_rho, test_spearmanr_pval = \
                    test(self.args, self.model, self.device, test_loader, split="test")
                
                self.logger.info(f'Epoch {epoch}/{self.args.DA.MMD_Epoch} - Loss: {epoch_loss:.4f}, '
                               f'Val MSE: {val_mse:.4f}, Test MSE: {test_mse:.4f}')
            
            # 保存最佳模型
            if current_metric > best_metric:
                best_metric = current_metric
                best_model_state = self.model.state_dict().copy()
                torch.save(best_model_state, save_path)
                self.logger.info(f'保存最佳模型')
            
            scheduler.step(current_metric)
        
        # 加载最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        self.logger.info('MMD域适应训练完成')
        return self.model


class MMETrainer:
    """Minimax Entropy domain adaptation (Saito et al. ICCV 2019).

    Classifier maximises target-domain entropy while the feature extractor
    minimises it, encouraging discriminative yet domain-invariant features.
    """

    def __init__(self, args, model, device, logger, lambda_ent: float = 0.1):
        self.args = args
        self.model = model
        self.device = device
        self.logger = logger
        self.lambda_ent = lambda_ent

    def adapt(self, source_loader, target_loader, val_loader, test_loader,
              save_path: str, n_epochs: int = None) -> nn.Module:
        n_epochs = n_epochs or getattr(self.args.DA, 'MME_Epoch', 10)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        feat_params = [p for n, p in self.model.named_parameters() if 'out' not in n and 'fc3' not in n]
        cls_params = [p for n, p in self.model.named_parameters() if 'out' in n or 'fc3' in n]

        opt_feat = optim.Adam(feat_params, lr=self.args.DA.DA_lr)
        opt_cls = optim.Adam(cls_params, lr=self.args.DA.DA_lr)

        best_metric = -np.inf
        best_state = None

        for epoch in range(1, n_epochs + 1):
            self.model.train()
            src_iter = iter(source_loader)
            tgt_iter = iter(target_loader)
            n_batches = min(len(source_loader), len(target_loader))

            for _ in range(n_batches):
                try:
                    src_data = next(src_iter)
                except StopIteration:
                    src_iter = iter(source_loader)
                    src_data = next(src_iter)
                try:
                    tgt_data = next(tgt_iter)
                except StopIteration:
                    tgt_iter = iter(target_loader)
                    tgt_data = next(tgt_iter)

                # --- Step 1: update classifier to MAXIMISE target entropy ---
                src_feat, src_pred, _, _ = self.model(self.args, src_data, self.device)
                src_label = src_data['label'].squeeze().to(self.device)
                if self.args.predict_task == 'Classification':
                    cls_loss = nn.CrossEntropyLoss()(src_pred, src_label)
                else:
                    cls_loss = nn.MSELoss()(src_pred[:, 1], src_label)

                tgt_feat, tgt_pred, _, _ = self.model(self.args, tgt_data, self.device)
                tgt_prob = F.softmax(tgt_pred, dim=1)
                ent = -torch.mean(torch.sum(tgt_prob * torch.log(tgt_prob + 1e-8), dim=1))

                loss_cls = cls_loss - self.lambda_ent * ent
                opt_cls.zero_grad()
                loss_cls.backward()
                opt_cls.step()

                # --- Step 2: update feature extractor to MINIMISE target entropy ---
                tgt_feat, tgt_pred, _, _ = self.model(self.args, tgt_data, self.device)
                tgt_prob = F.softmax(tgt_pred, dim=1)
                ent = -torch.mean(torch.sum(tgt_prob * torch.log(tgt_prob + 1e-8), dim=1))

                loss_feat = self.lambda_ent * ent
                opt_feat.zero_grad()
                loss_feat.backward()
                opt_feat.step()

            self.model.eval()
            if self.args.predict_task == 'Classification':
                _, _, _, _, _, _, val_AUC, _, _, _, _ = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                current = val_AUC
            else:
                _, _, _, val_mse, _, _, _, _, _, _, _ = \
                    test(self.args, self.model, self.device, val_loader, split="val")
                current = -val_mse

            self.logger.info(f'MME Epoch {epoch}/{n_epochs} metric={current:.4f}')
            if current > best_metric:
                best_metric = current
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                torch.save(best_state, save_path)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.logger.info('MME域适应训练完成')
        return self.model
