"""
Active Learning Module
主动学习：实现主动学习的训练流程和策略管理
"""

import os
import csv
import copy
import numpy as np
import torch
from tqdm import trange
from typing import Tuple, Optional

from al_strategies import get_strategy, load_all_strategies

load_all_strategies()
from utils import test, fit_youden_threshold
from suad_nr import resolve_domain_rho


class ALTrainer:
    """主动学习训练器"""
    
    def __init__(self, args, model, device, logger,
                 scale_adapter=None, nr_loss=None):
        self.args = args
        self.model = model
        self.device = device
        self.logger = logger
        self.scale_adapter = scale_adapter
        self.nr_loss = nr_loss
    
    def train_al(self, train_idx, AL_dataset, val_loader, test_loader, 
                 save_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        执行主动学习训练流程
        
        Args:
            train_idx: 训练集索引
            AL_dataset: 主动学习数据集
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            save_dir: 结果保存目录
            
        Returns:
            idxs_lb: 标记状态数组
            certainty_set: 不确定度集合
        """
        self.logger.info(f'使用{self.args.AL_START}主动学习策略，'
                        f'总预算{self.args.AL.total_budget}，'
                        f'轮数{self.args.AL.num_rounds}')
        
        # 初始化结果保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化CSV文件
        self._init_result_files(save_dir)
        
        # 初始化标记状态
        idxs_lb = np.zeros(len(train_idx), dtype=bool)
        
        # 初始化不确定度集合
        certainty_set_dtype = [('Positive_certainty_score', float), 
                              ('Uncertainty_score', float), 
                              ('Negative_certainty_score', float)]
        certainty_set = np.zeros(len(train_idx), dtype=certainty_set_dtype)
        
        # 初始化主动学习策略
        sampling_strategy = get_strategy(
            self.args.AL_START, AL_dataset, train_idx, 
            self.model, self.device, self.args, certainty_set
        )
        domain_rho = None
        if self.nr_loss is not None:
            domain_rho = resolve_domain_rho(self.args)
            self.logger.info(f'SUAD-NR 训练使用 domain_rho={domain_rho:.3f}')
        if hasattr(sampling_strategy, 'configure_suad_nr'):
            sampling_strategy.configure_suad_nr(
                scale_adapter=self.scale_adapter,
                nr_loss=self.nr_loss,
                domain_rho=domain_rho,
            )
        
        # 计算每轮采样数量
        sampling_ratio = [(self.args.AL.total_budget / self.args.AL.num_rounds) * n 
                         for n in range(self.args.AL.num_rounds + 1)]
        
        # 主动学习迭代
        for al_round in trange(len(sampling_ratio)):
            self.logger.info(f'第{al_round}轮主动学习')
            
            if al_round == 0:
                # 冷启动
                idxs_lb, sampling_strategy = self._cold_start(
                    idxs_lb, sampling_strategy, AL_dataset, save_dir
                )
            else:
                # 主动采样
                idxs_lb, sampling_strategy = self._active_query(
                    idxs_lb, sampling_strategy, AL_dataset, 
                    int(sampling_ratio[1]), save_dir, al_round
                )
            
            # 训练模型
            best_model, _ = sampling_strategy.train(
                AL_dataset, val_loader, self.logger, AL_round=al_round
            )
            
            # 测试：验证集定 Youden 阈值，固定用于测试集
            self._evaluate_and_save(
                best_model, val_loader, test_loader, save_dir, al_round
            )
        
        return idxs_lb, certainty_set
    
    def _init_result_files(self, save_dir: str):
        """初始化结果保存文件"""
        # 已选择样本CSV
        with open(os.path.join(save_dir, 'AL_selected_samples.csv'), 
                 mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['SMILES', 'COSMIC_ID', 'Classification', 'ID'])
        
        # 主动学习结果CSV
        with open(os.path.join(save_dir, 'AL_results.csv'), 
                 mode='w', newline='') as f:
            writer = csv.writer(f)
            if self.args.predict_task == 'Classification':
                writer.writerow(["AL_ROUND", "AUC", "PRC", "Accuracy", "Precision", 
                               "Sensitivity", "Specificity", "F1", "Recall"])
            else:
                writer.writerow(["AL_ROUND", "MSE", "RMSE", "MAE", "R2"])
    
    def _cold_start(self, idxs_lb, sampling_strategy, AL_dataset, save_dir: str):
        """冷启动阶段"""
        if self.args.AL.Cold_start:
            # 随机采样作为启动数据
            self.logger.info('使用随机采样作为启动数据')
            new_select_idxs = np.random.choice(
                np.where(idxs_lb == 0)[0], 
                self.args.AL.AL_START_DATA, 
                replace=False
            )
        else:
            # 使用预定义的启动数据
            self.logger.info('使用预定义的启动数据')
            new_select_idxs = np.arange(self.args.AL.AL_START_DATA)
        
        idxs_lb[new_select_idxs] = True
        sampling_strategy.update(idxs_lb)
        
        # 保存已选择的样本
        self._save_selected_samples(new_select_idxs, AL_dataset, save_dir)
        
        self.logger.info(f'启动样本数: {np.sum(idxs_lb)}')
        return idxs_lb, sampling_strategy
    
    def _active_query(self, idxs_lb, sampling_strategy, AL_dataset, 
                     n_samples: int, save_dir: str, al_round: int):
        """主动查询阶段"""
        self.logger.info(f'第{al_round}轮主动学习前已标记样本数: {np.sum(idxs_lb)}')
        
        # 查询新样本
        new_select_idxs = sampling_strategy.query(n_samples, self.logger, al_round)
        
        idxs_lb[new_select_idxs] = True
        sampling_strategy.update(idxs_lb)
        
        # 保存已选择的样本
        self._save_selected_samples(new_select_idxs, AL_dataset, save_dir)
        
        self.logger.info(f'第{al_round}轮主动学习后已标记样本数: {np.sum(idxs_lb)}')
        return idxs_lb, sampling_strategy
    
    def _save_selected_samples(self, selected_idxs, AL_dataset, save_dir: str):
        """保存已选择的样本"""
        with open(os.path.join(save_dir, 'AL_selected_samples.csv'), 
                 mode='a', newline='') as f:
            writer = csv.writer(f)
            for idx in selected_idxs:
                writer.writerow([
                    AL_dataset[idx]['smiles'],
                    AL_dataset[idx]['cell_line_id'],
                    int(AL_dataset[idx]['label']),
                    idx
                ])
    
    def _evaluate_and_save(self, model, val_loader, test_loader, save_dir: str, al_round: int):
        """评估模型并保存结果（分类：验证集 Youden 阈值 → 测试集）"""
        model.eval()
        
        if self.args.predict_task == 'Classification':
            val_threshold = fit_youden_threshold(
                self.args, model, self.device, val_loader
            )
            self.logger.info(
                f'第{al_round}轮: 验证集 Youden 阈值={val_threshold:.5f}，用于测试集阈值相关指标'
            )
            _, _, _, test_Accuracy, test_Precision, test_Recall, test_AUC, test_PRC, \
            test_Sensitivity, test_Specificity, test_F1 = \
                test(
                    self.args, model, self.device, test_loader, split="test",
                    decision_threshold=val_threshold,
                )
            
            with open(os.path.join(save_dir, 'AL_results.csv'), 
                     mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    al_round, f"{test_AUC:.5f}", f"{test_PRC:.5f}", 
                    f"{test_Accuracy:.5f}", f"{test_Precision:.5f}", 
                    f"{test_Sensitivity:.5f}", f"{test_Specificity:.5f}", 
                    f"{test_F1:.5f}", f"{test_Recall:.5f}"
                ])
        else:
            _, _, _, test_mse, test_rmse, test_mae, test_r2, test_pearsonr_rho, \
            test_pearsonr_pval, test_spearmanr_rho, test_spearmanr_pval = \
                test(self.args, model, self.device, test_loader, split="test")
            
            with open(os.path.join(save_dir, 'AL_results.csv'), 
                     mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    al_round, f"{test_mse:.5f}", f"{test_rmse:.5f}", 
                    f"{test_mae:.5f}", f"{test_r2:.5f}"
                ])
