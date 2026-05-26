"""
Data Loader Module
数据加载：统一的数据加载接口
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Optional
from Data.data import Load_Dataset, Load_Dataset_cross_s1s2t1


class DataManager:
    """数据管理器"""
    
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
    
    def load_source_data(self, al_start_part: bool = False):
        """
        加载源域数据
        
        Args:
            al_start_part: 是否加载主动学习启动部分
            
        Returns:
            train_loader, val_loader, test_loader, train_idx, AL_dataset, AL_start_loader, AL_start_dataset
        """
        self.logger.info('加载源域数据')
        
        src_dset = Load_Dataset(self.args, logger=self.logger, AL_start_part=al_start_part)
        
        if al_start_part:
            train_loader, val_loader, test_loader, train_idx, AL_dataset, \
            AL_start_loader, AL_start_dataset = src_dset.get_loaders()
            return train_loader, val_loader, test_loader, train_idx, AL_dataset, \
                   AL_start_loader, AL_start_dataset
        else:
            train_loader, val_loader, test_loader, train_idx, AL_dataset, _ = src_dset.get_loaders()
            return train_loader, val_loader, test_loader, train_idx, AL_dataset, None, None
    
    def load_cross_domain_data(self):
        """
        加载跨域数据
        
        Returns:
            s_train_idx, t_train_idx, T_train_loader, T_val_loader, T_test_loader, 
            S_train_loader, S_val_loader, S_test_loader, AL_dataset
        """
        self.logger.info('加载跨域数据')
        
        src_dset_DA = Load_Dataset_cross_s1s2t1(self.args, logger=self.logger)
        
        s_train_idx, t_train_idx, T_train_loader, T_val_loader, T_test_loader, \
        S_train_loader, S_val_loader, S_test_loader, AL_dataset = src_dset_DA.get_loaders()
        
        return s_train_idx, t_train_idx, T_train_loader, T_val_loader, T_test_loader, \
               S_train_loader, S_val_loader, S_test_loader, AL_dataset
    
    def load_target_domain_data(self):
        """
        加载目标域数据（用于主动学习）
        
        Returns:
            train_idx, train_loader, val_loader, test_loader, AL_dataset
        """
        self.logger.info('加载目标域数据')
        
        src_dset_DA = Load_Dataset_cross_s1s2t1(self.args, logger=self.logger)
        
        _, train_idx, train_loader, val_loader, test_loader, _, _, _, AL_dataset = \
            src_dset_DA.get_loaders()
        
        return train_idx, train_loader, val_loader, test_loader, AL_dataset

    def load_patient_test(self, patient_dataset_name: str = None):
        """Load patient test-only data for experiment 3 inference.

        Patient datasets only have test.csv (no train/val).

        Args:
            patient_dataset_name: e.g. 'Patient_COAD_TPM_GDSC'

        Returns:
            patient_loader: DataLoader for patient test set
        """
        dataset_name = patient_dataset_name or getattr(
            self.args, 'exp3_inference', {}).get('patient_dataset', 'Patient_COAD_TPM_GDSC')
        self.logger.info(f'加载患者推理数据: {dataset_name}')

        patient_dset = Load_Dataset(self.args, logger=self.logger,
                                     patient_test_mode=True,
                                     patient_dataset_name=dataset_name)
        patient_loader = patient_dset.get_test_loader()
        return patient_loader
