"""SamplingStrategy base class — extracted from sample.py L34-191."""

import csv
import copy
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau

from utils import (
    ActualSequentialSampler, test, train, save_val_result, save_val_result_regression,
    get_shared_base_ckpt_path, get_shared_al_source_ckpt_path, get_al_ckpt_dir,
    get_al_val_result_dir,
)


class SamplingStrategy:
	""" 
	Sampling Strategy wrapper class
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		self.dset = dset
		self.num_classes = 2
		self.train_idx = np.array(train_idx)
		self.model = model
		self.device = device
		self.args = args
		self.idxs_lb = np.zeros(len(self.train_idx), dtype=bool)
		self.batch_size = args.batch_size
		self.certainty_set = certainty_set

		if self.args.predict_task == 'regression':
			self.model_task = '_regression'
		else:
			self.model_task = ''

	def query(self, n, logger, round_now):
		pass

	def update(self, idxs_lb):
		self.idxs_lb = idxs_lb

	def configure_suad_nr(self, scale_adapter=None, nr_loss=None, domain_rho=None):
		self.scale_adapter = scale_adapter
		self.nr_loss = nr_loss
		self.domain_rho = domain_rho

	def _nr_train_kwargs(self):
		if getattr(self, 'nr_loss', None) is not None and getattr(self, 'domain_rho', None) is not None:
			return {'nr_loss': self.nr_loss, 'domain_rho': self.domain_rho}
		return {}

	def train(self, AL_dataset, val_loader, logger, AL_round=1, Pseudo_task = False, Pseudo_idx = None):
		"""
		Driver train method
		"""
		best_val_auc, best_mse, best_model = 0.0, 114514, None
		AL_model_save_path = get_al_ckpt_dir(self.args, self.model_task) + os.sep
		os.makedirs(AL_model_save_path, exist_ok=True) 
		AL_model_path = os.path.join(AL_model_save_path, f'{self.args.AL_START}_round{AL_round}.pth')
		val_result_savepath = get_al_val_result_dir(self.args, self.model_task)
		os.makedirs(val_result_savepath, exist_ok=True)
		if AL_round>0:
			if self.args.AL.retrain:
				AL_model_path_lastround = get_shared_al_source_ckpt_path(self.args, self.model_task)
				if not os.path.exists(AL_model_path_lastround):
					base_ckpt = get_shared_base_ckpt_path(self.args, self.model_task)
					if os.path.exists(base_ckpt):
						AL_model_path_lastround = base_ckpt
					else:
						AL_model_path_lastround = os.path.join(AL_model_save_path, f'{self.args.AL_START}_round{AL_round-1}.pth')
					logger.warning(f'共享重训起点不存在，回退加载: {AL_model_path_lastround}')
			else:
				AL_model_path_lastround = os.path.join(AL_model_save_path, f'{self.args.AL_START}_round{AL_round-1}.pth')

			if not os.path.exists(AL_model_path_lastround):
				raise FileNotFoundError(
					f'找不到上一轮/源域模型: {AL_model_path_lastround}。'
					f'请先完整跑完基学习器训练，或检查 checkpoints/<数据集>/base/ 与 checkpoints/<数据集>/AL/ 目录。'
				)
			self.model.load_state_dict(torch.load(AL_model_path_lastround, map_location=torch.device('cpu')), strict=True)

		if os.path.exists(AL_model_path):
			logger.info(f'第{AL_round}轮主动学习模型已存在,加载当前模型')
			with open(os.path.join(val_result_savepath, 'val_results.csv'), mode='a', newline='') as file:
				writer = csv.writer(file)
				writer.writerow(['已存在当前轮数模型，莫得验证'])
			self.model.load_state_dict(torch.load(AL_model_path, map_location=torch.device('cpu')), strict=True)
			best_model = copy.deepcopy(self.model)
		else:
			nr_kw = self._nr_train_kwargs()
			if nr_kw:
				logger.info(f'SUAD-NR 训练损失: NR-Loss, domain_rho={nr_kw["domain_rho"]:.3f}')
			if Pseudo_task :
				train_sampler = SubsetRandomSampler(self.train_idx[self.idxs_lb])
				Pseudo_sampler = SubsetRandomSampler(self.train_idx[Pseudo_idx])
				logger.info(f'使用的已标记训练数据量{len(train_sampler)}')
				logger.info(f'伪标记训练数据量{len(Pseudo_sampler)}')
				sup_loader = DataLoader(AL_dataset, batch_size=self.batch_size, sampler=train_sampler, num_workers=0, drop_last=False)
				Pseudo_loader = DataLoader(AL_dataset, batch_size=self.batch_size, sampler=Pseudo_sampler, num_workers=0, drop_last=False)

				AL_optimizer = optim.AdamW(self.model.parameters(), lr=self.args.Learning_rate)
				Pseudo_optimizer = optim.AdamW(self.model.parameters(), lr=self.args.Learning_rate)

				AL_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				Pseudo_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				for epoch in range(self.args.AL.AL_START_Epoch):
					train_loss_a_epoch, HSIC_loss_a_epoch = train(self.args, self.model, self.args.device, sup_loader, val_loader, AL_optimizer, epoch, logger, scheduler = AL_scheduler, \
												Pseudo_task = True, Pseudo_loader = Pseudo_loader, Pseudo_scheduler = Pseudo_scheduler, **nr_kw) 
					if self.args.predict_task == 'Classification':
						_ ,_ , valid_loss_a_epoch, valid_Accuracy, valid_Precision, valid_Recall, valid_AUC, valid_PRC, valid_Sensitivity, valid_Specificity, valid_F1 = test(self.args, self.model, self.device, val_loader, split="val") 
						save_val_result(self.args, val_result_savepath, self.args.AL.AL_START_Epoch, epoch, logger, train_loss_a_epoch, HSIC_loss_a_epoch, valid_loss_a_epoch, valid_AUC, valid_PRC, valid_Accuracy, valid_Precision, valid_Sensitivity, valid_Specificity, valid_F1, valid_Recall)
						if epoch > 5:
							if (valid_AUC > best_val_auc):
								best_val_auc = valid_AUC
								best_model = copy.deepcopy(self.model)
								torch.save(best_model.state_dict(), AL_model_path)
								early_stop = 0
							else:
								early_stop += 1
							if early_stop >= self.args.AL.AL_early_stop_num :break

					else:
						_, _, valid_loss_a_epoch, valid_mse, valid_rmse, valid_mae, valid_r2, valid_pearsonr_rho, valid_pearsonr_pval, valid_spearmanr_rho, valid_spearmanr_pval = test(self.args, self.model, self.device, val_loader, split="val") 
						save_val_result_regression(self.args, val_result_savepath, self.args.AL.AL_START_Epoch, epoch, logger, train_loss_a_epoch, HSIC_loss_a_epoch, valid_loss_a_epoch, valid_mse, valid_rmse, valid_mae, valid_r2, valid_pearsonr_rho, valid_pearsonr_pval, valid_spearmanr_rho, valid_spearmanr_pval)
						if epoch > 5:
							if (valid_mse < best_mse):
								best_mse = valid_mse
								best_model = copy.deepcopy(self.model)
								torch.save(best_model.state_dict(), AL_model_path)
								early_stop = 0
							else:
								early_stop += 1
							if early_stop >= self.args.AL.AL_early_stop_num :break
					AL_scheduler.step(valid_loss_a_epoch)
					Pseudo_scheduler.step(valid_loss_a_epoch)
			else:

				train_sampler = SubsetRandomSampler(self.train_idx[self.idxs_lb])
				logger.info(f'使用的已标记训练数据量{len(train_sampler)}')
				sup_loader = DataLoader(AL_dataset, batch_size=self.batch_size, sampler=train_sampler, num_workers=0, drop_last=False)

				AL_optimizer = optim.AdamW(self.model.parameters(), lr=self.args.Learning_rate)
				AL_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				for epoch in range(self.args.AL.AL_START_Epoch):
					train_loss_a_epoch, HSIC_loss_a_epoch = train(self.args, self.model, self.args.device, sup_loader, val_loader, AL_optimizer, epoch, logger, scheduler = AL_scheduler, **nr_kw) 
					
					if self.args.predict_task == 'Classification':
						_ ,_ , valid_loss_a_epoch, valid_Accuracy, valid_Precision, valid_Recall, valid_AUC, valid_PRC, valid_Sensitivity, valid_Specificity, valid_F1 = test(self.args, self.model, self.device, val_loader, split="val") 
						save_val_result(self.args, val_result_savepath, self.args.AL.AL_START_Epoch, epoch, logger, train_loss_a_epoch, HSIC_loss_a_epoch, valid_loss_a_epoch, valid_AUC, valid_PRC, valid_Accuracy, valid_Precision, valid_Sensitivity, valid_Specificity, valid_F1, valid_Recall)
						if epoch > 5:
							if (valid_AUC > best_val_auc):
								best_val_auc = valid_AUC
								best_model = copy.deepcopy(self.model)
								torch.save(best_model.state_dict(), AL_model_path)
								early_stop = 0
							else:
								early_stop += 1
							if early_stop >= self.args.AL.AL_early_stop_num :break
					else:
						_, _, valid_loss_a_epoch, valid_mse, valid_rmse, valid_mae, valid_r2, valid_pearsonr_rho, valid_pearsonr_pval, valid_spearmanr_rho, valid_spearmanr_pval = test(self.args, self.model, self.device, val_loader, split="val") 
						save_val_result_regression(self.args, val_result_savepath, self.args.AL.AL_START_Epoch, epoch, logger, train_loss_a_epoch, HSIC_loss_a_epoch, valid_loss_a_epoch, valid_mse, valid_rmse, valid_mae, valid_r2, valid_pearsonr_rho, valid_pearsonr_pval, valid_spearmanr_rho, valid_spearmanr_pval)
						if epoch > 5:
							if (valid_mse < best_mse):
								best_mse = valid_mse
								best_model = copy.deepcopy(self.model)
								torch.save(best_model.state_dict(), AL_model_path)
								early_stop = 0 
							else:
								early_stop += 1
							if early_stop >= self.args.AL.AL_early_stop_num :break
					AL_scheduler.step(valid_loss_a_epoch)
					current_lr = AL_scheduler.optimizer.param_groups[0]['lr']
					logger.info(f'当前学习率为{current_lr}')

		return best_model, self.model
