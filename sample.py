import csv
import math
import os
import copy
import random
import numpy as np
import hnswlib
import pandas as pd
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data.sampler import SubsetRandomSampler
from tqdm import tqdm
from scipy.sparse import lil_matrix
from utils import (
    ActualSequentialSampler, test, train, save_val_result, kmeans_plus_plus_opt, row_norms,
    save_val_result_regression, get_shared_base_ckpt_path, get_shared_al_source_ckpt_path,
    get_al_ckpt_dir, get_al_val_result_dir,
)
from torch.optim.lr_scheduler import ReduceLROnPlateau
save_path = "tensorboard/跨域收敛情况" 
note = ''

al_dict = {}
def register_strategy(name):
	def decorator(cls):
		al_dict[name] = cls
		return cls
	return decorator

def get_strategy(sample, *args):
	if sample not in al_dict: raise NotImplementedError
	return al_dict[sample](*args)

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
				# 写入表头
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

				# 使用学习率衰减
				# 验证损失patience=5轮没改善时(下降1e-5)将学习率调整为原来的0.5倍（学习率最小为5e-6）
				AL_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				Pseudo_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				# 保存验证集结果路径
				for epoch in range(self.args.AL.AL_START_Epoch):
					train_loss_a_epoch, HSIC_loss_a_epoch = train(self.args, self.model, self.args.device, sup_loader, val_loader, AL_optimizer, epoch, logger, scheduler = AL_scheduler, \
												Pseudo_task = True, Pseudo_loader = Pseudo_loader, Pseudo_scheduler = Pseudo_scheduler, **nr_kw) 
					# 返回分类结果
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
							# lr_scheduler.step()
							if early_stop >= self.args.AL.AL_early_stop_num :break

					# 返回回归结果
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
							# lr_scheduler.step()
							if early_stop >= self.args.AL.AL_early_stop_num :break
					AL_scheduler.step(valid_loss_a_epoch)
					Pseudo_scheduler.step(valid_loss_a_epoch)
			else:

				train_sampler = SubsetRandomSampler(self.train_idx[self.idxs_lb])
				logger.info(f'使用的已标记训练数据量{len(train_sampler)}')
				sup_loader = DataLoader(AL_dataset, batch_size=self.batch_size, sampler=train_sampler, num_workers=0, drop_last=False)

				AL_optimizer = optim.AdamW(self.model.parameters(), lr=self.args.Learning_rate)
				# 使用学习率衰减
				# 验证损失patience=4轮没改善时(下降1e-5)将学习率调整为原来的0.8倍（学习率最小为5e-8）
				AL_scheduler = ReduceLROnPlateau(AL_optimizer, mode='min', factor=0.8, patience=4, verbose=True,\
								threshold=1e-5, threshold_mode='rel', cooldown=0, min_lr=5e-8)
				
				# AL_scheduler = optim.lr_scheduler.CyclicLR(AL_optimizer, base_lr=self.args.Learning_rate, max_lr=self.args.Learning_rate*5, cycle_momentum=False,
				# 										step_size_up = len(sup_loader))
				# 保存验证集结果路径
				for epoch in range(self.args.AL.AL_START_Epoch):
					train_loss_a_epoch, HSIC_loss_a_epoch = train(self.args, self.model, self.args.device, sup_loader, val_loader, AL_optimizer, epoch, logger, scheduler = AL_scheduler, **nr_kw) 
					
					# 返回分类结果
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
							# lr_scheduler.step()
							if early_stop >= self.args.AL.AL_early_stop_num :break
											# 返回回归结果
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
							# lr_scheduler.step()
							if early_stop >= self.args.AL.AL_early_stop_num :break
					AL_scheduler.step(valid_loss_a_epoch)
					current_lr = AL_scheduler.optimizer.param_groups[0]['lr']
					logger.info(f'当前学习率为{current_lr}')

		return best_model, self.model



@register_strategy('SUAD')
class SUAD(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SUAD, self).__init__(dset, train_idx, model, device, args, certainty_set)

	def query(self, n, logger, Pseudo_task = False):
		positive_sum = 0
		ratio = 1

		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		if self.args.AL.Cold_start: 
			Cycle_now = (len(self.train_idx) - len(idxs_unlabeled)) // n
		else:
			Cycle_now = ((len(self.train_idx) - len(idxs_unlabeled))-self.args.AL.AL_START_DATA) // n


		# # 获取已标注数据的正负样本状况
		# if Cycle_now > 0:
		# 	train_sampler_labeled = ActualSequentialSampler(self.train_idx[self.idxs_lb])
		# 	labeled_loader = DataLoader(self.dset, batch_size=self.batch_size, sampler=train_sampler_labeled, num_workers=0, drop_last=False)
		# 	for batch_idx, data in tqdm(enumerate(labeled_loader)):
		# 		label = data['label'].squeeze()
		# 		positives = sum(label)
		# 	positive_sum = positive_sum + positives  # 这里正样本是少数类 和后边对应好
		# 	ratio = positive_sum / len(labeled_loader)	# 少数类样本在总标注数据中的比例

		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False, shuffle=False)
		self.model.eval()
		final_idx = np.array([], dtype=int)	# 初始化空的final_idx
		embeddings, all_scores, all_probs = [], [], []

		# 冷启动时不确定性还是多样性
		if Cycle_now == 0:			
			if self.args.AL.cold_start_strategy == 'uncertainty':  
				clusters = 0
			else:
				clusters = n

		else:
			clusters = self.args.AL.KMeans_center_nums
		cluster_nums = []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):

				# if batch_idx > 500 :			#调试用
				# 	break

				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)
				embeddings.append(features)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				all_probs.append(probs)

		embeddings = torch.cat(embeddings) 
		embeddings = embeddings.cpu().numpy()


		# 使用margin方法排序
		all_probs = torch.cat(all_probs)				# [0类(多数类)，1类(少数类)] 
		uncertainties = all_probs[:, 0] - all_probs[:,1]  	# 两个类别预测概率差，值为正代表偏向0类，值为负代表偏向1类，值越接近0不确定性越大
		uncertainties_abs = torch.abs(uncertainties)
		Positive_certainty_idx = uncertainties.sort(descending=True)[1][:int(len(idxs_unlabeled) * self.args.AL.certainty_range)]		 	# +, 0, -  	降序	
		Uncertainty_idx = uncertainties_abs.sort()[1][:int(len(idxs_unlabeled) * self.args.AL.uncertainty_range)]							# 在剩余样本的一定比例中挑选
		Negative_certainty_idx = uncertainties.sort()[1][:int(len(idxs_unlabeled) * self.args.AL.certainty_range)]							# -, 0, +	升序  	

		# self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] += (Cycle_now+1)*0.5		# 需要更新回全局索引
		# self.certainty_set['Uncertainty_score'][idxs_unlabeled[Uncertainty_idx]] += (Cycle_now+1)*0.5	
		# self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] += (Cycle_now+1)*0.5	

		self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] += 1		# 需要更新回全局索引
		self.certainty_set['Uncertainty_score'][idxs_unlabeled[Uncertainty_idx]] += 1
		self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] += 1
		
		update_positive_idx = np.where(self.certainty_set['Positive_certainty_score'][idxs_unlabeled] > self.args.AL.certainty_confidence)[0]		# 多数类确定集 返回当前未标注索引
		update_uncertainty_idx = np.where(self.certainty_set['Uncertainty_score'][idxs_unlabeled] > 0)[0]			# 不确定集
		update_negative_idx = np.where(self.certainty_set['Negative_certainty_score'][idxs_unlabeled] > self.args.AL.certainty_confidence)[0]		# 少数类确定集
		
		update_positive_idx_sortidx = np.argsort(self.certainty_set['Positive_certainty_score'][idxs_unlabeled[update_positive_idx]])[::-1]		# 多数类确定分数降序排序  [::-1] 反转索引
		update_uncertainty_idx_sortidx = np.argsort(self.certainty_set['Uncertainty_score'][idxs_unlabeled[update_uncertainty_idx]])[::-1]		# 不确定分数降序排序  [::-1] 反转索引
		update_negative_idx_sortidx = np.argsort(self.certainty_set['Negative_certainty_score'][idxs_unlabeled[update_negative_idx]])[::-1]		# 少数类确定分数降序排序  [::-1] 反转索引


		if Pseudo_task :
			# 使用伪标签策略,从第一轮冷启动之后开始
			# 使用伪标签策略,从第一轮冷启动之后开始
			# 使用伪标签策略,从第一轮冷启动之后开始
			# logger.info(f'使用伪标签策略')
			if self.args.AL.imbalance_strategy:
				logger.info(f'使用伪标签策略， 使用不平衡策略')
				# 每类伪标签的数量为每轮的预算
				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度 
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]
				
				if len(update_positive_idx_sortidx) > n//10:
					update_positive_idx_sortidx = update_positive_idx_sortidx[:n//10]

				Pseudo_idx = np.concatenate((update_negative_idx_sortidx, update_positive_idx_sortidx))
				# 选中的样本减少分数避免多次重复选择
				self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] -= 2		# 需要更新回全局索引
				self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] -= 2
				logger.info(f'少数类伪标签样本{len(update_negative_idx_sortidx)}个，多数类伪标签样本{len(update_positive_idx_sortidx)}个，共{len(Pseudo_idx)}个伪标签')

				max_length = n - clusters - n//10			# 确定不确定返回的数量，留一点给多样性和少数类，保证KMeans每个簇最少1个样本, 少数类数量定为每轮预算的十分之一
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				update_negative_idx = update_negative_idx[update_negative_idx_sortidx]
				combined_idx = np.concatenate((update_uncertainty_idx, update_negative_idx))		# 结合不确定和少数类的确定样本
				combined_idx = np.unique(combined_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个，少数类样本{len(update_negative_idx)}个，共{len(combined_idx)}个')


			else:
				logger.info(f'使用伪标签策略， 不使用不平衡策略')
				# 每类伪标签的数量为每轮的预算
				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度 
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]
				
				if len(update_positive_idx_sortidx) > n//10:
					update_positive_idx_sortidx = update_positive_idx_sortidx[:n//10]

				Pseudo_idx = np.concatenate((update_negative_idx_sortidx, update_positive_idx_sortidx))
				# 选中的样本减少分数避免多次重复选择
				self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] -= 2		# 需要更新回全局索引
				self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] -= 2
				logger.info(f'少数类伪标签样本{len(update_negative_idx_sortidx)}个，多数类伪标签样本{len(update_positive_idx_sortidx)}个，共{len(Pseudo_idx)}个伪标签')

				max_length = n - clusters 			# 确定不确定返回的数量，留一点给多样性，保证KMeans每个簇最少1个样本
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				combined_idx = np.unique(update_uncertainty_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个')

			
		else:
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# logger.info(f'不使用伪标签策略')
			if self.args.AL.imbalance_strategy:
				logger.info(f'不使用伪标签策略， 使用不平衡策略')
				max_length = n - clusters - n//10			# 确定不确定返回的数量，留一点给多样性和少数类，保证KMeans每个簇最少1个样本, 少数类数量定为每轮预算的十分之一
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				update_negative_idx = update_negative_idx[update_negative_idx_sortidx]
				combined_idx = np.concatenate((update_uncertainty_idx, update_negative_idx))		# 结合不确定和少数类的确定样本
				combined_idx = np.unique(combined_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个，少数类样本{len(update_negative_idx)}个，共{len(combined_idx)}个')


			# 不使用伪标签策略，只返回不确定样本 
			# 不使用伪标签策略，只返回不确定样本 
			# 不使用伪标签策略，只返回不确定样本 
			else:
				logger.info(f'不使用伪标签策略， 不使用不平衡策略')
				max_length = n - clusters 			# 确定不确定返回的数量，留一点给多样性，保证KMeans每个簇最少1个样本
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				combined_idx = np.unique(update_uncertainty_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个')



		remaining_indices_set = set(range(embeddings.shape[0])) - set(final_idx)	# 获取剩余样本索引
		remaining_indices = np.array(list(remaining_indices_set))		# 转回 NumPy
		KMeans_num = n - len(combined_idx) # 剩余 KMeans 需要挑选的样本
		logger.info(f'剩余多样性需要挑选{KMeans_num}个样本')

		if clusters > 0:
			if self.args.AL.diversity_method == 'KMeans':
				for j in range(clusters):
					if j < (KMeans_num % clusters):
						cluster_nums.append(KMeans_num // clusters + 1)
					else:
						cluster_nums.append(KMeans_num // clusters)

				KMeans_embeddings = embeddings[remaining_indices]		#选取剩余样本对应的embedding
				cluster_learner = KMeans(n_clusters=clusters, random_state=114514)
				cluster_learner.fit(KMeans_embeddings)

				cluster_idxs = cluster_learner.predict(KMeans_embeddings)  		#计算每个样本所属的簇索引
				centers = cluster_learner.cluster_centers_[cluster_idxs]  	#获取每个样本对应的簇中心

				unique_elements, counts = np.unique(cluster_idxs, return_counts=True)	# 统计每个簇内元素的数量
				for j in range(clusters):												# 若簇内元素不足，这只返回已有部分
					if cluster_nums[j] > counts[j]:
						cluster_nums[j] = counts[j]

				logger.info(f'每个簇需要挑选样本{cluster_nums}')
				dis = (KMeans_embeddings - centers)**2  #计算每个样本向量与簇中心的差的平方，按特征维度求和，得到欧氏距离
				dis = dis.sum(axis=1)
				q_idxs = np.array([], dtype=int)	# 初始化空的 q_idxs
				for i in range(clusters):

					indices_in_dis = np.where(cluster_idxs == i)[0]					# 对应簇的位置为True,被选中，返回原始dis中的索引	
					indices_in_single_cluster_min = np.argsort(dis[indices_in_dis])		# 筛选对应簇内数据并排序		#升序  
					min_indices = indices_in_dis[indices_in_single_cluster_min]			# 将排序后的索引映射回原始索引indices_in_dis
					
					dis_min_indices = min_indices[:cluster_nums[i]]									#获取最小距离元素索引
					q_idxs_min = np.array([[np.arange(KMeans_embeddings.shape[0])[dis_min_indices[j]]] for j in range(len(dis_min_indices))])		# 对应到训练数据索引
					q_idxs_min = q_idxs_min.reshape(-1)
					# logger.info(f'第{i}个簇挑选样本{len(q_idxs_min)}')
					q_idxs = np.concatenate((q_idxs, q_idxs_min))
					q_idxs = np.unique(q_idxs)		# 这里的q_idxs是对应去除不确定挑选样本后，剩余样本的索引， 需要对回去

				KMeans_idxs = remaining_indices[q_idxs]
				logger.info(f'返回KMeans获得的多样性样本{len(KMeans_idxs)}个')
				final_idx = np.concatenate((KMeans_idxs, final_idx))
				final_idx = np.unique(final_idx)

			elif self.args.AL.diversity_method == 'HNSW':
				'''
				参数调优建议：
				数据量较小时（<100k）：M=16, ef_construction=200
				数据量较大时（>100k）：M=32, ef_construction=400
				查询时ef设置为n_neighbors的2-3倍
				'''
				def average_cosine_distance_hnsw(X, n_neighbors=20):
					# 初始化HNSW索引
					dim = X.shape[1]
					p = hnswlib.Index(space='cosine', dim=dim)  # 使用余弦相似度  欧几里得距离：'l2'  
					p.init_index(max_elements=len(X), ef_construction=200, M=16)
					
					# 添加数据点
					p.add_items(X)
					
					# 设置查询参数
					p.set_ef(50)  # 应大于n_neighbors  # 初始50
					
					# 查询并计算平均距离
					distances = []
					for i in range(len(X)):
						# 查询最近n_neighbors+1个（包括自己）
						labels, dists = p.knn_query(X[i], k=n_neighbors+1)
						
						# 排除自己，取最近的n_neighbors个
						nearest_dists = dists[0][1:]  # dists已经是1 - cosine_similarity
						avg_dist = np.mean(nearest_dists)
						distances.append(avg_dist)
					
					return np.array(distances)
				
				HNSW_embeddings = embeddings[remaining_indices]		#选取剩余样本对应的embedding
				HNSW_distances = average_cosine_distance_hnsw(HNSW_embeddings, n_neighbors=self.args.AL.HNSW_n_neighbors)
				HNSW_distances_sortidx = np.argsort(HNSW_distances)[::-1]	
				q_idxs = HNSW_distances_sortidx[:KMeans_num]
				HNSW_idxs = remaining_indices[q_idxs]
				logger.info(f'返回HNSW获得的多样性样本{len(HNSW_idxs)}个')
				final_idx = np.concatenate((HNSW_idxs, final_idx))
				final_idx = np.unique(final_idx)
		else:
			final_idx = np.unique(final_idx)
		logger.info(f'共返回 不确定性+多样性 挑选样本{len(final_idx)}个')


		if Pseudo_task:
			return idxs_unlabeled[final_idx], idxs_unlabeled[Pseudo_idx]
		else:
			return idxs_unlabeled[final_idx]

@register_strategy('uniform')#随机采样策略
class RandomSampling1(SamplingStrategy):
	# np.random.seed(42)#固定随机方法挑选的样本

	"""
	Uniform sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(RandomSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set,)

	def query(self, n, logger, round_now):
		# print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		logger.info(f'返回随机选择样本{n}个')
		return np.random.choice(np.where(self.idxs_lb==0)[0], n, replace=False)
		

@register_strategy('margin')
class MarginSampling1(SamplingStrategy):
	"""
	Margin sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(MarginSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set)
		self.dset = dset

	def query(self, n, logger, round_now):
		self.model.eval()
		print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
		
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				'''data preparation '''
				# if batch_idx > 500 :			#调试用
				# 	break

				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)

		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  

		return idxs_unlabeled[uncertainties.sort()[1][:n]]

# import faiss
# @register_strategy('KMeans')
# class KMeansSampling1(SamplingStrategy):
# 	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
# 		super(KMeansSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set)

# 	def query(self, n, logger, round_now):
# 		print("查询时的模型参数：{}".format(self.model.state_dict()['out.weight']))
# 		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
# 		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
# 		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False, shuffle=False)
# 		self.model.eval()

# 		# Get diversity and entropy
# 		embeddings, all_scores = [], []
# 		with torch.no_grad():
# 			for batch_idx, data in tqdm(enumerate(data_loader)):

# 				# data = data.to(self.device)
# 				labels = data['label']
# 				labels = labels.to(self.device)
# 				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)
# 				embeddings.append(features)

# 		embeddings = torch.cat(embeddings) 
# 		embeddings = embeddings.cpu().numpy()
			
# 		cluster_learner = KMeans(n_clusters=n, random_state=114514)
# 		cluster_learner.fit(embeddings)

# 		cluster_idxs = cluster_learner.predict(embeddings)  #计算每个样本所属的簇索引
# 		centers = cluster_learner.cluster_centers_[cluster_idxs]  #获取每个样本对应的簇中心


# 		# 将数据转换为 FAISS 需要的格式
# 		embeddings = embeddings.astype('float32')
# 		centers = centers.astype('float32')
# 		nb = len(embeddings)  		# 样本数量
# 		nq = len(centers)  			# 簇中心数量
# 		D, I = faiss.batched_L2sq(embeddings, centers, nb, nq)


# 		dis = (embeddings - centers)**2  #计算每个样本向量与簇中心的差的平方，按特征维度求和，得到欧氏距离
# 		dis = dis.sum(axis=1)
# 		q_idxs = np.array([np.arange(embeddings.shape[0])[cluster_idxs==i][dis[cluster_idxs==i].argmin()] for i in range(n)])
# 		#对于第i个簇，找到该簇样本索引np.arange(embeddings.shape[0])[cluster_idxs==i]，然后根据距离dis[cluster_idxs==i]找到距离最小的样本索引

# 		return idxs_unlabeled[q_idxs]


# faiss实现KMeans
# faiss实现KMeans
# faiss实现KMeans
@register_strategy('KMeans')
class KMeansSampling1(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(KMeansSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set)

	def query(self, n, logger, round_now):
		print("查询时的模型参数：{}".format(self.model.state_dict()['out.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False, shuffle=False)
		self.model.eval()

		# Get embeddings
		embeddings = []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				# data = data.to(self.device)
				labels = data['label']
				labels = labels.to(self.device)
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)
				embeddings.append(features)

		embeddings = torch.cat(embeddings)
		embeddings = embeddings.cpu().numpy().astype('float32')

		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k=n, niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 为每个簇选择一个距离簇中心最近的样本
		q_idxs = []
		for i in range(n):
			cluster_samples = np.where(cluster_idxs == i)[0]
			cluster_centers = kmeans.centroids[i]					# 计算簇内样本到簇中心的距离
			distances = np.linalg.norm(embeddings[cluster_samples] - cluster_centers, axis=1)
			q_idxs.append(cluster_samples[np.argmin(distances)])	# 选择距离最小的样本

		q_idxs = np.array(q_idxs)

		return idxs_unlabeled[q_idxs]


# @register_strategy('uniform+Coreset')
# class Coreset(SamplingStrategy):
	
# 	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
# 		super(Coreset, self).__init__(dset, train_idx, model, device, args, certainty_set)

	
# 	def query(self, n, logger, round_now):

# 		if np.count_nonzero(self.idxs_lb) < 1: #初始化没标注，将就uniform启动一下
# 			np.random.seed(42)#固定随机方法挑选的样本
# 			print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
# 			return np.random.choice(np.where(self.idxs_lb==0)[0], n, replace=False)
		
# 		else:
# 			# idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
	
# 			idxs_labeled = self.idxs_lb.copy()
# 			train_sampler = ActualSequentialSampler(self.train_idx[np.arange(len(self.train_idx))])#要同时获取已标记和未标记的数据信息
# 			data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
# 			self.model.eval()

# 			# Get diversity and entropy
# 			embeddings, all_scores = [], []
# 			with torch.no_grad():
# 				for batch_idx, data in tqdm(enumerate(data_loader)):

# 					labels = data['label']
# 					labels = labels.to(self.device)
# 					features, predicted_scores, _ , _= self.model(self.args, data, self.device)
# 					features_cpu = features.cpu().numpy()

# 					embeddings.append(features_cpu)

# 			embeddings = torch.cat(embeddings)
# 			embeddings = embeddings.cpu().numpy()
# 			# embeddings = np.round(embeddings, 2)
# 			embeddings = embeddings.astype(np.float16)  # 转换为 float32，减少内存占用

# 			dist_mat = np.matmul(embeddings, embeddings.transpose())  # 计算所有样本嵌入向量的点积，对称矩阵中每个元素dist_mat[i][j]表示样本i和样本j之间的内积
# 			sq = np.array(dist_mat.diagonal()).reshape(len(idxs_labeled), 1) # 对角线元素, 表示每个样本的平方范数
# 			dist_mat *= -2
# 			dist_mat += sq
# 			dist_mat += sq.transpose() #计算欧氏距离的平方
# 			dist_mat = np.sqrt(dist_mat)  #开方得到欧式距离矩阵
# 			mat = dist_mat[~idxs_labeled, :][:, idxs_labeled]  #[~idxs_labeled, :]选出距离矩阵中所有未标记样本到每个样本的距离   [:, idxs_labeled]进一步筛出未标记样本到已标记样本的距离
# 			for i in tqdm(range(n), ncols=100):
# 				# if mat.shape[1]!=0:
# 				mat_min = mat.min(axis=1) #每行的最小值（即每个未标记样本到已标记样本的最近距离）
# 				q_idx_ = mat_min.argmax() #找到与已标记样本最远的未标记样本索引
# 				q_idx = np.arange(len(self.train_idx))[~idxs_labeled][q_idx_]   #索引映射回原样本索引
# 				idxs_labeled[q_idx] = True #将该索引的样本置为已标记
# 				mat = np.delete(mat, q_idx_, 0)
# 				mat = np.append(mat, dist_mat[~idxs_labeled, q_idx][:, None], axis=1) #更新新的距离矩阵
# 			return np.arange(len(self.train_idx))[(self.idxs_lb ^ idxs_labeled)] #用异或选出新标记的样本


import faiss
import numpy as np
import torch
from tqdm import tqdm

@register_strategy('Coreset')
class Coreset(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Coreset, self).__init__(dset, train_idx, model, device, args, certainty_set)

	def query(self, n, logger, round_now):
		if np.count_nonzero(self.idxs_lb) < 1:  # 初始化没标注，将就 uniform 启动一下
			# np.random.seed(42)  # 固定随机方法挑选的样本
			print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
			return np.random.choice(np.where(self.idxs_lb == 0)[0], n, replace=False)
		else:
			idxs_labeled = self.idxs_lb.copy()
			train_sampler = ActualSequentialSampler(self.train_idx[np.arange(len(self.train_idx))])  # 要同时获取已标记和未标记的数据信息
			data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
			self.model.eval()

			# Get embeddings
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in tqdm(enumerate(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu().numpy())
			embeddings = np.vstack(embeddings).astype(np.float32)  # 转换为 float32，faiss 要求
			# 从未标记样本中选择与已标记样本集合最远的样本
			selected_indices = []
			unlabeled_positions = np.where(~idxs_labeled)[0]
			for _ in tqdm(range(n), ncols=100):

				# k-center / greedy coreset：对每个未标注点，求到已标注集的最小距离，再取最大者
				d = embeddings.shape[1]
				index = faiss.IndexFlatL2(d)
				index.add(embeddings[idxs_labeled])
				distances, _ = index.search(embeddings[~idxs_labeled], k=1)
				ulb_local_idx = int(np.argmax(distances))  # 距已标注集最远的未标注样本
				global_idx = int(unlabeled_positions[ulb_local_idx])
				selected_indices.append(global_idx)
				# 更新已标记数据池
				idxs_labeled[global_idx] = True
				unlabeled_positions = np.where(~idxs_labeled)[0]
			return np.array(selected_indices, dtype=int)
			

@register_strategy('entropy')
class EntropySampling1(SamplingStrategy):
	"""
	Entropy sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(EntropySampling1, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]#未标记样本索引
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
		
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				
				# if batch_idx > 500 :			#调试用
				# 	break
				# data = data.to(self.device)
				labels = data['label']
				labels = labels.to(self.device)
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				all_log_probs.append(log_probs)

		all_probs = torch.cat(all_probs) # 多个batch拼接
		all_log_probs = torch.cat(all_log_probs)
		uncertainties = (all_probs*all_log_probs).sum(1)  # 每个样本的熵，熵值越高其预测越不确定 p*logp
		return idxs_unlabeled[uncertainties.sort()[1][:n]] # sort升序，这里是最不确定的样本（商最大，负）在前
	

	
@register_strategy('BADGE')
class BADGESampling(SamplingStrategy):
	"""
	Implements BADGE: Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds (https://arxiv.org/abs/1906.03671)
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(BADGESampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)

	def query(self, n, logger, round_now):
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=self.args.batch_size, drop_last=False)
		self.model.eval()
		emb_dim = 256 	#emb_dim为feature的特征维度
		tgt_emb = torch.zeros([len(data_loader.sampler), self.num_classes])	#
		tgt_pen_emb = torch.zeros([len(data_loader.sampler), emb_dim])  #emb_dim为feature的特征维度  用于kmeans聚类
		tgt_lab = torch.zeros(len(data_loader.sampler))
		tgt_preds = torch.zeros(len(data_loader.sampler))	
		batch_sz = self.args.batch_size

		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				labels = labels.squeeze()  # 将labels从[32, 1]变为[32]
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device) #e2,e1
				#按batch存入相应的张量中
				tgt_pen_emb[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, features.shape[0]), :] = features.cpu()
				tgt_emb[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, predicted_scores.shape[0]), :] = predicted_scores.cpu()
				tgt_lab[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, labels.shape[0])] = labels
				tgt_preds[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, predicted_scores.shape[0])] = predicted_scores.argmax(dim=1, keepdim=True).squeeze()#每个样本最有可能的预测索引
		# Compute uncertainty gradient
		tgt_scores = nn.Softmax(dim=1)(tgt_emb)  #预测得分转换为概率分布
		tgt_scores_delta = torch.zeros_like(tgt_scores) 
		tgt_scores_delta[torch.arange(len(tgt_scores_delta)), tgt_preds.long()] = 1   #.long()确保标签整形  对每个样本的预测类别
		# Uncertainty embedding
		badge_uncertainty = (tgt_scores-tgt_scores_delta)  #不确定性
		# Seed with maximum uncertainty example
		max_norm = row_norms(badge_uncertainty.cpu().numpy()).argmax() #计算不确定性向量每行的L2范数（各向量平方和的开放），找到范数最大的样本作为初始种子（即不确定性最高的样本）
		_, q_idxs = kmeans_plus_plus_opt(badge_uncertainty.cpu().numpy(), tgt_pen_emb.cpu().numpy(), n, init=[max_norm])  #使用初始种子聚类后选出最具代表性的样本索引
		return idxs_unlabeled[q_idxs]


from scipy.sparse import csr_matrix
@register_strategy('ProbCover')
class ProbCoverSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(ProbCoverSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.delta = 0.1  # 阈值 delta，用于判断两个节点之间是否连接(欧式距离小于 self.delta则为边)

	def construct_graph(self, features):
		print(f'定义边的阈值为{self.delta}')
		cuda_feats = torch.tensor(features).cuda()
		rows, cols = [], [] 							# rows 和 cols 分别表示边的起点和终点
		for i in tqdm(range(len(features))):
			cur_feats = cuda_feats[i:i+1]
			dist = torch.cdist(cur_feats, cuda_feats).cpu().numpy().flatten() # 计算当前节点与所有其他节点的距离
			mask = dist < self.delta			# 使用 mask 筛选出距离小于 self.delta 的节点
			rows.extend([i] * np.sum(mask))		# 添加节点起点和终点信息
			cols.extend(np.where(mask)[0].tolist())

		data = np.ones(len(rows), dtype=np.int8)	# 表示边的权重为 1
		graph_matrix = csr_matrix((data, (rows, cols)), shape=(len(features), len(features)))
		print(f'构造得到边的数量{graph_matrix.nnz}')
		return graph_matrix

	def query(self, n, logger, round_now):
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标注样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标注样本索引
		train_sampler = ActualSequentialSampler(self.train_idx[np.arange(len(self.train_idx))])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=self.args.batch_size, drop_last=False)
		self.model.eval()

		# 提取特征
		features_list = []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				labels = data['label'].squeeze().to(self.device)
				features, _, _, _ = self.model(self.args, data, self.device)
				features_list.append(features.cpu().numpy())

		features = np.concatenate(features_list, axis=0)
		graph_matrix = self.construct_graph(features)

		# 初始化已覆盖样本集合
		covered_samples = set(idxs_labeled)
		selected_idxs = []

		for i in tqdm(range(n), ncols=100):
			# 计算每个未标注样本的覆盖度（出度）
			degrees = np.array(graph_matrix[:, list(idxs_unlabeled)].sum(axis=1)).flatten()
			# 选择覆盖度最高的样本
			selected_idx = idxs_unlabeled[np.argmax(degrees)]
			selected_idxs.append(selected_idx)

			# 更新已覆盖样本集合
			new_covered_samples = graph_matrix[selected_idx].nonzero()[1]
			covered_samples.update(new_covered_samples)

			# 更新未标注样本集合
			idxs_unlabeled = np.setdiff1d(idxs_unlabeled, selected_idx)

		return selected_idxs

# @register_strategy('ProbCover')
# class ProbCoverSampling(SamplingStrategy):
#     def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
#         super(ProbCoverSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)

#     def query(self, n, logger, round_now):
#         # 构建图
#         def construct_graph(_all_embds):
#             d = _all_embds.shape[1]  # 特征维度
#             index = faiss.IndexHNSWFlat(d, 32)  # 初始化 HNSW 索引，32是M的值,32表示每个节点的最大连接数
#             index.hnsw.efConstruction = 200  # 设置 efConstruction 参数，表示每个节点搜索邻居时的候选范围大小（搜索深度）
#             index.add(_all_embds)  # 添加特征向量到索引

#             # 搜索每个样本的近邻
#             k = 20  # 搜索近邻的数量
#             D, I = index.search(_all_embds, k)  # D 是距离，I 是近邻索引

#             # 构建边信息
#             edges = []
#             for i in range(len(_all_embds)):
#                 for j in I[i, 1:]:  # 最近的样本就是自身与自身，跳过自身从1开始取
#                     if j != i:
#                         edges.append((i, j))

#             graph_df = pd.DataFrame(edges, columns=['x', 'y'])  # x：表示边的起点节点 y：表示边的终点节点
#             return graph_df

#         idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标注样本索引
#         idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标注样本索引
#         train_sampler = ActualSequentialSampler(self.train_idx[np.arange(len(self.train_idx))])  # 获取已标记和未标记的数据信息
#         data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=self.args.batch_size, drop_last=False)
#         self.model.eval()

#         # 提取特征
#         features_list = []
#         with torch.no_grad():
#             for batch_idx, data in tqdm(enumerate(data_loader)):
#                 labels = data['label'].squeeze().to(self.device)
#                 features, _, _, _ = self.model(self.args, data, self.device)
#                 features_list.append(features.cpu().numpy())  # 这里得到的是所有样本的特征信息

#         # 拼接特征
#         features = np.concatenate(features_list, axis=0)
#         graph_df = construct_graph(features)

#         # 创建从全局索引到未标注样本索引的映射表
#         idx_to_unlabeled_idx = {idx: i for i, idx in enumerate(idxs_unlabeled)}

#         # 初始化覆盖概率
#         coverage_prob = np.zeros(len(idxs_unlabeled))  # 未标记样本的覆盖概率
#         for i in idxs_labeled:
#             neighbors = graph_df[graph_df['x'] == i]['y'].values
#             for neighbor in neighbors:
#                 if neighbor in idx_to_unlabeled_idx:
#                     coverage_prob[idx_to_unlabeled_idx[neighbor]] += 1  # 初始时，已标记样本的邻居覆盖概率加1

#         selected_idxs = []
#         for i in tqdm(range(n), ncols=100):
#             # 计算每个未标记样本的覆盖概率
#             prob = 1 / (coverage_prob + 1e-10)  # 避免除以零的情况，并确保覆盖概率越低的样本选择概率越高
#             prob /= prob.sum()  # 归一化概率

#             # 选择一个样本
#             selected_idx = np.random.choice(len(idxs_unlabeled), p=prob)
#             selected_idxs.append(idxs_unlabeled[selected_idx])

#             # 更新覆盖概率
#             neighbors = graph_df[graph_df['x'] == idxs_unlabeled[selected_idx]]['y'].values
#             for neighbor in neighbors:
#                 if neighbor in idx_to_unlabeled_idx:
#                     coverage_prob[idx_to_unlabeled_idx[neighbor]] += 1  # 新选择的样本的邻居覆盖概率加1

#         return selected_idxs

@register_strategy('HNSW')
class HNSWSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(HNSWSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)

	def query(self, n, logger, round_now):
		'''
		参数调优建议：
		数据量较小时（<100k）：M=16, ef_construction=200
		数据量较大时（>100k）：M=32, ef_construction=400
		查询时ef设置为n_neighbors的2-3倍
		'''
		def average_cosine_distance_hnsw(X, n_neighbors=20):
			# 初始化HNSW索引
			dim = X.shape[1]
			p = hnswlib.Index(space='cosine', dim=dim)  # 使用余弦相似度  欧几里得距离：'l2'  
			p.init_index(max_elements=len(X), ef_construction=200, M=16)
			
			# 添加数据点
			p.add_items(X)
			
			# 设置查询参数
			p.set_ef(50)  # 应大于n_neighbors  # 初始50
			
			# 查询并计算平均距离
			distances = []
			for i in range(len(X)):
				# 查询最近n_neighbors+1个（包括自己）
				labels, dists = p.knn_query(X[i], k=n_neighbors+1)
				
				# 排除自己，取最近的n_neighbors个
				nearest_dists = dists[0][1:]  # dists已经是1 - cosine_similarity
				avg_dist = np.mean(nearest_dists)
				distances.append(avg_dist)
			
			return np.array(distances)
		
		# 获取未标注样本的索引
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=self.args.batch_size, drop_last=False)
		self.model.eval()

		# 提取特征和标签
		embeddings = []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				labels = data['label'].squeeze().to(self.device)
				features, _, _, _ = self.model(self.args, data, self.device)
				embeddings.append(features)
		embeddings = torch.cat(embeddings) 
		embeddings = embeddings.cpu().numpy()          

		HNSW_distances = average_cosine_distance_hnsw(embeddings, n_neighbors=self.args.AL.HNSW_n_neighbors)
		HNSW_distances_sortidx = np.argsort(HNSW_distances)[::-1]	
		q_idxs = HNSW_distances_sortidx[:n]

		return idxs_unlabeled[q_idxs]
	

import faiss
@register_strategy('seals_uniform')
class SEALSUniformSampling(SamplingStrategy):
	"""
	SEALS with Entropy Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SEALSUniformSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标记样本索引

		# 提取嵌入表示
		def extract_embeddings(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu())
			return torch.cat(embeddings)

		# 提取未标记样本和已标记样本的嵌入
		embeddings_unlabeled = extract_embeddings(self.dset, idxs_unlabeled)
		embeddings_labeled = extract_embeddings(self.dset, idxs_labeled)

		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		
		index.add(embeddings_unlabeled.numpy())  # 添加未标记样本嵌入embeddings_unlabeled
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引

		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])

		return np.random.choice(candidate_idxs, n, replace=False)



import faiss
@register_strategy('seals_entropy')
class SEALSEntropySampling(SamplingStrategy):
	"""
	SEALS with Entropy Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SEALSEntropySampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标记样本索引

		# 提取嵌入表示
		def extract_embeddings(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu())
			return torch.cat(embeddings)

		# 提取未标记样本和已标记样本的嵌入
		embeddings_unlabeled = extract_embeddings(self.dset, idxs_unlabeled)
		embeddings_labeled = extract_embeddings(self.dset, idxs_labeled)

		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		
		index.add(embeddings_unlabeled.numpy())  # 添加未标记样本嵌入embeddings_unlabeled
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引

		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				
				# if batch_idx > 500 :			#调试用
				# 	break
				# data = data.to(self.device)
				labels = data['label']
				labels = labels.to(self.device)
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				all_log_probs.append(log_probs)

		all_probs = torch.cat(all_probs) # 多个batch拼接
		all_log_probs = torch.cat(all_log_probs)
		uncertainties = (all_probs*all_log_probs).sum(1)  # 每个样本的熵，熵值越高其预测越不确定 p*logp
		return candidate_idxs[uncertainties.sort()[1][:n]] # sort升序，这里是最不确定的样本（商最大，负）在前
	

import faiss
@register_strategy('seals_MLP')
class SEALSMLPSampling(SamplingStrategy):

	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SEALSMLPSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标记样本索引

		# 提取嵌入表示
		def extract_embeddings(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu())
			return torch.cat(embeddings)

		# 提取未标记样本和已标记样本的嵌入
		embeddings_unlabeled = extract_embeddings(self.dset, idxs_unlabeled)
		embeddings_labeled = extract_embeddings(self.dset, idxs_labeled)

		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		
		index.add(embeddings_unlabeled.numpy())  # 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)

	
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  
		# 选择不确定性最低的 n 个数据点的索引
		sorted_indices = torch.argsort(uncertainties)  # 升序排序
		selected_indices = candidate_idxs[sorted_indices[:n]]
		return selected_indices


import faiss
@register_strategy('seals_margin')
class SEALSMarginSampling(SamplingStrategy):
	"""
	SEALS with Entropy Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SEALSMarginSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标记样本索引

		# 提取嵌入表示
		def extract_embeddings(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu())
			return torch.cat(embeddings)

		# 提取未标记样本和已标记样本的嵌入
		embeddings_unlabeled = extract_embeddings(self.dset, idxs_unlabeled)
		embeddings_labeled = extract_embeddings(self.dset, idxs_labeled)

		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		
		index.add(embeddings_unlabeled.numpy())  # 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)

	
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  
		return candidate_idxs[uncertainties.sort()[1][:n]]


from torch.utils.data import DataLoader, Subset
@register_strategy('dal')
class DALSampling(SamplingStrategy):
	"""
	Discriminative Active Learning Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(DALSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.model = model
		self.args = args

	def query(self, n, logger, round_now):
		self.model.eval()
		# 获取未标注数据和已标注数据的索引
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]

		# 提取标签
		def extract_labels(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			y_labeleds = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					y_labeled = data['label']
					y_labeled = y_labeled.squeeze()  # 将labels从[32, 1]变为[32]
					y_labeleds.append(y_labeled)
				y_labeleds = torch.cat(y_labeleds, dim=0)
			return y_labeleds

		y_labels = extract_labels(self.dset, idxs_labeled)



		# # 获取已标注数据的标签
		# y_labeled = self.dset.y[idxs_labeled]

		# 训练判别模型并选择样本
		selected_indices = self._discriminative_active_learning(idxs_unlabeled, idxs_labeled, n)

		return selected_indices

	def _discriminative_active_learning(self, idxs_unlabeled, idxs_labeled, n):
		# 定义判别模型的参数
		num_iterations = 5
		unlabeled_factor = 10

		# 初始化判别模型
		discriminative_model = torch.nn.Linear(self.model.output_dim, 2).to(self.device)
		criterion = torch.nn.CrossEntropyLoss()
		optimizer = torch.optim.Adam(discriminative_model.parameters(), lr=0.001)

		# 准备训练数据
		labeled_dataset = Subset(self.dset, idxs_labeled)
		unlabeled_dataset = Subset(self.dset, idxs_unlabeled)

		# 采样未标注数据
		num_unlabeled_samples = min(len(idxs_labeled) * unlabeled_factor, len(idxs_unlabeled))
		unlabeled_indices = np.random.choice(len(idxs_unlabeled), num_unlabeled_samples, replace=False)
		unlabeled_dataset = Subset(unlabeled_dataset, unlabeled_indices)

		# 创建数据加载器
		labeled_loader = DataLoader(labeled_dataset, batch_size=32, shuffle=True)
		unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=32, shuffle=True)

		# 训练判别模型
		for epoch in range(num_iterations):
			for labeled_batch, unlabeled_batch in zip(labeled_loader, unlabeled_loader):
				# 获取数据
				# labels = data['label'].squeeze().to(self.device)

				labeled_data, labeled_labels = labeled_batch
				unlabeled_data, _ = unlabeled_batch

				# 创建判别标签
				labeled_labels = torch.zeros(len(labeled_data), dtype=torch.long).to(self.device)
				unlabeled_labels = torch.ones(len(unlabeled_data), dtype=torch.long).to(self.device)

				# 合并数据
				combined_data = torch.cat([labeled_data, unlabeled_data], dim=0)
				combined_labels = torch.cat([labeled_labels, unlabeled_labels], dim=0)

				# 前向传播
				combined_data = combined_data.to(self.device)
				combined_labels = combined_labels.to(self.device)
				features = self.model(combined_data)  # 使用主模型提取特征
				logits = discriminative_model(features)
				loss = criterion(logits, combined_labels)

				# 反向传播
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()

		# 使用判别模型选择样本
		unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=32, shuffle=False)
		all_probs = []
		with torch.no_grad():
			for data in unlabeled_loader:
				data = data[0].to(self.device)
				features = self.model(data)
				logits = discriminative_model(features)
				probs = F.softmax(logits, dim=1)[:, 1]  # 选择属于未标注数据的概率
				all_probs.append(probs.cpu())

		all_probs = torch.cat(all_probs)
		_, selected_indices = torch.topk(all_probs, n)

		# 将选中的索引映射回原始未标注数据的索引
		selected_indices = idxs_unlabeled[unlabeled_indices[selected_indices]]

		return selected_indices
	





import hnswlib
@register_strategy('AnchorAL')
class AnchorSubsampling(EntropySampling1):
	"""
	Anchor Subsampling Strategy
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, 
				base_query_strategy=None, num_anchors=400, k=50, 
				embed_kwargs={}, normalize=True, batch_size=32, balanced=False):
		super(AnchorSubsampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=balanced)
		self.base_query_strategy = base_query_strategy
		self.num_anchors = num_anchors
		self.k = k
		self.embed_kwargs = embed_kwargs
		self.normalize = normalize
		self.batch_size = batch_size

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]
		labeled_sampler = ActualSequentialSampler(self.train_idx[idxs_labeled])
		labeled_loader = DataLoader(self.dset, sampler=labeled_sampler, num_workers=0, batch_size=32, drop_last=False)
		y_labeleds = []
		for batch_idx, data in enumerate(tqdm(labeled_loader)):
		
			y_labeled = data['label']
			y_labeled = y_labeled.squeeze()  # 将labels从[32, 1]变为[32]
			y_labeleds.append(y_labeled)
		# y_labeleds = torch.cat(y_labeled) # 多个batch拼接
		y_labeleds = torch.cat(y_labeleds, dim=0)


		if n > len(idxs_unlabeled):
			return super(AnchorSubsampling, self).query(n, logger)

		embeddings = self._get_embeddings(self.train_idx) # 读取在所有样本的embedding
		if self.normalize:
			embeddings = F.normalize(embeddings, p=2, dim=1)

		indices_anchors = self._get_anchors(embeddings, idxs_labeled, y_labeleds)
		indices_subset = self._get_subset_indices(embeddings, idxs_unlabeled, indices_anchors, n)


		return indices_subset

	def _get_embeddings(self, indices):
		# 获取指定索引的嵌入向量
		data_loader = DataLoader(self.dset, sampler=ActualSequentialSampler(indices), 
								batch_size=self.batch_size, num_workers=0, drop_last=False)
		all_embeddings = []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				all_embeddings.append(features.cpu())
		return torch.cat(all_embeddings, dim=0)

	def _get_anchors(self, embeddings, idxs_labeled, y_labeled):
		# 为每个类别选择锚点
		num_classes = len(np.unique(y_labeled))
		anchors = []
		for c in range(num_classes):
			class_indices = idxs_labeled[y_labeled == c]
			class_embeddings = embeddings[class_indices]
			if len(class_indices) <= self.num_anchors:
				anchors.extend(class_indices)
			else:
				# 使用K-Means选择锚点
				centroids = self._kmeans_init(class_embeddings, self.num_anchors)
				anchors.extend(class_indices[centroids])
		return np.array(anchors)

	def _kmeans_init(self, embeddings, num_anchors):
		# K-Means++初始化
		n_samples = len(embeddings)
		indices = np.arange(n_samples)
		centroids = [np.random.choice(indices)]
		for _ in range(1, num_anchors):
			dists = np.linalg.norm(embeddings - embeddings[centroids[-1]], axis=1)
			probs = dists / dists.sum()
			new_centroid = np.random.choice(indices, p=probs)
			centroids.append(new_centroid)
		return np.array(centroids)
	
		
	def _get_subset_indices(self, embeddings, idxs_unlabeled, indices_anchors, n):
		# 初始化 HNSW 索引
		dim = embeddings.shape[1]  # 嵌入向量的维度
		
		# 创建 HNSW 索引
		p = hnswlib.Index(space='l2', dim=dim)  # 使用欧几里得距离
		p.init_index(max_elements=len(idxs_unlabeled), ef_construction=200, M=16)
		# 添加未标记样本的嵌入
		p.add_items(embeddings[idxs_unlabeled], idxs_unlabeled)
		# 为每个锚点选择最近邻
		anchor_embeddings = embeddings[indices_anchors] # 锚点的embedding
		nearest_indices = []

		for anchor_emb in anchor_embeddings:
			# 查询最近邻
			labels, distances = p.knn_query(anchor_emb.reshape(1, -1), k=self.k)
			nearest_indices.extend(labels.flatten())
					
		subset_indices = self.train_idx[np.array(nearest_indices)]
		unique_subset_indices = np.unique(subset_indices)
		# 如果子集大小小于采样大小，直接返回
		if len(unique_subset_indices) <= n:
			return unique_subset_indices
		# 否则，随机采样
		return np.random.choice(unique_subset_indices, size=n, replace=False)



	# 使用两两距离计算最近邻
	# def _get_subset_indices(self, embeddings, idxs_unlabeled, indices_anchors, n):
	# 	# 为每个锚点选择最近邻
	# 	anchor_embeddings = embeddings[indices_anchors]
	# 	unlabeled_embeddings = embeddings[idxs_unlabeled]

	# 	# 计算最近邻
	# 	distances = np.linalg.norm(unlabeled_embeddings[:, None] - anchor_embeddings, axis=2)
	# 	nearest_indices = np.argpartition(distances, axis=0, kth=self.k)[:self.k, :].flatten()
	# 	subset_indices = idxs_unlabeled[nearest_indices]

	# 	# 如果子集大小小于采样大小，直接返回
	# 	if len(subset_indices) <= n:
	# 		return subset_indices

	# 	# 否则，随机采样
	# 	return np.random.choice(subset_indices, size=n, replace=False)



from sklearn.neighbors import NearestNeighbors
from scipy.special import rel_entr
@register_strategy('contrastive_active_learning')
class ContrastiveActiveLearning(SamplingStrategy):
	"""
	Contrastive Active Learning selects instances whose k-nearest neighbours
	exhibit the largest mean Kullback-Leibler divergence.
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(ContrastiveActiveLearning, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500  # Number of nearest neighbors

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)

		all_embeddings, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, dim=1).cpu()
				all_probs.append(probs)
				all_embeddings.append(features.cpu())

		all_embeddings = torch.cat(all_embeddings).numpy()
		all_probs = torch.cat(all_probs).numpy()

		# 计算每个样本的 k-最近邻的平均 KL 散度
		nn_model = NearestNeighbors(n_neighbors=self.k, metric='euclidean')
		nn_model.fit(all_embeddings)
		distances, indices = nn_model.kneighbors(all_embeddings)

		kl_divergences = []
		for i in range(len(all_embeddings)):
			neighbors_probs = all_probs[indices[i]]
			avg_kl_div = np.mean([np.sum(rel_entr(neighbors_probs[j], all_probs[i])) for j in range(self.k)])
			kl_divergences.append(avg_kl_div)

		kl_divergences = np.array(kl_divergences)
		selected_indices = idxs_unlabeled[np.argsort(-kl_divergences)[:n]]  # 选择 KL 散度最大的样本

		return selected_indices
	


@register_strategy('seals_ID')
class SEALSIDSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SEALSIDSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		self.k = 500

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引
		idxs_labeled = np.arange(len(self.train_idx))[self.idxs_lb]  # 已标记样本索引

		# 提取嵌入表示
		def extract_embeddings(dset, idxs, batch_size=32):
			sampler = ActualSequentialSampler(idxs)
			data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in enumerate(tqdm(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu())
			return torch.cat(embeddings)

		# 提取未标记样本和已标记样本的嵌入
		embeddings_unlabeled = extract_embeddings(self.dset, idxs_unlabeled)
		embeddings_labeled = extract_embeddings(self.dset, idxs_labeled)

		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		
		index.add(embeddings_unlabeled.numpy())  # 添加未标记样本嵌入embeddings_unlabeled
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引

		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs, candidate_embeddings = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				
				# if batch_idx > 500 :			#调试用
				# 	break
				# data = data.to(self.device)
				labels = data['label']
				labels = labels.to(self.device)
				candidate_features, predicted_scores, _ , _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				all_log_probs.append(log_probs)
				# 计算已标注样本和候选样本之间的相似性来作为系数乘在entropy后
				candidate_embeddings.append(candidate_features.cpu())
		candidate_embeddings = torch.cat(candidate_embeddings)
		# 使用faiss进行最近邻搜索
		d = embeddings_labeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  # L2距离
		index.add(candidate_embeddings.numpy())  # 添加候选样本嵌入embeddings_unlabeled
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(embeddings_labeled.numpy(), self.k)  # 搜索最近邻，返回的是未标记样本的索引

		# 计算每个候选样本与整体已标注样本的相似性分数
		num_labeled_samples = embeddings_labeled.shape[0]
		num_candidate_samples = candidate_embeddings.shape[0]

		# 初始化相似性分数数组
		similarity_scores = np.zeros(num_candidate_samples)

		# 遍历每个候选样本
		for candidate_idx in tqdm(range(num_candidate_samples)):
			candidate_indices = np.where(I == candidate_idx)	# 找到该候选样本在最近邻中的所有索引
			candidate_distances = D[candidate_indices]			# 提取对应的距离
			
			# 使用平均距离的倒数作为相似性分数
			if len(candidate_distances) > 0:
				similarity_scores[candidate_idx] = 1.0 / np.mean(candidate_distances)

		# 对similarity_scores归一化
		min_score = np.min(similarity_scores)
		max_score = np.max(similarity_scores)
		normalized_scores = (similarity_scores - min_score) / (max_score - min_score)
				
		all_probs = torch.cat(all_probs) # 多个batch拼接
		all_log_probs = torch.cat(all_log_probs)
		uncertainties = (-all_probs*all_log_probs).sum(1)*normalized_scores  # 由于p*logp为负数，乘上符号变正，再乘上相似度分数，后续按降序排，选择相似度高的但不确定的样本
		sorted_indices = np.argsort(-uncertainties)[:n]		# 按降序排序并选择前 n 个索引
		selected_idxs = candidate_idxs[sorted_indices]	# 选择对应的未标记样本的索引
	
		return selected_idxs
	


@register_strategy('alpha_mix')
class AlphaMixSampling(MarginSampling1):
	"""
	AlphaMix Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(AlphaMixSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced)
		self.args = args  
		self.device = device  
		self.alpha_cap = 0.03125
		self.n_label = 2 # 类别数
		self.lb_true_label = None
		
	def query(self, n, logger, round_now):
		self.model.eval()
		print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		ulb_probs, ulb_embedding, _ = self._get_embeddings(idxs_unlabeled)			# 获取未标记数据的预测概率和嵌入向量
		_, lb_embedding, lb_true_label = self._get_embeddings(self.train_idx[self.idxs_lb])	# 获取已标记数据的嵌入向量
		self.lb_true_label = lb_true_label
		
		candidate_idxs, min_alphas = self.find_candidate_set(lb_embedding, ulb_embedding, ulb_probs, n)	# 找到候选样本
		candidate_positions = torch.where(candidate_idxs)[0].cpu().numpy()
		selected_local = self.sample(n, min_alphas[candidate_idxs].numpy())
		selected_idxs = candidate_positions[selected_local]

		# 如果候选样本数量不足，补充随机样本
		if len(selected_idxs) < n:
			remained = n - len(selected_idxs)
			remaining = np.setdiff1d(np.arange(len(idxs_unlabeled)), selected_idxs)
			selected_idxs = np.concatenate([
				selected_idxs,
				np.random.choice(remaining, remained, replace=False),
			])
		return idxs_unlabeled[selected_idxs]

	def _get_embeddings(self, indices):
		# 获取指定索引的嵌入向量
		data_loader = DataLoader(self.dset, sampler=ActualSequentialSampler(indices), 
								batch_size=self.batch_size, num_workers=0, drop_last=False)
		all_probs = []
		all_embeddings = []
		y_labeleds = []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				labels = data['label']
				labels = labels.squeeze()  # 将labels从[32, 1]变为[32]

				embeddings, predicted_scores, _, _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				all_probs.append(probs)
				all_embeddings.append(embeddings.cpu())
				y_labeleds.append(labels)

		y_labeleds = torch.cat(y_labeleds, dim=0)
		all_probs = torch.cat(all_probs)
		all_embeddings = torch.cat(all_embeddings)
		return all_probs, all_embeddings, y_labeleds
		
	def find_candidate_set(self, lb_embedding, ulb_embedding, ulb_probs, n):
		"""
		找到候选样本
		"""
		unlabeled_size = ulb_embedding.size(0)
		embedding_size = ulb_embedding.size(1)

		min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)	# 初始化每个未标记的alphas=1
		candidate_idxs = torch.zeros(unlabeled_size, dtype=torch.bool)	# 初始化候选样本索引为False

		alpha_cap = 0.
		while alpha_cap < 1.0:					# 逐步增加 alpha_cap，找到那些在混合嵌入空间中可能导致预测结果改变的未标记样ben
			alpha_cap += self.alpha_cap

			# # 找到在当前alpha_cap下可能导致预测结果改变的样本
			tmp_pred_change, tmp_min_alphas = self.find_alpha_set(
				lb_embedding, ulb_embedding, ulb_probs, alpha_cap=alpha_cap)

			is_changed = min_alphas.norm(dim=1) >= tmp_min_alphas.norm(dim=1)

			min_alphas[is_changed] = tmp_min_alphas[is_changed]
			candidate_idxs += tmp_pred_change

			print('With alpha_cap set to %f, number of inconsistencies: %d' % (alpha_cap, int(tmp_pred_change.sum().item())))

			if candidate_idxs.sum() > n:
				break

		return candidate_idxs, min_alphas

	def find_alpha_set(self, lb_embedding, ulb_embedding, ulb_probs, alpha_cap):
		"""
		找到每个未标记样本的最小alpha值
		"""
		unlabeled_size = ulb_embedding.size(0)
		embedding_size = ulb_embedding.size(1)

		min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)	# 初始化每个未标记样本的最小alpha值为1
		pred_change = torch.zeros(unlabeled_size, dtype=torch.bool)		# 初始化预测变化标志为False

		for i in range(self.n_label):
			emb = lb_embedding[self.lb_true_label == i]		# 选择属于类别i的已标记样本嵌入
			if emb.size(0) == 0:			# 如果某个类别没有已标记样本则使用所有已标记样本的嵌入
				emb = lb_embedding
			anchor_i = emb.mean(dim=0).view(1, -1).repeat(unlabeled_size, 1)	# 相当于计算当前类别的所有已标注样本的特征均值, 作为一个已标记样本与其他样本比较

			alpha = self.generate_alpha(unlabeled_size, embedding_size, alpha_cap)
			embedding_mix = (1 - alpha) * ulb_embedding + alpha * anchor_i  # 得到混合特征
			
			out = self.model.classify_input_f3(embedding_mix.to(self.device))	# 得到混合特征的预测结果
			softmax_out = F.softmax(out, dim=1)  # 按样本维度做 softmax
			softmax_out = softmax_out.detach().cpu()
			pc = softmax_out.argmax(dim=1) != ulb_probs.argmax(dim=1) 	# 表示每个未标记样本的预测结果是否发生了变化

			alpha[~pc] = 1.				# 将没有发生变化的样本的alpha置为1
			pred_change[pc] = True		# 变化标志位变True
			is_min = min_alphas.norm(dim=1) > alpha.norm(dim=1)	# 比较每个未标记样本的最小 alpha 值的范数与当前生成的 alpha 值的范数
			min_alphas[is_min] = alpha[is_min]

		return pred_change, min_alphas

	def generate_alpha(self, size, embedding_size, alpha_cap):
		"""
		为每个未标记样本生成一个随机的 alpha 值
		"""
		alpha = torch.normal(
			mean=alpha_cap / 2.0,	# 指定生成的随机数的均值
			std=alpha_cap / 2.0,	# 指定生成的随机数的标准差
			size=(size, embedding_size))

		alpha[torch.isnan(alpha)] = 1

		return self.clamp_alpha(alpha, alpha_cap)

	def clamp_alpha(self, alpha, alpha_cap):
		"""
		限制alpha值 限制在 [1e-8, alpha_cap] 的范围内
		"""
		return torch.clamp(alpha, min=1e-8, max=alpha_cap)

	def sample(self, n, feats):
		"""
		从候选样本中采样
		"""
		feats = feats.numpy()
		cluster_learner = KMeans(n_clusters=n)
		cluster_learner.fit(feats)

		cluster_idxs = cluster_learner.predict(feats)
		centers = cluster_learner.cluster_centers_[cluster_idxs]
		dis = (feats - centers) ** 2
		dis = dis.sum(axis=1)
		return np.array(
			[np.arange(feats.shape[0])[cluster_idxs == i][dis[cluster_idxs == i].argmin()] for i in range(n) if
			(cluster_idxs == i).sum() > 0])
	


from collections import Counter
@register_strategy('REAL')
class REALSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(REALSampling, self).__init__(dset, train_idx, model, device, args, certainty_set)
		self.ncentroids = 80 # 原文参数， 后续kmeans聚类数量

	def query(self, n, logger, round_now):
		print("查询时的模型参数：{}".format(self.model.state_dict()['out.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False, shuffle=False)
		self.model.eval()

		embeddings, all_scores = [], []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				embeddings.append(features)
				probs = F.softmax(predicted_scores, 1).to('cpu') 
				all_scores.append(probs) 
		embeddings = torch.cat(embeddings)
		embeddings = embeddings.cpu().numpy()
		unlabeled_pred = torch.cat(all_scores).cpu().numpy()

		entropy = self.compute_entropy(unlabeled_pred)# 计算预测概率的熵，越大越不确定

		d = embeddings.shape[-1]
		ncentroids = self.ncentroids
		kmeans = faiss.Clustering(int(d), ncentroids)		# 使用 faiss 进行 K-Means 聚类
		index = faiss.IndexFlatL2(d)
		kmeans.train(embeddings, index)
		centroid = faiss.vector_to_array(kmeans.centroids).reshape(ncentroids, -1)	# 获取聚类中心
		index.add(centroid)									# 将聚类中心添加到索引中
		D, I = index.search(embeddings, 1)					# 搜索每个样本最近的聚类中心，返回每个样本的聚类分配
		I = I.flatten()  # Cluster assignment for each sample

		# 选择代表性的错误样本
		sample_idx, save_idx = [], []
		for i in range(ncentroids):
			idx = (I == i)
			cnt = Counter()								# 统计每个聚类中每个类别的出现次数
			for z in np.argmax(unlabeled_pred[idx], axis=1):
				cnt[z] += 1
			lbl_freq = list(cnt.items())				# 按出现次数排序，找到出现次数最少的类别（少数类别）
			lbl_freq.sort(key=lambda x: x[1])
			minority = lbl_freq[0][0]					# 少数类别的标签
			sorted_idx = np.argsort(entropy[idx])[::-1]  # 按熵排序，优先选择不确定性高的样本
			idxs = np.arange(len(I))[idx][sorted_idx]	# 获取当前聚类中按熵排序的样本索引
			tmp = []
			j = 0
			while j < len(idxs) and len(tmp) < n // ncentroids:	# 遍历当前聚类中的样本，选择少数类别的样本，直到达到每个聚类的采样预算
				i1 = idxs[j]
				if np.argmax(unlabeled_pred[i1]) == minority:
					tmp.append(i1)
				j += 1
			sample_idx += tmp
		
		logger.info(f'代表性的错误样本量{len(sample_idx)}，当前轮预算{n}')

		# 处理剩余样本
		labeled = [False] * len(unlabeled_pred)
		for i in sample_idx:	# 遍历所有样本，选择未标记的样本，直到达到总采样预算
			labeled[i] = True

		i = 0
		while len(sample_idx) < n:
			j = np.argsort(entropy)[::-1][i] # 按照不确定分数采样， 直到达到总采样预算
			if not labeled[j]:
				sample_idx.append(j)
				labeled[j] = True
			i += 1

		# for i, lbl in enumerate(labeled):
		# 	if not lbl:
		# 		save_idx.append(i)

		return idxs_unlabeled[sample_idx]

	def compute_entropy(self, predictions):
		# 计算预测概率的熵，越大越不确定
		return -np.sum(predictions * np.log(predictions + 1e-10), axis=1)
	


from sklearn.metrics.pairwise import pairwise_distances
@register_strategy('Typiclust')
class TypiclustSampling(SamplingStrategy):
	"""
	Implements Typiclust active learning strategy.
	"""
	MIN_CLUSTER_SIZE = 5  # 最小聚类大小
	MAX_NUM_CLUSTERS = 200  # 最大聚类数量
	K_NN = 50  # 用于计算典型性的近邻数

	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(TypiclustSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device

	def calculate_typicality(self, features, k):
		"""
		计算样本在聚类中的典型性。负值表示典型性（越小越典型）
		"""
		dists = pairwise_distances(features, features)  	# 计算特征之间的成对距离
		np.fill_diagonal(dists, np.inf)  					# 将对角线元素设置为无穷大，避免自身距离为零
		kth_dists = np.partition(dists, k, axis=1)[:, k]  	# 找到每个样本的第 k 近邻的距离
		return -kth_dists  									# 返回负的第 k 近邻距离，负值表示典型性

	def query(self, n, logger, round_now):

		self.model.eval()
		train_sampler = ActualSequentialSampler(self.train_idx)
		data_loader = DataLoader(
			self.dset, sampler=train_sampler, num_workers=0,
			batch_size=self.batch_size, drop_last=False,
		)

		all_embeddings = []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				features, _, _, _ = self.model(self.args, data, self.device)
				all_embeddings.append(features.cpu())

		all_embeddings = torch.cat(all_embeddings).numpy()

		# 初始化聚类
		num_clusters = min(max(sum(self.idxs_lb) + n, 2), self.MAX_NUM_CLUSTERS)
		print(f'Clustering into {num_clusters} clusters.')
		kmeans = KMeans(n_clusters=num_clusters, random_state=42)
		cluster_labels = kmeans.fit_predict(all_embeddings)

		# 过滤和排序聚类
		cluster_ids, cluster_sizes = np.unique(cluster_labels, return_counts=True)
		cluster_labeled_counts = np.bincount(
			cluster_labels[self.idxs_lb], minlength=len(cluster_ids),
		)
		clusters_df = pd.DataFrame({
			'cluster_id': cluster_ids,
			'cluster_size': cluster_sizes,
			'existing_count': cluster_labeled_counts,
			'neg_cluster_size': -1 * cluster_sizes,
		})
		clusters_df = clusters_df[clusters_df.cluster_size > self.MIN_CLUSTER_SIZE]
		clusters_df = clusters_df.sort_values(['existing_count', 'neg_cluster_size'])
		if clusters_df.empty:
			idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
			return np.random.choice(idxs_unlabeled, n, replace=False)

		# 选择样本（返回训练池内下标）
		selected = []
		for i in tqdm(range(n)):
			cluster = clusters_df.iloc[i % len(clusters_df)].cluster_id
			indices = np.where(cluster_labels == cluster)[0]
			ulb_indices = indices[~self.idxs_lb[indices]]
			if len(ulb_indices) == 0:
				continue
			rel_feats = all_embeddings[ulb_indices]
			k = max(1, min(self.K_NN, len(ulb_indices) // 2))
			typicality = self.calculate_typicality(rel_feats, k)
			idx = ulb_indices[typicality.argmax()]
			assert not self.idxs_lb[idx], f"Sample {idx} has been selected."
			selected.append(idx)

		if len(selected) < n:
			idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
			remaining = np.setdiff1d(idxs_unlabeled, selected)
			selected.extend(
				np.random.choice(remaining, n - len(selected), replace=False).tolist()
			)
		return np.array(selected[:n], dtype=int)


@register_strategy('dropquery')
class DropquerySampling(SamplingStrategy):
	"""
	Implements Dropquery active learning strategy.
	"""

	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(DropquerySampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device
		# self.n_clusters = 50
	def query(self, n, logger, round_now):

		self.model.eval()  
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])  
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)  

		all_embs, all_probs, all_preds = [], [], []  
		with torch.no_grad(): 
			for batch_idx, data in enumerate(tqdm(data_loader)):
				labels = data['label'].to(self.device)  
				features, predicted_scores, _, _ = self.model(self.args, data, self.device) 

				probs = F.softmax(predicted_scores, 1).to('cpu') 
				preds = probs.argmax(dim=1)  
				all_probs.append(probs)  
				all_preds.append(preds) 
				all_embs.append(features) 

		all_embs = torch.cat(all_embs).cpu().numpy()  
		all_probs = torch.cat(all_probs).cpu().numpy() 
		all_preds = torch.cat(all_preds).cpu().numpy() 

		# 初始化过滤后的特征和索引列表
		filter_feat = []
		filter_idxs = []

		# 对每个样本进行特征扰动和不确定性评估
		for i in tqdm(range(all_embs.shape[0])):
			feat_one = all_embs[i]  						
			idx = idxs_unlabeled[i]  						
			pred = all_preds[i]  							
			num_zeroed = int(0.75 * feat_one.size)  		# 随机零化75%的特征作为扰动

			incon = 0  										
			for _ in range(3):  							# 对每个样本进行3次扰动
				feat_copy = copy.deepcopy(feat_one)  		
				indices = np.random.permutation(feat_copy.size)[:num_zeroed] 	 # 随机选择要零化的特征索引
				feat_copy[indices] = 0.0  										# 将选中的特征置为0
				feat_copy = torch.tensor(feat_copy, device=self.device).unsqueeze(0)  		
				tmp_scores = self.model.classify_input_f3(feat_copy.to(self.device))					# 得到混合特征的预测结果
				tmp_preds = F.softmax(tmp_scores, dim=1).argmax(dim=1)  					# 获取扰动后的预测结果
				if pred != tmp_preds.item():  												# 如果扰动后的预测结果与原始预测结果不同
					incon += 1
			if incon > 1:  # 如果3次扰动中有超过1次预测结果不同， 将该样本的嵌入向量加入过滤列表
				filter_feat.append(feat_one) 
				filter_idxs.append(idx)  

		# 使用 KMeans 聚类对过滤后的特征进行聚类
		model = KMeans(n_clusters=n)  	
		model.fit(filter_feat)  				# 对过滤后的特征进行聚类
		yhat = model.predict(filter_feat)  		# 获取每个样本的聚类标签

		# 初始化按聚类标签存储的特征和索引字典
		feats_dict = {}
		idxs_dict = {}

		# 按聚类标签存储特征和索引
		for i in range(len(filter_idxs)):
			idx = filter_idxs[i]
			feature = filter_feat[i]
			label = yhat[i]
			if label not in feats_dict:
				feats_dict[label] = []
				idxs_dict[label] = []
			feats_dict[label].append(feature)
			idxs_dict[label].append(idx)

		# 选择每个聚类中最具有代表性的样本
		select_idx_all = []
		for key in feats_dict:
			feats_per_classes = np.array(feats_dict[key])  		# 当前聚类的特征
			fully_GD_mean = np.mean(feats_per_classes, axis=0)  # 计算当前聚类的特征均值
			idxs_per_classes = np.array(idxs_dict[key])  		# 当前聚类的索引

			best_sim = -np.inf  # 初始化最佳相似度
			best_choice = None  # 初始化最佳选择
			for j in range(len(feats_per_classes)):
				select_feats_per_classes = feats_per_classes[j]  		# 当前样本的特征
				select_idxs_per_classes = idxs_per_classes[j]  			# 当前样本的索引
				sim = np.dot(select_feats_per_classes, fully_GD_mean)  	# 计算特征与均值的点积
				if sim > best_sim:  # 如果当前样本的相似度更高
					best_sim = sim
					best_choice = select_idxs_per_classes
			select_idx_all.append(best_choice)  	# 将最佳选择加入最终选择列表

		return select_idx_all 
	

	

import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_Margin')
class Birch_Knn_MarginSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_MarginSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.k = 10			# 仅初始化
		self.Lambda = 4		# 调节子池大小, 仅初始化
		self.clusters = 100	# 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n):
		embeddings = embeddings.numpy()
		self.clusters = n

		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()
		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			if len(cluster_samples) > 0:
				# 计算簇内样本的平均特征
				cluster_center = embeddings[cluster_samples].mean(axis=0)
				cluster_centers.append(cluster_center)
			else:
				# 如果某个簇没有分配到样本，则随机选择一个样本作为簇中心
				cluster_centers.append(embeddings[np.random.choice(len(embeddings))])
		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(combined_cluster, self.k)  			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])
		return candidate_idxs
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		all_embedding_cluster, all_num_cluster = self.faiss_KMeans_cluster(logger, all_embeddings, n)
		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# full_num_cluster = all_num_cluster + labeled_num_cluster
		# combined_cluster = np.concatenate((labeled_embedding_cluster, all_embedding_cluster), axis=0)

		#	 （已标记样本数/每轮预算） * N_K	
		N_K = (100 * np.sqrt( self.args.AL.total_budget / len(self.idxs_lb))) / self.Lambda
		self.k = int((sum(self.idxs_lb) / self.clusters ) * N_K) + 1


		candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, all_embedding_cluster, idxs_unlabeled)
		logger.info(f'得到候选子集{len(candidate_idxs)}个,k近邻数量{self.k}，聚类得到所有数据簇数{len(all_embedding_cluster)}')

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)

	
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  
		selected_id = candidate_idxs[uncertainties.sort()[1][:n]]

		return selected_id
	


	


import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uncertainty')
class Birch_Knn_Uncertainty_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		
		self.uncertain_sets = []  # 创建一个列表来保存所有的候选子集
		self.cluster_center_samples = []  # 创建一个列表来保存聚类中心样本
		self.uncertain_samples = []  # 创建一个列表来保存最终挑选的不确定样本

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			# path = f'{self.args.al_runs}_select_samples'
			uncertain_set = np.atleast_1d(idxs_unlabeled[neighbors_id])		#每个簇的子集范围
			self.uncertain_sets.append(uncertain_set)	

			selected_id_cluster = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_cluster), axis=0)
			self.cluster_center_samples.extend(selected_id_cluster)

		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)
		self.uncertain_samples.extend(selected_id_uncertain1)

		selected_samples_save_path = os.path.join(
			get_al_ckpt_dir(self.args, self.model_task), 'selected_samples', str(round_now)
		) + os.sep	
		if not os.path.exists(selected_samples_save_path):
			os.makedirs(selected_samples_save_path)

		np.save(f"{selected_samples_save_path}/uncertain_sets.npy", self.uncertain_sets)
		np.save(f"{selected_samples_save_path}/cluster_center_samples.npy", self.cluster_center_samples)
		np.save(f"{selected_samples_save_path}/uncertain_samples.npy", self.uncertain_samples)

		return final_selected_id


import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uncertainty_imbalance_v2')
class Birch_Knn_Uncertainty_imbalance_Sampling_v2(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_imbalance_Sampling_v2, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.imbalance_weight = 0.1  # 不平衡样本比重

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		# total_round = self.args.AL.num_rounds
		# balance = (total_round - round_now) / total_round 
		# self.clusters = max(int(n * balance), int(n // total_round))

		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		balance = (self.args.AL.num_rounds - round_now) / self.args.AL.num_rounds 
		self.clusters = max(int(n * balance), int(n // self.args.AL.num_rounds))

		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]

		# 筛选出 已标注样本中labels 为 1 的索引
		idxs_labels_1 = self.idxs_lb & (labels.numpy().flatten() == 1)
		# 获取值为 True 的索引
		true_indices = np.where(idxs_labels_1)[0]	
		# 使用这些索引从 probs 中提取对应的预测概率
		probs_labels_1 = probs[idxs_labels_1]	
		# 选择其中不确定最高的索引,数量由self.imbalance_weight衡量
		imbalance_num = int(min(n * self.imbalance_weight,  n - self.clusters))
		probs_labels_1_sorted, _ = probs_labels_1.sort(descending=True)	#按预测概率降序排序
		uncertainties_labels_1 = probs_labels_1_sorted[:, 0] - probs_labels_1_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertainty_labels_1 = true_indices[uncertainties_labels_1.sort()[1][:imbalance_num]]
		selected_feature_uncertainty_labels_1 = np.array(all_embeddings[selected_id_uncertainty_labels_1])
		# 在未标注池中找与selected_id_uncertainty_labels_1最接近的样本
		D_imbalance, I_imbalance, candidate_idxs_imbalance = self.select_candidate_samples(embeddings_unlabeled, selected_feature_uncertainty_labels_1, idxs_unlabeled, np.ones(imbalance_num).astype(int))


		final_selected_id = np.array([])
		for i in range(len(I_imbalance)):
			neighbors_id = I_imbalance[i]
			selected_id_imbalance = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_imbalance), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)
		imbalance_set = final_selected_id
		logger.info(f'得到不平衡子集{len(imbalance_set)}个')


		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到不平衡子集{len(imbalance_set)}个,已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id
	




import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uncertainty_imbalance_v1')
class Birch_Knn_Uncertainty_imbalance_Sampling_v1(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_imbalance_Sampling_v1, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.imbalance_weight = 0.2 

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now, compute_dynamic_k = False):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds
		balance = (total_round - round_now) / total_round 
		# 获取每个簇的样本数量
		if compute_dynamic_k:
			
			self.clusters = int(max(n * balance, n // total_round) * (1 - self.imbalance_weight))
			logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
			# 使用 faiss 实现 KMeans
			kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		else:
			self.clusters_label1 = int(min(max(n * balance,  n // total_round) * self.imbalance_weight , len(embeddings)))
			logger.info(f"第{round_now}轮聚类数量{self.clusters_label1} 个")
			# 使用 faiss 实现 KMeans
			kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters_label1 , niter=20, verbose=False)

		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		if compute_dynamic_k:
			self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)
		else:
			self.cluster_sample_counts_label1 = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		# counts = self.cluster_sample_counts.astype(np.float32)
		counts = np.concatenate((self.cluster_sample_counts, self.cluster_sample_counts_label1)).astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // 10 + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# 筛选出 labels 为 1 的索引
		idxs_labels_1 = self.idxs_lb & (labels.numpy().flatten() == 1)
		# 使用这些索引从 all_embeddings 中提取对应的嵌入向量
		embeddings_labels_1 = all_embeddings[idxs_labels_1]	


		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now, compute_dynamic_k = True)
		embedding_cluster_labels_1, num_cluster_labels_1 = self.faiss_KMeans_cluster(logger, embeddings_labels_1, n, round_now, compute_dynamic_k = False)
		combined_cluster = np.concatenate((embedding_cluster_labels_1, unlabeled_embedding_cluster), axis=0)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{num_cluster_labels_1 + unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertain1 = candidate_idxs[uncertainties.sort()[1][:remain_num]]
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id



import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uncertainty_fix')
class Birch_Knn_Uncertainty_fix_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_fix_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = 0.5
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertain1 = candidate_idxs[uncertainties.sort()[1][:remain_num]]
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id

# import torch.nn.functional as F
# from sklearn.metrics.pairwise import pairwise_distances	
# from sklearn.cluster import Birch
# import faiss
# @register_strategy('cluster_Knn_uncertainty')
# class Birch_Knn_Uncertainty_Sampling(SamplingStrategy):
# 	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
# 		super(Birch_Knn_Uncertainty_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
# 		self.args = args
# 		self.dset = dset
# 		self.device = device
# 		self.k = 10			# 仅初始化
# 		self.Lambda = 5	# 调节子池大小, 仅初始化
# 		self.clusters = 100	# 仅初始化

# 	def faiss_KMeans_cluster(self, logger, embeddings, n):
# 		embeddings = embeddings.numpy()
# 		self.clusters = max(n // self.Lambda , 50)
# 		# 使用 faiss 实现 KMeans
# 		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
# 		kmeans.train(embeddings)
# 		_, cluster_idxs = kmeans.index.search(embeddings, 1)
# 		cluster_idxs = cluster_idxs.flatten()
# 		# 获取每个簇的平均特征
# 		cluster_centers = []
# 		for i in range(kmeans.k):
# 			cluster_samples = np.where(cluster_idxs == i)[0]
# 			if len(cluster_samples) > 0:
# 				# 计算簇内样本的平均特征
# 				cluster_center = embeddings[cluster_samples].mean(axis=0)
# 				cluster_centers.append(cluster_center)
# 			else:
# 				# 如果某个簇没有分配到样本，则随机选择一个样本作为簇中心
# 				cluster_centers.append(embeddings[np.random.choice(len(embeddings))])
# 		cluster_centers = np.array(cluster_centers)
# 		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

# 		return cluster_centers, len(cluster_centers)

# 	def extract_feature(self, dset, idxs, batch_size=32):
# 		sampler = ActualSequentialSampler(idxs)
# 		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
# 		labels, embeddings, probs = [], [], []
# 		with torch.no_grad():
# 			for batch_idx, data in enumerate(tqdm(data_loader)):
# 				label = data['label']
# 				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
# 				prob = F.softmax(predicted_scores, 1).to('cpu')
# 				embeddings.append(features.cpu())
# 				labels.append(label.cpu())
# 				probs.append(prob)
# 		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

# 	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled):
# 		d = embeddings_unlabeled.shape[1]  # 嵌入维度
# 		index = faiss.IndexFlatL2(d)  							# L2距离
# 		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
# 		# D表示距离，I表示每个样本最近k个邻居的索引
# 		D, I = index.search(combined_cluster, self.k)  			# 搜索最近邻，返回的是未标记样本的索引
# 		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])
# 		return D, I, candidate_idxs
	
# 	def query(self, n, logger):
# 		self.model.eval()
# 		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

# 		# 提取未标记样本和已标记样本的嵌入
# 		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
# 		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
# 		probs_unlabeled = probs[~self.idxs_lb]
# 		embeddings_labeled = all_embeddings[self.idxs_lb]

# 		all_embedding_cluster, all_num_cluster = self.faiss_KMeans_cluster(logger, all_embeddings, n)
# 		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
# 		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n)

# 		self.k = int((sum(self.idxs_lb) / self.clusters) * np.sqrt(sum(self.idxs_lb) / n)) + 1
# 		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
# 		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled)
# 		logger.info(f'得到候选子集{len(candidate_idxs)}个,k近邻数量{self.k}，聚类得到所有数据簇数{unlabeled_num_cluster}')
		
# 		final_selected_id = np.array([])
# 		for i in range(len(I)):
# 			neighbors_id = I[i]
# 			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
# 			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
# 		final_selected_id = np.unique(final_selected_id).astype(int)

# 		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
# 		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
# 		remain_num = n - len(final_selected_id)

# 		# 计算候选样本的熵
# 		candidate_sampler = ActualSequentialSampler(candidate_idxs)
# 		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
# 		all_log_probs, all_probs = [], []
# 		with torch.no_grad():
# 			for batch_idx, data in enumerate(tqdm(candidate_loader)):
# 				labels = data['label']
# 				labels = labels.to(self.device)
# 				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
# 				probs = F.softmax(predicted_scores, 1).to('cpu')
# 				log_probs = torch.log(probs)
# 				all_probs.append(probs)
# 				# all_log_probs.append(log_probs)
# 		all_probs = torch.cat(all_probs)	
# 		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
# 		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
# 		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
# 		selected_id_uncertain1 = candidate_idxs[uncertainties.sort()[1][:remain_num]]
# 		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

# 		# final_selected_id = np.unique(final_selected_id).astype(int)
# 		# self.idxs_lb[final_selected_id] = True  # 标记为已选择
# 		# idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 更新未标记样本索引
# 		# remain_num = n - len(final_selected_id)

# 		# if remain_num > 0:
# 		# 	random_select = np.random.choice(idxs_unlabeled, remain_num, replace=False)
# 		# 	final_selected_id = np.concatenate((final_selected_id, random_select), axis=0)

# 		return final_selected_id

# import torch.nn.functional as F
# from sklearn.metrics.pairwise import cosine_similarity
# from sklearn.metrics.pairwise import pairwise_distances	
# from sklearn.metrics import silhouette_score
# from sklearn.cluster import Birch
# import faiss
# @register_strategy('cluster_Knn_Margin')
# class Birch_Knn_MarginSampling(SamplingStrategy):
# 	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
# 		super(Birch_Knn_MarginSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
# 		self.args = args
# 		self.dset = dset
# 		self.device = device
# 		self.k = 10			# 仅初始化
# 		self.Lambda = 5		# 调节子池大小
# 		self.start_datanum = 0


# 	def faiss_KMeans_cluster(self, logger, embeddings, n):
# 		embeddings = embeddings.numpy()

# 		# 使用 faiss 实现 KMeans
# 		clusters = min(n, sum(self.idxs_lb)//self.Lambda)
# 		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = clusters , niter=20, verbose=False)
# 		kmeans.train(embeddings)
# 		_, cluster_idxs = kmeans.index.search(embeddings, 1)
# 		cluster_idxs = cluster_idxs.flatten()
# 		# 获取每个簇的平均特征
# 		cluster_centers = []
# 		for i in range(kmeans.k):
# 			cluster_samples = np.where(cluster_idxs == i)[0]
# 			if len(cluster_samples) > 0:
# 				# 计算簇内样本的平均特征
# 				cluster_center = embeddings[cluster_samples].mean(axis=0)
# 				cluster_centers.append(cluster_center)
# 			else:
# 				# 如果某个簇没有分配到样本，则随机选择一个样本作为簇中心
# 				cluster_centers.append(embeddings[np.random.choice(len(embeddings))])
# 		cluster_centers = np.array(cluster_centers)
# 		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

# 		return cluster_centers, len(cluster_centers)

# 	def Birch_cluster(self, logger, embeddings):
# 		embeddings = embeddings.numpy()
# 		threshold = 0.1
# 		# 使用BIRCH进行聚类
# 		birch = Birch(threshold=threshold, branching_factor=50, n_clusters=None)
# 		birch.fit(embeddings)
# 		birch_labels = birch.labels_
		
# 		# 获取类别中心样本
# 		unique_dbscan_labels = np.unique(birch_labels)
# 		num_cluster = len(unique_dbscan_labels)
# 		logger.info(f'返回Birch获得的聚类簇{num_cluster}个')

# 		cluster_centers = []
# 		for dbscan_label in unique_dbscan_labels:
# 			if dbscan_label == -1:  # 跳过噪声点
# 				continue
# 			cluster_samples = embeddings[birch_labels == dbscan_label]
# 			cluster_center = cluster_samples.mean(axis=0)
# 			cluster_centers.append(cluster_center)
# 		cluster_centers = np.array(cluster_centers)

# 		return cluster_centers, num_cluster

# 	def extract_feature(self, dset, idxs, batch_size=32):
# 		sampler = ActualSequentialSampler(idxs)
# 		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
# 		labels, embeddings, probs = [], [], []
# 		with torch.no_grad():
# 			for batch_idx, data in enumerate(tqdm(data_loader)):
# 				label = data['label']
# 				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
# 				prob = F.softmax(predicted_scores, 1).to('cpu')
# 				embeddings.append(features.cpu())
# 				labels.append(label.cpu())
# 				probs.append(prob)
# 		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

# 	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled):
# 		d = embeddings_unlabeled.shape[1]  # 嵌入维度
# 		index = faiss.IndexFlatL2(d)  							# L2距离
# 		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
# 		# D表示距离，I表示每个样本最近k个邻居的索引
# 		D, I = index.search(combined_cluster, self.k)  			# 搜索最近邻，返回的是未标记样本的索引
# 		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])
# 		return candidate_idxs
	
# 	def query(self, n, logger, round_now):
# 		self.model.eval()
# 		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

# 		# 提取未标记样本和已标记样本的嵌入
# 		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
# 		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
# 		embeddings_labeled = all_embeddings[self.idxs_lb]

# 		all_embedding_cluster, all_num_cluster = self.faiss_KMeans_cluster(logger, all_embeddings, n)
# 		labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
# 		full_num_cluster = all_num_cluster + labeled_num_cluster
# 		combined_cluster = np.concatenate((labeled_embedding_cluster, all_embedding_cluster), axis=0)

# 		# 移到GPU上预测
# 		# all_embedding_cluster_gpu = torch.from_numpy(all_embedding_cluster).float()
# 		# labeled_embedding_cluster_gpu = torch.from_numpy(labeled_embedding_cluster).float()
# 		# average_all_embedding = torch.mean(all_embedding_cluster_gpu, dim=0)
# 		# average_labeled_embedding = torch.mean(labeled_embedding_cluster_gpu, dim=0)

# 		# 计算两种聚类得到的簇中心特征预测概率之间的分布差异
# 		# all_cluster_out = self.model.classify_input_f3(average_all_embedding.to(self.device))	# 得到混合特征的预测结果
# 		# labeled_cluster_out = self.model.classify_input_f3(average_labeled_embedding.to(self.device))	# 得到混合特征的预测结果
# 		# all_cluster_softmax_out = F.softmax(all_cluster_out, dim=0) # 经过softmax后得到簇中心预测概率分布
# 		# labeled_cluster_softmax_out = F.softmax(labeled_cluster_out, dim=0) # 经过softmax后得到簇中心预测概率分布
# 		# all_cluster_softmax_out = all_cluster_softmax_out.detach().cpu()
# 		# labeled_cluster_softmax_out = labeled_cluster_softmax_out.detach().cpu()

# 		# # 计算 KL 散度
# 		# # !!! F.kl_div 的第一个参数必须是对数概率（log(p)），而不是概率本身。  kl_divergence值越大越不相似，越接近0越相似，取值范围为[0,正无穷]
# 		# kl_divergence = F.kl_div(labeled_cluster_softmax_out.log(), all_cluster_softmax_out, reduction='sum')
# 		# knn_balance = kl_divergence/(1 + kl_divergence)
# 		# # norm_kl_divergence = torch.min(torch.tensor(2.0), kl_divergence / self.kl_divergence)
# 		# # self.kl_divergence = kl_divergence
# 		# logger.info(f'norm_kl_divergence={knn_balance}')

# 		# 计算全部数据聚类簇中心和已标记数据聚类簇中心之前的分布差异作为Knn系数
# 		# knn_balance = 1+ (np.mean(-cosine_similarity(all_embedding_cluster, labeled_embedding_cluster)) + 1) / 2 # 将相似性分数区间变到1-2， knn_balance越小越相似
# 		# self.k = min(3000 , int((self.Lambda * n) // (knn_balance * all_num_cluster)))
# 		# self.k = int((self.Lambda * n) // (knn_balance * all_num_cluster))

# 		# B * Lambda = knn_balance * k * combined_cluster 
# 		# 当训练后期，多样性样本需求变小，knn_balance变小(相似度差异变小，相似度分数变高)，k近邻取值变大，开始侧重不确定性
# 		# 使用faiss进行最近邻搜索
# 		if 	self.start_datanum == 0:
# 			self.start_datanum = sum(self.idxs_lb)
# 		#	 （已标记样本数/每轮预算） * lambda	
# 		self.k = int((sum(self.idxs_lb)/n) * self.Lambda)
# 		candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, combined_cluster, idxs_unlabeled)
# 		logger.info(f'得到候选子集{len(candidate_idxs)}个,k近邻数量{self.k}，聚类得到所有数据簇数{combined_cluster}')
# 		#	 （已标记样本数/每轮预算） * lambda * sqrt（总预算 / （全部数据-总预算））
# 		# self.k = int((sum(self.idxs_lb)//n) * self.Lambda * (math.sqrt(self.args.AL.total_budget /(len(self.idxs_lb)-self.args.AL.total_budget))))
# 		# 	 （已标记样本数/每轮预算） * （每轮预算/启动样本数量） * lambda * 轮数
# 		# self.k = int((sum(self.idxs_lb) / self.start_datanum) * self.Lambda * self.args.AL.num_rounds)
# 		# 	 （已标记样本数/每轮预算） * （总预算/未标记样本数量） * lambda
# 		# 	 （已标记样本数/未标记样本数量） * 轮数 * lambda
# 		# self.k = int((sum(self.idxs_lb) / sum(~self.idxs_lb)) * self.Lambda * self.args.AL.num_rounds)
# 		# 	 （（所有数据/未标记样本数量）+ （已标记 / 每轮预算））  * lambda
# 		# self.k = int((len(self.idxs_lb) / sum(~self.idxs_lb) + ((sum(self.idxs_lb)) / n)) * self.Lambda) 


# 		# 计算候选样本的熵
# 		candidate_sampler = ActualSequentialSampler(candidate_idxs)
# 		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)

	
# 		all_log_probs, all_probs = [], []
# 		with torch.no_grad():
# 			for batch_idx, data in enumerate(tqdm(candidate_loader)):
# 				labels = data['label']
# 				labels = labels.to(self.device)
# 				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

# 				probs = F.softmax(predicted_scores, 1).to('cpu')
# 				log_probs = torch.log(probs)
# 				all_probs.append(probs)
# 				# all_log_probs.append(log_probs)
# 		all_probs = torch.cat(all_probs)	
# 		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
# 		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  
# 		selected_id = idxs_unlabeled[uncertainties.sort()[1][:n]]
# 		return selected_id





import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uniform')
class cluster_Knn_uniformSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(cluster_Knn_uniformSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余随机需要挑选数{remain_num}')

		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(np.random.choice(candidate_idxs, remain_num, replace=False))
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id

	




import torch.nn.functional as F
from sklearn.metrics.pairwise import pairwise_distances	
from sklearn.cluster import Birch
import faiss
@register_strategy('cluster_Knn_uncertainty_v2')
class Birch_Knn_Uncertainty_v2_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_v2_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.diversity_balance = 0.5

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		balance = max(self.diversity_balance, balance)
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		
		self.uncertain_sets = []  # 创建一个列表来保存所有的候选子集
		self.cluster_center_samples = []  # 创建一个列表来保存聚类中心样本
		self.uncertain_samples = []  # 创建一个列表来保存最终挑选的不确定样本

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			# path = f'{self.args.al_runs}_select_samples'
			uncertain_set = np.atleast_1d(idxs_unlabeled[neighbors_id])		#每个簇的子集范围
			self.uncertain_sets.append(uncertain_set)	

			selected_id_cluster = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_cluster), axis=0)
			self.cluster_center_samples.extend(selected_id_cluster)

		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)
		self.uncertain_samples.extend(selected_id_uncertain1)

		selected_samples_save_path = os.path.join(
			get_al_ckpt_dir(self.args, self.model_task), 'selected_samples', str(round_now)
		) + os.sep	
		if not os.path.exists(selected_samples_save_path):
			os.makedirs(selected_samples_save_path)

		np.save(f"{selected_samples_save_path}/uncertain_sets.npy", self.uncertain_sets)
		np.save(f"{selected_samples_save_path}/cluster_center_samples.npy", self.cluster_center_samples)
		np.save(f"{selected_samples_save_path}/uncertain_samples.npy", self.uncertain_samples)

		return final_selected_id


@register_strategy('SUAD_1')
class SUAD_1(SamplingStrategy):

	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SUAD_1, self).__init__(dset, train_idx, model, device, args, certainty_set)
		
		# 初始化确定性分数集合
		if certainty_set is None:
			self.certainty_set = self._initialize_certainty_set()
		
		# 采样参数
		self.minority_class_ratio = getattr(args.AL, 'minority_class_ratio', 0.1)  # 少数类样本比例
		self.diversity_method = getattr(args.AL, 'diversity_method', 'KMeans')  # 多样性采样方法
		self.kmeans_clusters = getattr(args.AL, 'KMeans_center_nums', 5)
		self.hnsw_neighbors = getattr(args.AL, 'HNSW_n_neighbors', 20)
		
	def _initialize_certainty_set(self):
		"""初始化确定性分数集合"""
		certainty_set_dtype = [
			('Positive_certainty_score', float), 
			('Uncertainty_score', float), 
			('Negative_certainty_score', float)
		]
		certainty_set = np.zeros(len(self.train_idx), dtype=certainty_set_dtype)
		certainty_set['Positive_certainty_score'] = 0
		certainty_set['Uncertainty_score'] = 0
		certainty_set['Negative_certainty_score'] = 0
		return certainty_set

	def _infer_minority_class_id(self, logger=None) -> int:
		"""根据已标注池中 0/1 比例，将样本更少的一类视为少数类。"""
		labeled_positions = np.where(self.idxs_lb)[0]
		if len(labeled_positions) == 0:
			minority_id = 1
			if logger:
				logger.info("尚无已标注样本，少数类默认按 class=1 处理")
			return minority_id

		train_sampler = ActualSequentialSampler(self.train_idx[labeled_positions])
		data_loader = DataLoader(
			self.dset, sampler=train_sampler, num_workers=0,
			batch_size=self.batch_size, drop_last=False,
		)
		labels = []
		with torch.no_grad():
			for data in data_loader:
				labels.append(data['label'].view(-1).cpu().numpy())
		labels = np.concatenate(labels).astype(int)
		count_0 = int(np.sum(labels == 0))
		count_1 = int(np.sum(labels == 1))
		if count_0 <= count_1:
			minority_id = 0
		else:
			minority_id = 1
		if logger:
			logger.info(
				f"已标注分布 class0={count_0}, class1={count_1} -> 少数类=class{minority_id}"
			)
		return minority_id

	
	def query(self, n, logger, AL_round=0, Pseudo_task=False):
		"""使用SUAD策略查询n个样本"""
		logger.info(f"=== SUAD_1 第{AL_round}轮查询: 选择{n}个样本 ===")
		
		# 未标记样本索引
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]

		# 提取特征和预测
		logger.info("提取特征")
		embeddings, predictions = self._extract_features_and_predictions(
			idxs_unlabeled, logger
		)
		
		# 计算不确定性分数
		logger.info("计算不确定分数")
		uncertainty_scores = self._calculate_uncertainty(
			predictions, logger
		)
		
		# 更新确定性分数并分类样本
		logger.info("按确定性分类样本")
		self._update_certainty_scores(idxs_unlabeled, uncertainty_scores)
		minority_class_id = self._infer_minority_class_id(logger)
		high_uncertainty_idx, minority_class_idx = self._categorize_samples(
			idxs_unlabeled, uncertainty_scores, predictions, minority_class_id, logger
		)
		
		# 选择不确定性和少数类样本
		logger.info("选择不确定性和少数类样本")
		selected_idx = self._select_uncertainty_and_minority_samples(
			high_uncertainty_idx, minority_class_idx, n, logger, al_round=AL_round
		)
		
		# 补充多样性样本
		logger.info("补充多样性样本")
		final_idx = self._add_diversity_samples(
			selected_idx, embeddings, idxs_unlabeled, n, logger, al_round=AL_round
		)
		
		self._log_selection_results(final_idx, idxs_unlabeled, logger)
		
		logger.info(f"SUAD_1 查询{len(final_idx)}个样本")
		
		# 确保final_idx是整数类型
		final_idx = final_idx.astype(int)
		
		# 伪标签支持
		if Pseudo_task:
			# 选择高置信度样本作为伪标签
			Pseudo_idx = self._select_pseudo_samples(
				idxs_unlabeled, predictions, n, minority_class_id, logger
			)
			logger.info(f"SUAD_1 选择{len(Pseudo_idx)}个伪标签样本")
			return idxs_unlabeled[final_idx], idxs_unlabeled[Pseudo_idx]
		else:
			return idxs_unlabeled[final_idx]
	
	def _extract_features_and_predictions(self, idxs_unlabeled, logger):
		"""从未标记样本中提取特征和预测"""
		# 为未标记样本创建数据加载器
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(
			self.dset, 
			sampler=train_sampler, 
			num_workers=0, 
			batch_size=self.batch_size, 
			drop_last=False, 
			shuffle=False
		)
		
		self.model.eval()
		embeddings, predictions = [], []
		
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader), desc="提取特征"):
				try:
					# 获取模型输出
					model_outputs = self.model(self.args, data, self.device)
					features = model_outputs[0]  # 特征嵌入
					predicted_scores = model_outputs[1]  # 预测分数
					
					embeddings.append(features.cpu())
					predictions.append(predicted_scores.cpu())
					
				except Exception as e:
					logger.error(f"处理批次{batch_idx}时出错: {e}")
					continue
		
		if len(embeddings) == 0:
			raise RuntimeError("未成功提取任何特征")
		
		# 合并所有批次
		embeddings = torch.cat(embeddings).numpy()
		predictions = torch.cat(predictions)
		
		logger.info(f"提取特征: {embeddings.shape}, 预测: {predictions.shape}")
		
		return embeddings, predictions
	
	def _calculate_uncertainty(self, predictions, logger):
		"""计算不确定性分数"""
		# 将预测转换为概率
		probs = F.softmax(predictions, dim=1)
		
		# 计算边际不确定性（前两个类别概率差）
		sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
		uncertainty_scores = 1.0 - (sorted_probs[:, 0] - sorted_probs[:, 1])  # 值越高越不确定
		
		logger.info(f"不确定性分数 - 均值: {uncertainty_scores.mean():.4f}, "
				f"标准差: {uncertainty_scores.std():.4f}")
		
		return uncertainty_scores
	
	def _update_certainty_scores(self, idxs_unlabeled, uncertainty_scores):
		"""更新确定性分数以跟踪样本选择历史"""

		# 定义分类阈值
		uncertainty_threshold_high = torch.quantile(uncertainty_scores, 0.85)  # 前15%最不确定
		uncertainty_threshold_low = torch.quantile(uncertainty_scores, 0.15)   # 后15%最确定
		
		# 分类样本
		high_uncertainty_mask = uncertainty_scores >= uncertainty_threshold_high
		low_uncertainty_mask = uncertainty_scores <= uncertainty_threshold_low
		medium_uncertainty_mask = ~(high_uncertainty_mask | low_uncertainty_mask)
		
		# 更新确定性分数
		self.certainty_set['Uncertainty_score'][idxs_unlabeled[high_uncertainty_mask]] += 1
		self.certainty_set['Positive_certainty_score'][idxs_unlabeled[low_uncertainty_mask]] += 1
		self.certainty_set['Negative_certainty_score'][idxs_unlabeled[medium_uncertainty_mask]] += 0.5
		
	
	def _categorize_samples(self, idxs_unlabeled, uncertainty_scores, predictions,
	                        minority_class_id, logger):
		"""将样本分类为高不确定性和潜在少数类样本"""
		# 获取高不确定性样本（最不确定的样本）
		n_uncertainty = int(len(idxs_unlabeled) * 0.05)  # 考虑前5%不确定样本
		uncertainty_sorted_idx = torch.argsort(uncertainty_scores, descending=True)
		high_uncertainty_idx = uncertainty_sorted_idx[:n_uncertainty].numpy()
		
		# 少数类检测：对当前推断的少数类取高置信预测
		probs = F.softmax(predictions, dim=1)
		minority_class_probs = probs[:, minority_class_id]
		minority_threshold = torch.quantile(minority_class_probs, 0.95)
		minority_class_idx = torch.where(minority_class_probs >= minority_threshold)[0].numpy()
		
		logger.info(f"高不确定性样本: {len(high_uncertainty_idx)}")
		logger.info(
			f"潜在少数类样本(class{minority_class_id}): {len(minority_class_idx)}"
		)
		
		return high_uncertainty_idx, minority_class_idx
	
	def _suad_nr_sampling_budgets(self, n, al_round, logger):
		"""按 ScaleAdapter 分配不确定性 / 多样性 / 伪标签预算。"""
		scale_adapter = getattr(self, 'scale_adapter', None)
		if scale_adapter is None:
			diversity_budget = min(self.kmeans_clusters, max(1, n // 3))
			return n - diversity_budget, diversity_budget, 0

		weights = scale_adapter.get_weights(al_round)
		w_unc = weights['w_unc']
		w_div = weights['w_div']
		w_pseudo = weights.get('w_pseudo', 0.0)
		total = w_unc + w_div + w_pseudo
		if total <= 0:
			w_unc, w_div, w_pseudo = 0.33, 0.34, 0.33
			total = 1.0
		uncertainty_budget = max(0, int(round(n * w_unc / total)))
		diversity_budget = max(0, int(round(n * w_div / total)))
		pseudo_budget = max(0, n - uncertainty_budget - diversity_budget)
		logger.info(
			f'ScaleAdapter(regime={scale_adapter.regime}, cycle={al_round}): '
			f'w_unc={w_unc:.2f}, w_div={w_div:.2f}, w_pseudo={w_pseudo:.2f} -> '
			f'预算 unc={uncertainty_budget}, div={diversity_budget}, pseudo={pseudo_budget}'
		)
		return uncertainty_budget, diversity_budget, pseudo_budget

	def _select_uncertainty_and_minority_samples(self, high_uncertainty_idx, minority_class_idx, n, logger,
	                                            al_round=0):
		"""优先选择不确定性样本，兼顾少数类样本"""
		uncertainty_budget, diversity_budget, _ = self._suad_nr_sampling_budgets(n, al_round, logger)
		selection_budget = uncertainty_budget
		self._diversity_budget_hint = diversity_budget
		
		# 确定包含多少少数类样本
		if hasattr(self.args.AL, 'imbalance_strategy') and self.args.AL.imbalance_strategy:
			minority_budget = min(
				len(minority_class_idx), 
				int(selection_budget * self.minority_class_ratio)
			)
			logger.info(f"使用不平衡策略: {minority_budget}个少数类样本")
		else:
			minority_budget = 0
			logger.info("不使用不平衡策略")
		
		uncertainty_budget = max(0, selection_budget - minority_budget)
		
		# 选择不确定性样本
		selected_uncertainty = high_uncertainty_idx[:uncertainty_budget]
		
		# 选择少数类样本（避免与不确定性样本重叠）
		if minority_budget > 0:
			# 移除不确定性和少数类样本间的重叠
			minority_no_overlap = np.setdiff1d(minority_class_idx, selected_uncertainty)
			selected_minority = minority_no_overlap[:minority_budget]
		else:
			selected_minority = np.array([])
		
		# 合并选择
		selected_idx = np.concatenate([selected_uncertainty, selected_minority])
		selected_idx = np.unique(selected_idx)
		
		logger.info(f"选择了{len(selected_uncertainty)}个不确定性样本, "
				f"{len(selected_minority)}个少数类样本")
		
		return selected_idx
	
	def _add_diversity_samples(self, selected_idx, embeddings, idxs_unlabeled, n, logger, al_round=0):
		"""使用KMeans或HNSW聚类添加多样性样本"""
		scale_adapter = getattr(self, 'scale_adapter', None)
		if scale_adapter is not None:
			self.kmeans_clusters = scale_adapter.get_kmeans_k(
				int(self.args.AL.total_budget / max(self.args.AL.num_rounds, 1))
			)
		remaining_budget = getattr(self, '_diversity_budget_hint', None)
		if remaining_budget is None:
			remaining_budget = n - len(selected_idx)
		else:
			remaining_budget = max(0, min(remaining_budget, n - len(selected_idx)))
		self._diversity_budget_hint = None
		
		if remaining_budget <= 0:
			return selected_idx
		
		# 获取剩余样本索引（尚未选择的）
		remaining_indices = np.setdiff1d(np.arange(len(embeddings)), selected_idx)
		
		if len(remaining_indices) == 0:
			logger.warning("没有剩余样本用于多样性选择")
			return selected_idx
		
		# 根据方法选择多样性样本
		if self.diversity_method == 'KMeans':
			diversity_idx = self._kmeans_diversity_sampling(
				embeddings[remaining_indices], remaining_budget, logger
			)
		elif self.diversity_method == 'HNSW':
			diversity_idx = self._hnsw_diversity_sampling(
				embeddings[remaining_indices], remaining_budget, logger
			)
		else:
			logger.warning(f"未知多样性方法: {self.diversity_method}, 使用随机采样")
			diversity_idx = np.random.choice(
				len(remaining_indices), 
				min(remaining_budget, len(remaining_indices)), 
				replace=False
			)
		
		# 映射回原始索引
		diversity_idx = remaining_indices[diversity_idx]
		
		# 与之前选择的样本合并
		final_idx = np.concatenate([selected_idx, diversity_idx])
		final_idx = np.unique(final_idx)
		
		# 确保返回整数类型
		final_idx = final_idx.astype(int)
		
		logger.info(f"使用{self.diversity_method}添加了{len(diversity_idx)}个多样性样本")
		
		return final_idx
	
	def _kmeans_diversity_sampling(self, embeddings, n_samples, logger):
		"""使用KMeans聚类进行多样性采样"""
		try:
			if len(embeddings) == 0 or n_samples == 0:
				return np.array([])
			
			# 确定聚类数量
			n_clusters = min(self.kmeans_clusters, len(embeddings), n_samples)
			
			if n_clusters <= 0:
				return np.array([])
			
			# 执行KMeans聚类
			kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
			cluster_labels = kmeans.fit_predict(embeddings)
			cluster_centers = kmeans.cluster_centers_
			
			# 计算每个聚类的样本数
			samples_per_cluster = n_samples // n_clusters
			extra_samples = n_samples % n_clusters
			
			selected_indices = []
			
			for cluster_id in range(n_clusters):
				# 获取该聚类中的样本
				cluster_mask = cluster_labels == cluster_id
				cluster_indices = np.where(cluster_mask)[0]
				
				if len(cluster_indices) == 0:
					continue
				
				# 计算到聚类中心的距离
				cluster_embeddings = embeddings[cluster_indices]
				center = cluster_centers[cluster_id]
				distances = np.linalg.norm(cluster_embeddings - center, axis=1)
				
				# 选择最接近中心的样本（最具代表性）
				n_select = samples_per_cluster + (1 if cluster_id < extra_samples else 0)
				n_select = min(n_select, len(cluster_indices))
				
				if n_select > 0:
					closest_indices = np.argsort(distances)[:n_select]
					selected_indices.extend(cluster_indices[closest_indices])
			
			return np.array(selected_indices)
			
		except Exception as e:
			logger.error(f"KMeans多样性采样错误: {e}")
			# 回退到随机采样
			return np.random.choice(len(embeddings), min(n_samples, len(embeddings)), replace=False)
	
	def _hnsw_diversity_sampling(self, embeddings, n_samples, logger):
		"""使用HNSW基于平均距离进行多样性采样"""
		try:
			if len(embeddings) == 0 or n_samples == 0:
				return np.array([])
			
			def calculate_average_distances(X, n_neighbors=None):
				if n_neighbors is None:
					n_neighbors = min(self.hnsw_neighbors, len(X) - 1)
				
				if n_neighbors <= 0:
					return np.ones(len(X))
				
				# 初始化HNSW索引
				dim = X.shape[1]
				index = hnswlib.Index(space='cosine', dim=dim)
				index.init_index(max_elements=len(X), ef_construction=200, M=16)
				index.add_items(X)
				index.set_ef(max(50, n_neighbors + 10))
				
				distances = []
				for i in range(len(X)):
					# 查询最近邻
					labels, dists = index.knn_query(X[i], k=min(n_neighbors + 1, len(X)))
					# 排除自身（第一个结果）并计算平均距离
					neighbor_dists = dists[0][1:] if len(dists[0]) > 1 else dists[0]
					avg_dist = np.mean(neighbor_dists) if len(neighbor_dists) > 0 else 0
					distances.append(avg_dist)
				
				return np.array(distances)
			
			# 计算所有样本的平均距离
			avg_distances = calculate_average_distances(embeddings)
			
			# 选择平均距离最大的样本（最多样化）
			diverse_indices = np.argsort(avg_distances)[::-1][:n_samples]
			
			return diverse_indices
			
		except Exception as e:
			logger.error(f"HNSW多样性采样错误: {e}")
			# 回退到随机采样
			return np.random.choice(len(embeddings), min(n_samples, len(embeddings)), replace=False)
	
	def _log_selection_results(self, final_idx, idxs_unlabeled, logger):
		"""记录样本选择的详细结果"""
		if len(final_idx) == 0:
			logger.warning("未选择任何样本!")
			return
		
		logger.info(f"选择结果:")
		logger.info(f"  总选择数: {len(final_idx)}")
	
	def update(self, idxs_lb):
		"""更新已标记样本索引"""
		self.idxs_lb = idxs_lb
	
	
	def _select_pseudo_samples(self, idxs_unlabeled, predictions, n, minority_class_id, logger):
		"""选择高置信度样本作为伪标签"""
		try:
			# 计算预测置信度
			probs = F.softmax(predictions, dim=1)
			max_probs, predicted_classes = torch.max(probs, dim=1)
			majority_class_id = 1 - minority_class_id
			
			# 设置置信度阈值
			confidence_threshold = 0.95
			high_confidence_mask = max_probs > confidence_threshold
			high_confidence_indices = torch.where(high_confidence_mask)[0]
			
			if len(high_confidence_indices) == 0:
				logger.warning("仍然没有高置信度样本，返回空数组")
				return np.array([])
			
			# 按推断的少数/多数类平衡选择
			minority_indices = high_confidence_indices[
				predicted_classes[high_confidence_indices] == minority_class_id
			]
			majority_indices = high_confidence_indices[
				predicted_classes[high_confidence_indices] == majority_class_id
			]
			
			# 每类最多选择 n 个样本
			max_per_class = max(1, n)
			
			selected_minority = minority_indices[:max_per_class] if len(minority_indices) > 0 else torch.tensor([])
			selected_majority = majority_indices[:max_per_class] if len(majority_indices) > 0 else torch.tensor([])
			
			# 合并选择的样本
			if len(selected_minority) > 0 and len(selected_majority) > 0:
				pseudo_indices = torch.cat([selected_minority, selected_majority])
			elif len(selected_minority) > 0:
				pseudo_indices = selected_minority
			elif len(selected_majority) > 0:
				pseudo_indices = selected_majority
			else:
				pseudo_indices = torch.tensor([])
			
			logger.info(
				f"伪标签: 少数类(class{minority_class_id})={len(selected_minority)}, "
				f"多数类(class{majority_class_id})={len(selected_majority)}"
			)
			
			return pseudo_indices.cpu().numpy()
			
		except Exception as e:
			logger.error(f"选择伪标签样本时出错: {e}")
			return np.array([])





