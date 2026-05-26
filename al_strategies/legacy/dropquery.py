"""Dropquery sampling strategy — extracted from sample.py L2021-2118."""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import KMeans

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
