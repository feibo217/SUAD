"""SEALS sampling strategies — extracted from sample.py."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import faiss

from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy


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
