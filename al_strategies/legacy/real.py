"""REAL sampling strategy — extracted from sample.py L1860-1940."""

import numpy as np
import torch
import torch.nn.functional as F
import faiss
from collections import Counter
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
