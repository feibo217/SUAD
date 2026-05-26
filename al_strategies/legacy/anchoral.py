"""AnchorAL subsampling strategy — extracted from sample.py L1427-1555."""

import numpy as np
import torch
import torch.nn.functional as F
import hnswlib
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..base import SamplingStrategy
from ..registry import register_strategy
from ..entropy import EntropySampling1
from utils import ActualSequentialSampler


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
