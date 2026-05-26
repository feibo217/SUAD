import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy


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
