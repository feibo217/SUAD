"""Contrastive Active Learning (CAL) strategy — extracted from sample.py L1561-1604."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from scipy.special import rel_entr

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
