import numpy as np
import torch
import faiss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy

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
