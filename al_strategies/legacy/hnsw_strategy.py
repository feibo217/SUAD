"""HNSW sampling strategy — extracted from sample.py L1006-1063."""

import numpy as np
import torch
import hnswlib
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
