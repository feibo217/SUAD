"""ProbCover sampling strategy — extracted from sample.py L872-931."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
