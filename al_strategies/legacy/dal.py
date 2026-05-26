"""Discriminative Active Learning (DAL) strategy — extracted from sample.py L1307-1419."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from ..base import SamplingStrategy
from ..registry import register_strategy
from utils import ActualSequentialSampler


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
