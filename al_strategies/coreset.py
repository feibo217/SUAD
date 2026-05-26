import faiss
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy

@register_strategy('Coreset')
class Coreset(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Coreset, self).__init__(dset, train_idx, model, device, args, certainty_set)

	def query(self, n, logger, round_now):
		if np.count_nonzero(self.idxs_lb) < 1:  # 初始化没标注，将就 uniform 启动一下
			# np.random.seed(42)  # 固定随机方法挑选的样本
			print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
			return np.random.choice(np.where(self.idxs_lb == 0)[0], n, replace=False)
		else:
			idxs_labeled = self.idxs_lb.copy()
			train_sampler = ActualSequentialSampler(self.train_idx[np.arange(len(self.train_idx))])  # 要同时获取已标记和未标记的数据信息
			data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
			self.model.eval()

			# Get embeddings
			embeddings = []
			with torch.no_grad():
				for batch_idx, data in tqdm(enumerate(data_loader)):
					features, _, _, _ = self.model(self.args, data, self.device)
					embeddings.append(features.cpu().numpy())
			embeddings = np.vstack(embeddings).astype(np.float32)  # 转换为 float32，faiss 要求
			# 从未标记样本中选择与已标记样本集合最远的样本
			selected_indices = []
			unlabeled_positions = np.where(~idxs_labeled)[0]
			for _ in tqdm(range(n), ncols=100):

				# k-center / greedy coreset：对每个未标注点，求到已标注集的最小距离，再取最大者
				d = embeddings.shape[1]
				index = faiss.IndexFlatL2(d)
				index.add(embeddings[idxs_labeled])
				distances, _ = index.search(embeddings[~idxs_labeled], k=1)
				ulb_local_idx = int(np.argmax(distances))  # 距已标注集最远的未标注样本
				global_idx = int(unlabeled_positions[ulb_local_idx])
				selected_indices.append(global_idx)
				# 更新已标记数据池
				idxs_labeled[global_idx] = True
				unlabeled_positions = np.where(~idxs_labeled)[0]
			return np.array(selected_indices, dtype=int)
