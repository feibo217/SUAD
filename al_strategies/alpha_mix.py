import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import SamplingStrategy
from .registry import register_strategy
from .margin import MarginSampling1
from utils import ActualSequentialSampler


@register_strategy('alpha_mix')
class AlphaMixSampling(MarginSampling1):
	"""
	AlphaMix Sampling
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(AlphaMixSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced)
		self.args = args  
		self.device = device  
		self.alpha_cap = 0.03125
		self.n_label = 2 # 类别数
		self.lb_true_label = None
		
	def query(self, n, logger, round_now):
		self.model.eval()
		print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		ulb_probs, ulb_embedding, _ = self._get_embeddings(idxs_unlabeled)			# 获取未标记数据的预测概率和嵌入向量
		_, lb_embedding, lb_true_label = self._get_embeddings(self.train_idx[self.idxs_lb])	# 获取已标记数据的嵌入向量
		self.lb_true_label = lb_true_label
		
		candidate_idxs, min_alphas = self.find_candidate_set(lb_embedding, ulb_embedding, ulb_probs, n)	# 找到候选样本
		candidate_positions = torch.where(candidate_idxs)[0].cpu().numpy()
		selected_local = self.sample(n, min_alphas[candidate_idxs].numpy())
		selected_idxs = candidate_positions[selected_local]

		# 如果候选样本数量不足，补充随机样本
		if len(selected_idxs) < n:
			remained = n - len(selected_idxs)
			remaining = np.setdiff1d(np.arange(len(idxs_unlabeled)), selected_idxs)
			selected_idxs = np.concatenate([
				selected_idxs,
				np.random.choice(remaining, remained, replace=False),
			])
		return idxs_unlabeled[selected_idxs]

	def _get_embeddings(self, indices):
		# 获取指定索引的嵌入向量
		data_loader = DataLoader(self.dset, sampler=ActualSequentialSampler(indices), 
								batch_size=self.batch_size, num_workers=0, drop_last=False)
		all_probs = []
		all_embeddings = []
		y_labeleds = []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				labels = data['label']
				labels = labels.squeeze()  # 将labels从[32, 1]变为[32]

				embeddings, predicted_scores, _, _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				all_probs.append(probs)
				all_embeddings.append(embeddings.cpu())
				y_labeleds.append(labels)

		y_labeleds = torch.cat(y_labeleds, dim=0)
		all_probs = torch.cat(all_probs)
		all_embeddings = torch.cat(all_embeddings)
		return all_probs, all_embeddings, y_labeleds
		
	def find_candidate_set(self, lb_embedding, ulb_embedding, ulb_probs, n):
		"""
		找到候选样本
		"""
		unlabeled_size = ulb_embedding.size(0)
		embedding_size = ulb_embedding.size(1)

		min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)	# 初始化每个未标记的alphas=1
		candidate_idxs = torch.zeros(unlabeled_size, dtype=torch.bool)	# 初始化候选样本索引为False

		alpha_cap = 0.
		while alpha_cap < 1.0:					# 逐步增加 alpha_cap，找到那些在混合嵌入空间中可能导致预测结果改变的未标记样ben
			alpha_cap += self.alpha_cap

			# # 找到在当前alpha_cap下可能导致预测结果改变的样本
			tmp_pred_change, tmp_min_alphas = self.find_alpha_set(
				lb_embedding, ulb_embedding, ulb_probs, alpha_cap=alpha_cap)

			is_changed = min_alphas.norm(dim=1) >= tmp_min_alphas.norm(dim=1)

			min_alphas[is_changed] = tmp_min_alphas[is_changed]
			candidate_idxs += tmp_pred_change

			print('With alpha_cap set to %f, number of inconsistencies: %d' % (alpha_cap, int(tmp_pred_change.sum().item())))

			if candidate_idxs.sum() > n:
				break

		return candidate_idxs, min_alphas

	def find_alpha_set(self, lb_embedding, ulb_embedding, ulb_probs, alpha_cap):
		"""
		找到每个未标记样本的最小alpha值
		"""
		unlabeled_size = ulb_embedding.size(0)
		embedding_size = ulb_embedding.size(1)

		min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)	# 初始化每个未标记样本的最小alpha值为1
		pred_change = torch.zeros(unlabeled_size, dtype=torch.bool)		# 初始化预测变化标志为False

		for i in range(self.n_label):
			emb = lb_embedding[self.lb_true_label == i]		# 选择属于类别i的已标记样本嵌入
			if emb.size(0) == 0:			# 如果某个类别没有已标记样本则使用所有已标记样本的嵌入
				emb = lb_embedding
			anchor_i = emb.mean(dim=0).view(1, -1).repeat(unlabeled_size, 1)	# 相当于计算当前类别的所有已标注样本的特征均值, 作为一个已标记样本与其他样本比较

			alpha = self.generate_alpha(unlabeled_size, embedding_size, alpha_cap)
			embedding_mix = (1 - alpha) * ulb_embedding + alpha * anchor_i  # 得到混合特征
			
			out = self.model.classify_input_f3(embedding_mix.to(self.device))	# 得到混合特征的预测结果
			softmax_out = F.softmax(out, dim=1)  # 按样本维度做 softmax
			softmax_out = softmax_out.detach().cpu()
			pc = softmax_out.argmax(dim=1) != ulb_probs.argmax(dim=1) 	# 表示每个未标记样本的预测结果是否发生了变化

			alpha[~pc] = 1.				# 将没有发生变化的样本的alpha置为1
			pred_change[pc] = True		# 变化标志位变True
			is_min = min_alphas.norm(dim=1) > alpha.norm(dim=1)	# 比较每个未标记样本的最小 alpha 值的范数与当前生成的 alpha 值的范数
			min_alphas[is_min] = alpha[is_min]

		return pred_change, min_alphas

	def generate_alpha(self, size, embedding_size, alpha_cap):
		"""
		为每个未标记样本生成一个随机的 alpha 值
		"""
		alpha = torch.normal(
			mean=alpha_cap / 2.0,	# 指定生成的随机数的均值
			std=alpha_cap / 2.0,	# 指定生成的随机数的标准差
			size=(size, embedding_size))

		alpha[torch.isnan(alpha)] = 1

		return self.clamp_alpha(alpha, alpha_cap)

	def clamp_alpha(self, alpha, alpha_cap):
		"""
		限制alpha值 限制在 [1e-8, alpha_cap] 的范围内
		"""
		return torch.clamp(alpha, min=1e-8, max=alpha_cap)

	def sample(self, n, feats):
		"""
		从候选样本中采样
		"""
		feats = feats.numpy()
		cluster_learner = KMeans(n_clusters=n)
		cluster_learner.fit(feats)

		cluster_idxs = cluster_learner.predict(feats)
		centers = cluster_learner.cluster_centers_[cluster_idxs]
		dis = (feats - centers) ** 2
		dis = dis.sum(axis=1)
		return np.array(
			[np.arange(feats.shape[0])[cluster_idxs == i][dis[cluster_idxs == i].argmin()] for i in range(n) if
			(cluster_idxs == i).sum() > 0])
