"""Cluster-KNN sampling strategies — extracted from sample.py."""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import KMeans
import faiss

from utils import ActualSequentialSampler, get_al_ckpt_dir
from .base import SamplingStrategy
from .registry import register_strategy


@register_strategy('cluster_Knn_Margin')
class Birch_Knn_MarginSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_MarginSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.k = 10			# 仅初始化
		self.Lambda = 4		# 调节子池大小, 仅初始化
		self.clusters = 100	# 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n):
		embeddings = embeddings.numpy()
		self.clusters = n

		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()
		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			if len(cluster_samples) > 0:
				# 计算簇内样本的平均特征
				cluster_center = embeddings[cluster_samples].mean(axis=0)
				cluster_centers.append(cluster_center)
			else:
				# 如果某个簇没有分配到样本，则随机选择一个样本作为簇中心
				cluster_centers.append(embeddings[np.random.choice(len(embeddings))])
		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引
		D, I = index.search(combined_cluster, self.k)  			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = np.unique(idxs_unlabeled[I.flatten()])
		return candidate_idxs
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		all_embedding_cluster, all_num_cluster = self.faiss_KMeans_cluster(logger, all_embeddings, n)
		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# full_num_cluster = all_num_cluster + labeled_num_cluster
		# combined_cluster = np.concatenate((labeled_embedding_cluster, all_embedding_cluster), axis=0)

		#	 （已标记样本数/每轮预算） * N_K	
		N_K = (100 * np.sqrt( self.args.AL.total_budget / len(self.idxs_lb))) / self.Lambda
		self.k = int((sum(self.idxs_lb) / self.clusters ) * N_K) + 1


		candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, all_embedding_cluster, idxs_unlabeled)
		logger.info(f'得到候选子集{len(candidate_idxs)}个,k近邻数量{self.k}，聚类得到所有数据簇数{len(all_embedding_cluster)}')

		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)

	
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:,1]  
		selected_id = candidate_idxs[uncertainties.sort()[1][:n]]

		return selected_id


@register_strategy('cluster_Knn_uncertainty')
class Birch_Knn_Uncertainty_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		
		self.uncertain_sets = []  # 创建一个列表来保存所有的候选子集
		self.cluster_center_samples = []  # 创建一个列表来保存聚类中心样本
		self.uncertain_samples = []  # 创建一个列表来保存最终挑选的不确定样本

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			# path = f'{self.args.al_runs}_select_samples'
			uncertain_set = np.atleast_1d(idxs_unlabeled[neighbors_id])		#每个簇的子集范围
			self.uncertain_sets.append(uncertain_set)	

			selected_id_cluster = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_cluster), axis=0)
			self.cluster_center_samples.extend(selected_id_cluster)

		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)
		self.uncertain_samples.extend(selected_id_uncertain1)

		selected_samples_save_path = os.path.join(
			get_al_ckpt_dir(self.args, self.model_task), 'selected_samples', str(round_now)
		) + os.sep	
		if not os.path.exists(selected_samples_save_path):
			os.makedirs(selected_samples_save_path)

		np.save(f"{selected_samples_save_path}/uncertain_sets.npy", self.uncertain_sets)
		np.save(f"{selected_samples_save_path}/cluster_center_samples.npy", self.cluster_center_samples)
		np.save(f"{selected_samples_save_path}/uncertain_samples.npy", self.uncertain_samples)

		return final_selected_id


@register_strategy('cluster_Knn_uncertainty_imbalance_v2')
class Birch_Knn_Uncertainty_imbalance_Sampling_v2(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_imbalance_Sampling_v2, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.imbalance_weight = 0.1  # 不平衡样本比重

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		# total_round = self.args.AL.num_rounds
		# balance = (total_round - round_now) / total_round 
		# self.clusters = max(int(n * balance), int(n // total_round))

		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		balance = (self.args.AL.num_rounds - round_now) / self.args.AL.num_rounds 
		self.clusters = max(int(n * balance), int(n // self.args.AL.num_rounds))

		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]

		# 筛选出 已标注样本中labels 为 1 的索引
		idxs_labels_1 = self.idxs_lb & (labels.numpy().flatten() == 1)
		# 获取值为 True 的索引
		true_indices = np.where(idxs_labels_1)[0]	
		# 使用这些索引从 probs 中提取对应的预测概率
		probs_labels_1 = probs[idxs_labels_1]	
		# 选择其中不确定最高的索引,数量由self.imbalance_weight衡量
		imbalance_num = int(min(n * self.imbalance_weight,  n - self.clusters))
		probs_labels_1_sorted, _ = probs_labels_1.sort(descending=True)	#按预测概率降序排序
		uncertainties_labels_1 = probs_labels_1_sorted[:, 0] - probs_labels_1_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertainty_labels_1 = true_indices[uncertainties_labels_1.sort()[1][:imbalance_num]]
		selected_feature_uncertainty_labels_1 = np.array(all_embeddings[selected_id_uncertainty_labels_1])
		# 在未标注池中找与selected_id_uncertainty_labels_1最接近的样本
		D_imbalance, I_imbalance, candidate_idxs_imbalance = self.select_candidate_samples(embeddings_unlabeled, selected_feature_uncertainty_labels_1, idxs_unlabeled, np.ones(imbalance_num).astype(int))


		final_selected_id = np.array([])
		for i in range(len(I_imbalance)):
			neighbors_id = I_imbalance[i]
			selected_id_imbalance = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_imbalance), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)
		imbalance_set = final_selected_id
		logger.info(f'得到不平衡子集{len(imbalance_set)}个')


		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到不平衡子集{len(imbalance_set)}个,已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id


@register_strategy('cluster_Knn_uncertainty_imbalance_v1')
class Birch_Knn_Uncertainty_imbalance_Sampling_v1(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_imbalance_Sampling_v1, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.imbalance_weight = 0.2 

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now, compute_dynamic_k = False):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds
		balance = (total_round - round_now) / total_round 
		# 获取每个簇的样本数量
		if compute_dynamic_k:
			
			self.clusters = int(max(n * balance, n // total_round) * (1 - self.imbalance_weight))
			logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
			# 使用 faiss 实现 KMeans
			kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		else:
			self.clusters_label1 = int(min(max(n * balance,  n // total_round) * self.imbalance_weight , len(embeddings)))
			logger.info(f"第{round_now}轮聚类数量{self.clusters_label1} 个")
			# 使用 faiss 实现 KMeans
			kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters_label1 , niter=20, verbose=False)

		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		if compute_dynamic_k:
			self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)
		else:
			self.cluster_sample_counts_label1 = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		# counts = self.cluster_sample_counts.astype(np.float32)
		counts = np.concatenate((self.cluster_sample_counts, self.cluster_sample_counts_label1)).astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // 10 + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# 筛选出 labels 为 1 的索引
		idxs_labels_1 = self.idxs_lb & (labels.numpy().flatten() == 1)
		# 使用这些索引从 all_embeddings 中提取对应的嵌入向量
		embeddings_labels_1 = all_embeddings[idxs_labels_1]	


		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now, compute_dynamic_k = True)
		embedding_cluster_labels_1, num_cluster_labels_1 = self.faiss_KMeans_cluster(logger, embeddings_labels_1, n, round_now, compute_dynamic_k = False)
		combined_cluster = np.concatenate((embedding_cluster_labels_1, unlabeled_embedding_cluster), axis=0)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{num_cluster_labels_1 + unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertain1 = candidate_idxs[uncertainties.sort()[1][:remain_num]]
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id


@register_strategy('cluster_Knn_uncertainty_fix')
class Birch_Knn_Uncertainty_fix_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_fix_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = 0.5
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		selected_id_uncertain1 = candidate_idxs[uncertainties.sort()[1][:remain_num]]
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id


@register_strategy('cluster_Knn_uniform')
class cluster_Knn_uniformSampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(cluster_Knn_uniformSampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			selected_id_uncertain = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain), axis=0)
		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余随机需要挑选数{remain_num}')

		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(np.random.choice(candidate_idxs, remain_num, replace=False))
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)

		return final_selected_id


@register_strategy('cluster_Knn_uncertainty_v2')
class Birch_Knn_Uncertainty_v2_Sampling(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(Birch_Knn_Uncertainty_v2_Sampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.args = args
		self.dset = dset
		self.device = device
		self.Lambda = self.args.AL.Lambda		# 调节子池大小, 仅初始化
		self.diversity_balance = 0.5

	def faiss_KMeans_cluster(self, logger, embeddings, n, round_now):
		embeddings = embeddings.numpy()
		total_round = self.args.AL.num_rounds

		balance = (total_round - round_now) / total_round 
		balance = max(self.diversity_balance, balance)
		self.clusters = max(int(n * balance), int(n // total_round))
		logger.info(f"第{round_now}轮聚类数量{self.clusters} 个")
		# 使用 faiss 实现 KMeans
		kmeans = faiss.Kmeans(d=embeddings.shape[1], k = self.clusters , niter=20, verbose=False)
		kmeans.train(embeddings)
		_, cluster_idxs = kmeans.index.search(embeddings, 1)
		cluster_idxs = cluster_idxs.flatten()

		# 获取每个簇的样本数量
		self.cluster_sample_counts = np.bincount(cluster_idxs, minlength=kmeans.k)

		# 获取每个簇的平均特征
		cluster_centers = []
		for i in range(kmeans.k):
			cluster_samples = np.where(cluster_idxs == i)[0]
			# 计算簇内样本的平均特征
			cluster_center = embeddings[cluster_samples].mean(axis=0)
			cluster_centers.append(cluster_center)

		cluster_centers = np.array(cluster_centers)
		logger.info(f"返回 KMeans 获得的聚类簇 {len(cluster_centers)} 个")

		return cluster_centers, len(cluster_centers)

	def compute_dynamic_k(self):
		"""根据簇样本数量动态计算k值"""
		counts = self.cluster_sample_counts.astype(np.float32)
		# 使用平均簇数作为最大k近邻
		k_max = int(np.mean(counts)) // self.Lambda
		k_min = k_max // self.Lambda + 1

		# 归一化（防止全零）
		min_count = np.min(counts) if len(counts) > 0 else 0
		max_count = np.max(counts) if len(counts) > 0 else 1

		normalized = (counts - min_count) / (max_count - min_count)
		
		# 非线性映射（三次函数增小簇权重）
		dynamic_ks = k_min + (normalized ** 0.5) * (k_max - k_min)
		return np.clip(dynamic_ks.astype(int), k_min, k_max)

	def extract_feature(self, dset, idxs, batch_size=32):
		sampler = ActualSequentialSampler(idxs)
		data_loader = DataLoader(dset, sampler=sampler, num_workers=0, batch_size=batch_size, drop_last=False)
		labels, embeddings, probs = [], [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				label = data['label']
				features, predicted_scores, _, _ = self.model(self.args, data, self.device)
				prob = F.softmax(predicted_scores, 1).to('cpu')
				embeddings.append(features.cpu())
				labels.append(label.cpu())
				probs.append(prob)
		return torch.cat(embeddings), torch.cat(labels), torch.cat(probs)

	def select_candidate_samples(self, embeddings_unlabeled, combined_cluster, idxs_unlabeled, dynamic_ks):
		d = embeddings_unlabeled.shape[1]  # 嵌入维度
		index = faiss.IndexFlatL2(d)  							# L2距离
		index.add(embeddings_unlabeled.numpy())  				# 添加未标记样本嵌入
		# D表示距离，I表示每个样本最近k个邻居的索引

		# 按最大k值统一搜索
		k_max = int(np.max(dynamic_ks))
		D, I = index.search(combined_cluster, k_max)			# 搜索最近邻，返回的是未标记样本的索引
		candidate_idxs = []
		for i in range(len(combined_cluster)):
			k = dynamic_ks[i]
			# 取前k个近邻
			valid_indices = I[i, :k]
			candidate_idxs.extend(idxs_unlabeled[valid_indices])

		return D, I, np.unique(candidate_idxs)
	
	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]  # 未标记样本索引

		# 提取未标记样本和已标记样本的嵌入
		all_embeddings, labels, probs = self.extract_feature(self.dset, self.train_idx)
		embeddings_unlabeled = all_embeddings[~self.idxs_lb]
		probs_unlabeled = probs[~self.idxs_lb]
		embeddings_labeled = all_embeddings[self.idxs_lb]

		# labeled_embedding_cluster, labeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_labeled, n)
		# 聚类并获取动态k值
		unlabeled_embedding_cluster, unlabeled_num_cluster = self.faiss_KMeans_cluster(logger, embeddings_unlabeled, n, round_now)
		dynamic_ks = self.compute_dynamic_k()

		# D表示距离，I表示每个样本最近k个邻居的索引(未标记样本索引)
		D, I, candidate_idxs = self.select_candidate_samples(embeddings_unlabeled, unlabeled_embedding_cluster, idxs_unlabeled, dynamic_ks)
		logger.info(f"动态k值分布 | 最小:{dynamic_ks.min()} 平均:{dynamic_ks.mean():.1f} 最大:{dynamic_ks.max()}")
		logger.info(f'得到候选子集{len(candidate_idxs)}个, 聚类得到所有数据簇数{unlabeled_num_cluster}')
		
		self.uncertain_sets = []  # 创建一个列表来保存所有的候选子集
		self.cluster_center_samples = []  # 创建一个列表来保存聚类中心样本
		self.uncertain_samples = []  # 创建一个列表来保存最终挑选的不确定样本

		final_selected_id = np.array([])
		for i in range(len(I)):
			neighbors_id = I[i]
			# path = f'{self.args.al_runs}_select_samples'
			uncertain_set = np.atleast_1d(idxs_unlabeled[neighbors_id])		#每个簇的子集范围
			self.uncertain_sets.append(uncertain_set)	

			selected_id_cluster = np.atleast_1d(idxs_unlabeled[neighbors_id[0]])	#选择与簇中心最近的样本
			final_selected_id = np.concatenate((final_selected_id, selected_id_cluster), axis=0)
			self.cluster_center_samples.extend(selected_id_cluster)

		final_selected_id = np.unique(final_selected_id).astype(int)

		# 直接返回 candidate_idxs 中不在 final_selected_id 中的元素
		candidate_idxs = np.setdiff1d(candidate_idxs, final_selected_id)
		remain_num = n - len(final_selected_id)
		logger.info(f'已得到簇中心最近样本{len(candidate_idxs)}， 剩余不确定需要挑选数{remain_num}')
		# 计算候选样本的熵
		candidate_sampler = ActualSequentialSampler(candidate_idxs)
		candidate_loader = DataLoader(self.dset, sampler=candidate_sampler, num_workers=0, batch_size=32, drop_last=False)
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(candidate_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				_, predicted_scores,  _ , _  = self.model(self.args, data, self.device)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				# all_log_probs.append(log_probs)
		all_probs = torch.cat(all_probs)	
		probs_sorted, idxs = all_probs.sort(descending=True)	#按预测概率降序排序
		uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
		# 不确定度最高的,概率差值越小不确定度越大（下面是升序排序）
		# atleast_1保证在一个样本时也能挑
		selected_id_uncertain1 = np.atleast_1d(candidate_idxs[uncertainties.sort()[1][:remain_num]])
		final_selected_id = np.concatenate((final_selected_id, selected_id_uncertain1), axis=0)
		self.uncertain_samples.extend(selected_id_uncertain1)

		selected_samples_save_path = os.path.join(
			get_al_ckpt_dir(self.args, self.model_task), 'selected_samples', str(round_now)
		) + os.sep	
		if not os.path.exists(selected_samples_save_path):
			os.makedirs(selected_samples_save_path)

		np.save(f"{selected_samples_save_path}/uncertain_sets.npy", self.uncertain_sets)
		np.save(f"{selected_samples_save_path}/cluster_center_samples.npy", self.cluster_center_samples)
		np.save(f"{selected_samples_save_path}/uncertain_samples.npy", self.uncertain_samples)

		return final_selected_id
