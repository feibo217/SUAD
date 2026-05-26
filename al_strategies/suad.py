import numpy as np
import hnswlib
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import SamplingStrategy
from .registry import register_strategy
from utils import ActualSequentialSampler


@register_strategy('SUAD')
class SUAD(SamplingStrategy):
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SUAD, self).__init__(dset, train_idx, model, device, args, certainty_set)

	def query(self, n, logger, Pseudo_task = False):
		positive_sum = 0
		ratio = 1

		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		if self.args.AL.Cold_start: 
			Cycle_now = (len(self.train_idx) - len(idxs_unlabeled)) // n
		else:
			Cycle_now = ((len(self.train_idx) - len(idxs_unlabeled))-self.args.AL.AL_START_DATA) // n


		# # 获取已标注数据的正负样本状况
		# if Cycle_now > 0:
		# 	train_sampler_labeled = ActualSequentialSampler(self.train_idx[self.idxs_lb])
		# 	labeled_loader = DataLoader(self.dset, batch_size=self.batch_size, sampler=train_sampler_labeled, num_workers=0, drop_last=False)
		# 	for batch_idx, data in tqdm(enumerate(labeled_loader)):
		# 		label = data['label'].squeeze()
		# 		positives = sum(label)
		# 	positive_sum = positive_sum + positives  # 这里正样本是少数类 和后边对应好
		# 	ratio = positive_sum / len(labeled_loader)	# 少数类样本在总标注数据中的比例

		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False, shuffle=False)
		self.model.eval()
		final_idx = np.array([], dtype=int)	# 初始化空的final_idx
		embeddings, all_scores, all_probs = [], [], []

		# 冷启动时不确定性还是多样性
		if Cycle_now == 0:			
			if self.args.AL.cold_start_strategy == 'uncertainty':  
				clusters = 0
			else:
				clusters = n

		else:
			clusters = self.args.AL.KMeans_center_nums
		cluster_nums = []
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):

				# if batch_idx > 500 :			#调试用
				# 	break

				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)
				embeddings.append(features)
				probs = F.softmax(predicted_scores, 1).to('cpu')
				all_probs.append(probs)

		embeddings = torch.cat(embeddings) 
		embeddings = embeddings.cpu().numpy()


		# 使用margin方法排序
		all_probs = torch.cat(all_probs)				# [0类(多数类)，1类(少数类)] 
		uncertainties = all_probs[:, 0] - all_probs[:,1]  	# 两个类别预测概率差，值为正代表偏向0类，值为负代表偏向1类，值越接近0不确定性越大
		uncertainties_abs = torch.abs(uncertainties)
		Positive_certainty_idx = uncertainties.sort(descending=True)[1][:int(len(idxs_unlabeled) * self.args.AL.certainty_range)]		 	# +, 0, -  	降序	
		Uncertainty_idx = uncertainties_abs.sort()[1][:int(len(idxs_unlabeled) * self.args.AL.uncertainty_range)]							# 在剩余样本的一定比例中挑选
		Negative_certainty_idx = uncertainties.sort()[1][:int(len(idxs_unlabeled) * self.args.AL.certainty_range)]							# -, 0, +	升序  	

		# self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] += (Cycle_now+1)*0.5		# 需要更新回全局索引
		# self.certainty_set['Uncertainty_score'][idxs_unlabeled[Uncertainty_idx]] += (Cycle_now+1)*0.5	
		# self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] += (Cycle_now+1)*0.5	

		self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] += 1		# 需要更新回全局索引
		self.certainty_set['Uncertainty_score'][idxs_unlabeled[Uncertainty_idx]] += 1
		self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] += 1
		
		update_positive_idx = np.where(self.certainty_set['Positive_certainty_score'][idxs_unlabeled] > self.args.AL.certainty_confidence)[0]		# 多数类确定集 返回当前未标注索引
		update_uncertainty_idx = np.where(self.certainty_set['Uncertainty_score'][idxs_unlabeled] > 0)[0]			# 不确定集
		update_negative_idx = np.where(self.certainty_set['Negative_certainty_score'][idxs_unlabeled] > self.args.AL.certainty_confidence)[0]		# 少数类确定集
		
		update_positive_idx_sortidx = np.argsort(self.certainty_set['Positive_certainty_score'][idxs_unlabeled[update_positive_idx]])[::-1]		# 多数类确定分数降序排序  [::-1] 反转索引
		update_uncertainty_idx_sortidx = np.argsort(self.certainty_set['Uncertainty_score'][idxs_unlabeled[update_uncertainty_idx]])[::-1]		# 不确定分数降序排序  [::-1] 反转索引
		update_negative_idx_sortidx = np.argsort(self.certainty_set['Negative_certainty_score'][idxs_unlabeled[update_negative_idx]])[::-1]		# 少数类确定分数降序排序  [::-1] 反转索引


		if Pseudo_task :
			# 使用伪标签策略,从第一轮冷启动之后开始
			# 使用伪标签策略,从第一轮冷启动之后开始
			# 使用伪标签策略,从第一轮冷启动之后开始
			# logger.info(f'使用伪标签策略')
			if self.args.AL.imbalance_strategy:
				logger.info(f'使用伪标签策略， 使用不平衡策略')
				# 每类伪标签的数量为每轮的预算
				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度 
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]
				
				if len(update_positive_idx_sortidx) > n//10:
					update_positive_idx_sortidx = update_positive_idx_sortidx[:n//10]

				Pseudo_idx = np.concatenate((update_negative_idx_sortidx, update_positive_idx_sortidx))
				# 选中的样本减少分数避免多次重复选择
				self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] -= 2		# 需要更新回全局索引
				self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] -= 2
				logger.info(f'少数类伪标签样本{len(update_negative_idx_sortidx)}个，多数类伪标签样本{len(update_positive_idx_sortidx)}个，共{len(Pseudo_idx)}个伪标签')

				max_length = n - clusters - n//10			# 确定不确定返回的数量，留一点给多样性和少数类，保证KMeans每个簇最少1个样本, 少数类数量定为每轮预算的十分之一
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				update_negative_idx = update_negative_idx[update_negative_idx_sortidx]
				combined_idx = np.concatenate((update_uncertainty_idx, update_negative_idx))		# 结合不确定和少数类的确定样本
				combined_idx = np.unique(combined_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个，少数类样本{len(update_negative_idx)}个，共{len(combined_idx)}个')


			else:
				logger.info(f'使用伪标签策略， 不使用不平衡策略')
				# 每类伪标签的数量为每轮的预算
				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度 
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]
				
				if len(update_positive_idx_sortidx) > n//10:
					update_positive_idx_sortidx = update_positive_idx_sortidx[:n//10]

				Pseudo_idx = np.concatenate((update_negative_idx_sortidx, update_positive_idx_sortidx))
				# 选中的样本减少分数避免多次重复选择
				self.certainty_set['Positive_certainty_score'][[idxs_unlabeled[Positive_certainty_idx]]] -= 2		# 需要更新回全局索引
				self.certainty_set['Negative_certainty_score'][idxs_unlabeled[Negative_certainty_idx]] -= 2
				logger.info(f'少数类伪标签样本{len(update_negative_idx_sortidx)}个，多数类伪标签样本{len(update_positive_idx_sortidx)}个，共{len(Pseudo_idx)}个伪标签')

				max_length = n - clusters 			# 确定不确定返回的数量，留一点给多样性，保证KMeans每个簇最少1个样本
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				combined_idx = np.unique(update_uncertainty_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个')

			
		else:
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# 不使用伪标签策略，返回不确定样本 + 少量确定样本
			# logger.info(f'不使用伪标签策略')
			if self.args.AL.imbalance_strategy:
				logger.info(f'不使用伪标签策略， 使用不平衡策略')
				max_length = n - clusters - n//10			# 确定不确定返回的数量，留一点给多样性和少数类，保证KMeans每个簇最少1个样本, 少数类数量定为每轮预算的十分之一
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				if len(update_negative_idx_sortidx) > n//10:			# 确定样本（少数）的最大长度
					update_negative_idx_sortidx = update_negative_idx_sortidx[:n//10]

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				update_negative_idx = update_negative_idx[update_negative_idx_sortidx]
				combined_idx = np.concatenate((update_uncertainty_idx, update_negative_idx))		# 结合不确定和少数类的确定样本
				combined_idx = np.unique(combined_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个，少数类样本{len(update_negative_idx)}个，共{len(combined_idx)}个')


			# 不使用伪标签策略，只返回不确定样本 
			# 不使用伪标签策略，只返回不确定样本 
			# 不使用伪标签策略，只返回不确定样本 
			else:
				logger.info(f'不使用伪标签策略， 不使用不平衡策略')
				max_length = n - clusters 			# 确定不确定返回的数量，留一点给多样性，保证KMeans每个簇最少1个样本
				if max_length<0: max_length=0
				if len(update_uncertainty_idx_sortidx) > max_length :
					update_uncertainty_idx_sortidx = update_uncertainty_idx_sortidx[:max_length]		# 根据不确定累计分数排序，取分数最大的数据

				update_uncertainty_idx = update_uncertainty_idx[update_uncertainty_idx_sortidx]		
				combined_idx = np.unique(update_uncertainty_idx)
				final_idx = np.concatenate((final_idx, combined_idx))
				logger.info(f'返回不确定样本{len(update_uncertainty_idx)}个')



		remaining_indices_set = set(range(embeddings.shape[0])) - set(final_idx)	# 获取剩余样本索引
		remaining_indices = np.array(list(remaining_indices_set))		# 转回 NumPy
		KMeans_num = n - len(combined_idx) # 剩余 KMeans 需要挑选的样本
		logger.info(f'剩余多样性需要挑选{KMeans_num}个样本')

		if clusters > 0:
			if self.args.AL.diversity_method == 'KMeans':
				for j in range(clusters):
					if j < (KMeans_num % clusters):
						cluster_nums.append(KMeans_num // clusters + 1)
					else:
						cluster_nums.append(KMeans_num // clusters)

				KMeans_embeddings = embeddings[remaining_indices]		#选取剩余样本对应的embedding
				cluster_learner = KMeans(n_clusters=clusters, random_state=114514)
				cluster_learner.fit(KMeans_embeddings)

				cluster_idxs = cluster_learner.predict(KMeans_embeddings)  		#计算每个样本所属的簇索引
				centers = cluster_learner.cluster_centers_[cluster_idxs]  	#获取每个样本对应的簇中心

				unique_elements, counts = np.unique(cluster_idxs, return_counts=True)	# 统计每个簇内元素的数量
				for j in range(clusters):												# 若簇内元素不足，这只返回已有部分
					if cluster_nums[j] > counts[j]:
						cluster_nums[j] = counts[j]

				logger.info(f'每个簇需要挑选样本{cluster_nums}')
				dis = (KMeans_embeddings - centers)**2  #计算每个样本向量与簇中心的差的平方，按特征维度求和，得到欧氏距离
				dis = dis.sum(axis=1)
				q_idxs = np.array([], dtype=int)	# 初始化空的 q_idxs
				for i in range(clusters):

					indices_in_dis = np.where(cluster_idxs == i)[0]					# 对应簇的位置为True,被选中，返回原始dis中的索引	
					indices_in_single_cluster_min = np.argsort(dis[indices_in_dis])		# 筛选对应簇内数据并排序		#升序  
					min_indices = indices_in_dis[indices_in_single_cluster_min]			# 将排序后的索引映射回原始索引indices_in_dis
					
					dis_min_indices = min_indices[:cluster_nums[i]]									#获取最小距离元素索引
					q_idxs_min = np.array([[np.arange(KMeans_embeddings.shape[0])[dis_min_indices[j]]] for j in range(len(dis_min_indices))])		# 对应到训练数据索引
					q_idxs_min = q_idxs_min.reshape(-1)
					# logger.info(f'第{i}个簇挑选样本{len(q_idxs_min)}')
					q_idxs = np.concatenate((q_idxs, q_idxs_min))
					q_idxs = np.unique(q_idxs)		# 这里的q_idxs是对应去除不确定挑选样本后，剩余样本的索引， 需要对回去

				KMeans_idxs = remaining_indices[q_idxs]
				logger.info(f'返回KMeans获得的多样性样本{len(KMeans_idxs)}个')
				final_idx = np.concatenate((KMeans_idxs, final_idx))
				final_idx = np.unique(final_idx)

			elif self.args.AL.diversity_method == 'HNSW':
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
				
				HNSW_embeddings = embeddings[remaining_indices]		#选取剩余样本对应的embedding
				HNSW_distances = average_cosine_distance_hnsw(HNSW_embeddings, n_neighbors=self.args.AL.HNSW_n_neighbors)
				HNSW_distances_sortidx = np.argsort(HNSW_distances)[::-1]	
				q_idxs = HNSW_distances_sortidx[:KMeans_num]
				HNSW_idxs = remaining_indices[q_idxs]
				logger.info(f'返回HNSW获得的多样性样本{len(HNSW_idxs)}个')
				final_idx = np.concatenate((HNSW_idxs, final_idx))
				final_idx = np.unique(final_idx)
		else:
			final_idx = np.unique(final_idx)
		logger.info(f'共返回 不确定性+多样性 挑选样本{len(final_idx)}个')


		if Pseudo_task:
			return idxs_unlabeled[final_idx], idxs_unlabeled[Pseudo_idx]
		else:
			return idxs_unlabeled[final_idx]


@register_strategy('SUAD_1')
class SUAD_1(SamplingStrategy):

	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(SUAD_1, self).__init__(dset, train_idx, model, device, args, certainty_set)
		
		# 初始化确定性分数集合
		if certainty_set is None:
			self.certainty_set = self._initialize_certainty_set()
		
		# 采样参数
		self.minority_class_ratio = getattr(args.AL, 'minority_class_ratio', 0.1)  # 少数类样本比例
		self.diversity_method = getattr(args.AL, 'diversity_method', 'KMeans')  # 多样性采样方法
		self.kmeans_clusters = getattr(args.AL, 'KMeans_center_nums', 5)
		self.hnsw_neighbors = getattr(args.AL, 'HNSW_n_neighbors', 20)
		
	def _initialize_certainty_set(self):
		"""初始化确定性分数集合"""
		certainty_set_dtype = [
			('Positive_certainty_score', float), 
			('Uncertainty_score', float), 
			('Negative_certainty_score', float)
		]
		certainty_set = np.zeros(len(self.train_idx), dtype=certainty_set_dtype)
		certainty_set['Positive_certainty_score'] = 0
		certainty_set['Uncertainty_score'] = 0
		certainty_set['Negative_certainty_score'] = 0
		return certainty_set

	def _infer_minority_class_id(self, logger=None) -> int:
		"""根据已标注池中 0/1 比例，将样本更少的一类视为少数类。"""
		labeled_positions = np.where(self.idxs_lb)[0]
		if len(labeled_positions) == 0:
			minority_id = 1
			if logger:
				logger.info("尚无已标注样本，少数类默认按 class=1 处理")
			return minority_id

		train_sampler = ActualSequentialSampler(self.train_idx[labeled_positions])
		data_loader = DataLoader(
			self.dset, sampler=train_sampler, num_workers=0,
			batch_size=self.batch_size, drop_last=False,
		)
		labels = []
		with torch.no_grad():
			for data in data_loader:
				labels.append(data['label'].view(-1).cpu().numpy())
		labels = np.concatenate(labels).astype(int)
		count_0 = int(np.sum(labels == 0))
		count_1 = int(np.sum(labels == 1))
		if count_0 <= count_1:
			minority_id = 0
		else:
			minority_id = 1
		if logger:
			logger.info(
				f"已标注分布 class0={count_0}, class1={count_1} -> 少数类=class{minority_id}"
			)
		return minority_id

	
	def query(self, n, logger, AL_round=0, Pseudo_task=False):
		"""使用SUAD策略查询n个样本"""
		logger.info(f"=== SUAD_1 第{AL_round}轮查询: 选择{n}个样本 ===")
		
		# 未标记样本索引
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]

		# 提取特征和预测
		logger.info("提取特征")
		embeddings, predictions = self._extract_features_and_predictions(
			idxs_unlabeled, logger
		)
		
		# 计算不确定性分数
		logger.info("计算不确定分数")
		uncertainty_scores = self._calculate_uncertainty(
			predictions, logger
		)
		
		# 更新确定性分数；融合历史与当轮不确定性用于选样
		logger.info("更新 certainty_set 并计算融合选样分数")
		self._update_certainty_scores(idxs_unlabeled, uncertainty_scores)
		combined_scores = self._compute_combined_uncertainty_scores(
			idxs_unlabeled, uncertainty_scores, logger
		)
		minority_class_id = self._infer_minority_class_id(logger)
		high_uncertainty_idx, minority_class_idx = self._categorize_samples(
			idxs_unlabeled, uncertainty_scores, predictions, minority_class_id, logger,
			combined_scores=combined_scores, batch_size=n,
		)
		
		# 选择不确定性和少数类样本
		logger.info("选择不确定性和少数类样本")
		selected_idx = self._select_uncertainty_and_minority_samples(
			high_uncertainty_idx, minority_class_idx, n, logger, al_round=AL_round,
			combined_scores=combined_scores,
		)
		
		# 补充多样性样本
		logger.info("补充多样性样本")
		final_idx = self._add_diversity_samples(
			selected_idx, embeddings, idxs_unlabeled, n, logger, al_round=AL_round
		)
		
		self._log_selection_results(final_idx, idxs_unlabeled, logger)
		
		logger.info(f"SUAD_1 查询{len(final_idx)}个样本")
		
		# 确保final_idx是整数类型
		final_idx = final_idx.astype(int)
		
		# 伪标签支持
		if Pseudo_task:
			# 选择高置信度样本作为伪标签
			Pseudo_idx = self._select_pseudo_samples(
				idxs_unlabeled, predictions, n, minority_class_id, logger
			)
			logger.info(f"SUAD_1 选择{len(Pseudo_idx)}个伪标签样本")
			return idxs_unlabeled[final_idx], idxs_unlabeled[Pseudo_idx]
		else:
			return idxs_unlabeled[final_idx]
	
	def _extract_features_and_predictions(self, idxs_unlabeled, logger):
		"""从未标记样本中提取特征和预测"""
		# 为未标记样本创建数据加载器
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(
			self.dset, 
			sampler=train_sampler, 
			num_workers=0, 
			batch_size=self.batch_size, 
			drop_last=False, 
			shuffle=False
		)
		
		self.model.eval()
		embeddings, predictions = [], []
		
		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader), desc="提取特征"):
				try:
					# 获取模型输出
					model_outputs = self.model(self.args, data, self.device)
					features = model_outputs[0]  # 特征嵌入
					predicted_scores = model_outputs[1]  # 预测分数
					
					embeddings.append(features.cpu())
					predictions.append(predicted_scores.cpu())
					
				except Exception as e:
					logger.error(f"处理批次{batch_idx}时出错: {e}")
					continue
		
		if len(embeddings) == 0:
			raise RuntimeError("未成功提取任何特征")
		
		# 合并所有批次
		embeddings = torch.cat(embeddings).numpy()
		predictions = torch.cat(predictions)
		
		logger.info(f"提取特征: {embeddings.shape}, 预测: {predictions.shape}")
		
		return embeddings, predictions
	
	def _calculate_uncertainty(self, predictions, logger):
		"""计算不确定性分数"""
		# 将预测转换为概率
		probs = F.softmax(predictions, dim=1)
		
		# 计算边际不确定性（前两个类别概率差）
		sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
		uncertainty_scores = 1.0 - (sorted_probs[:, 0] - sorted_probs[:, 1])  # 值越高越不确定
		
		logger.info(f"不确定性分数 - 均值: {uncertainty_scores.mean():.4f}, "
				f"标准差: {uncertainty_scores.std():.4f}")
		
		return uncertainty_scores
	
	def _update_certainty_scores(self, idxs_unlabeled, uncertainty_scores):
		"""更新确定性分数以跟踪样本选择历史"""

		# 定义分类阈值
		uncertainty_threshold_high = torch.quantile(uncertainty_scores, 0.85)  # 前15%最不确定
		uncertainty_threshold_low = torch.quantile(uncertainty_scores, 0.15)   # 后15%最确定
		
		# 分类样本
		high_uncertainty_mask = uncertainty_scores >= uncertainty_threshold_high
		low_uncertainty_mask = uncertainty_scores <= uncertainty_threshold_low
		medium_uncertainty_mask = ~(high_uncertainty_mask | low_uncertainty_mask)
		
		# 更新确定性分数
		self.certainty_set['Uncertainty_score'][idxs_unlabeled[high_uncertainty_mask]] += 1
		self.certainty_set['Positive_certainty_score'][idxs_unlabeled[low_uncertainty_mask]] += 1
		self.certainty_set['Negative_certainty_score'][idxs_unlabeled[medium_uncertainty_mask]] += 0.5

	def _normalize_scores_1d(self, scores: np.ndarray) -> np.ndarray:
		"""Min-max normalize to [0, 1]; constant array -> zeros."""
		scores = np.asarray(scores, dtype=np.float64)
		smin, smax = scores.min(), scores.max()
		if smax - smin < 1e-8:
			return np.zeros_like(scores)
		return (scores - smin) / (smax - smin)

	def _compute_combined_uncertainty_scores(self, idxs_unlabeled, uncertainty_scores, logger):
		"""融合当轮不确定性与多轮 certainty_set 历史，分数越高越优先标注。"""
		pool_idx = np.asarray(idxs_unlabeled, dtype=np.int64)
		hist_unc = self.certainty_set['Uncertainty_score'][pool_idx].astype(np.float64)
		hist_pos = self.certainty_set['Positive_certainty_score'][pool_idx].astype(np.float64)
		hist_med = self.certainty_set['Negative_certainty_score'][pool_idx].astype(np.float64)

		u_now = uncertainty_scores.detach().cpu().numpy().astype(np.float64)
		u_now_n = self._normalize_scores_1d(u_now)
		hist_unc_n = self._normalize_scores_1d(hist_unc)
		hist_pos_n = self._normalize_scores_1d(hist_pos)
		hist_med_n = self._normalize_scores_1d(hist_med)

		lam_unc = float(getattr(self.args.AL, 'certainty_hist_weight', 0.3))
		lam_pos = float(getattr(self.args.AL, 'certainty_confident_penalty', 0.2))
		lam_med = float(getattr(self.args.AL, 'certainty_medium_weight', 0.1))

		combined = u_now_n + lam_unc * hist_unc_n - lam_pos * hist_pos_n + lam_med * hist_med_n
		combined_t = torch.from_numpy(combined).to(
			dtype=uncertainty_scores.dtype, device=uncertainty_scores.device
		)

		if logger:
			logger.info(
				f'融合选样分数: lam_hist={lam_unc:.2f}, lam_conf_penalty={lam_pos:.2f}, '
				f'lam_medium={lam_med:.2f} | '
				f'combined mean={combined.mean():.4f}, max={combined.max():.4f}'
			)
		return combined_t

	def _uncertainty_candidate_pool_size(self, n_unlabeled: int, batch_size: int) -> int:
		ratio = float(getattr(self.args.AL, 'certainty_candidate_min_ratio', 0.05))
		mult = int(getattr(self.args.AL, 'certainty_candidate_batch_mult', 10))
		return min(
			n_unlabeled,
			max(int(n_unlabeled * ratio), mult * batch_size, batch_size),
		)
	
	def _categorize_samples(self, idxs_unlabeled, uncertainty_scores, predictions,
	                        minority_class_id, logger, combined_scores=None, batch_size=0):
		"""将样本分类为高不确定性和潜在少数类样本（高不确定池按融合分数排序）。"""
		n_pool = self._uncertainty_candidate_pool_size(len(idxs_unlabeled), batch_size)
		if combined_scores is not None:
			rank_scores = combined_scores
		else:
			rank_scores = uncertainty_scores
		uncertainty_sorted_idx = torch.argsort(rank_scores, descending=True)
		high_uncertainty_idx = uncertainty_sorted_idx[:n_pool].cpu().numpy()
		
		# 少数类检测：对当前推断的少数类取高置信预测
		probs = F.softmax(predictions, dim=1)
		minority_class_probs = probs[:, minority_class_id]
		minority_threshold = torch.quantile(minority_class_probs, 0.95)
		minority_class_idx = torch.where(minority_class_probs >= minority_threshold)[0].numpy()
		
		logger.info(
			f"高不确定性候选池: {len(high_uncertainty_idx)} "
			f"(pool_size={n_pool}, 按{'融合' if combined_scores is not None else '当轮'}分数排序)"
		)
		logger.info(
			f"潜在少数类样本(class{minority_class_id}): {len(minority_class_idx)}"
		)
		
		return high_uncertainty_idx, minority_class_idx
	
	def _suad_nr_sampling_budgets(self, n, al_round, logger):
		"""按 ScaleAdapter 分配不确定性 / 多样性 / 伪标签预算。"""
		scale_adapter = getattr(self, 'scale_adapter', None)
		if scale_adapter is None:
			diversity_budget = min(self.kmeans_clusters, max(1, n // 3))
			return n - diversity_budget, diversity_budget, 0

		weights = scale_adapter.get_weights(al_round)
		w_unc = weights['w_unc']
		w_div = weights['w_div']
		w_pseudo = weights.get('w_pseudo', 0.0)
		total = w_unc + w_div + w_pseudo
		if total <= 0:
			w_unc, w_div, w_pseudo = 0.33, 0.34, 0.33
			total = 1.0
		uncertainty_budget = max(0, int(round(n * w_unc / total)))
		diversity_budget = max(0, int(round(n * w_div / total)))
		pseudo_budget = max(0, n - uncertainty_budget - diversity_budget)
		logger.info(
			f'ScaleAdapter(regime={scale_adapter.regime}, cycle={al_round}): '
			f'w_unc={w_unc:.2f}, w_div={w_div:.2f}, w_pseudo={w_pseudo:.2f} -> '
			f'预算 unc={uncertainty_budget}, div={diversity_budget}, pseudo={pseudo_budget}'
		)
		return uncertainty_budget, diversity_budget, pseudo_budget

	def _select_uncertainty_and_minority_samples(self, high_uncertainty_idx, minority_class_idx, n, logger,
	                                            al_round=0, combined_scores=None):
		"""优先选择不确定性样本，兼顾少数类样本（按融合分数在未标注池中取 top-k）。"""
		uncertainty_budget, diversity_budget, _ = self._suad_nr_sampling_budgets(n, al_round, logger)
		selection_budget = uncertainty_budget
		self._diversity_budget_hint = diversity_budget
		
		# 确定包含多少少数类样本
		if hasattr(self.args.AL, 'imbalance_strategy') and self.args.AL.imbalance_strategy:
			minority_budget = min(
				len(minority_class_idx), 
				int(selection_budget * self.minority_class_ratio)
			)
			logger.info(f"使用不平衡策略: {minority_budget}个少数类样本")
		else:
			minority_budget = 0
			logger.info("不使用不平衡策略")
		
		uncertainty_budget = max(0, selection_budget - minority_budget)
		
		# 选择不确定性样本：优先用融合分数；否则回退到候选池前缀
		if combined_scores is not None and uncertainty_budget > 0:
			order = torch.argsort(combined_scores, descending=True).cpu().numpy()
			selected_uncertainty = order[:uncertainty_budget]
			if logger:
				logger.info(
					f'按融合分数选取 {len(selected_uncertainty)} 个不确定性样本 '
					f'(候选池记录数={len(high_uncertainty_idx)})'
				)
		else:
			selected_uncertainty = high_uncertainty_idx[:uncertainty_budget]
		
		# 选择少数类样本（避免与不确定性样本重叠）
		if minority_budget > 0:
			# 移除不确定性和少数类样本间的重叠
			minority_no_overlap = np.setdiff1d(minority_class_idx, selected_uncertainty)
			selected_minority = minority_no_overlap[:minority_budget]
		else:
			selected_minority = np.array([])
		
		# 合并选择
		selected_idx = np.concatenate([selected_uncertainty, selected_minority])
		selected_idx = np.unique(selected_idx)
		
		logger.info(f"选择了{len(selected_uncertainty)}个不确定性样本, "
				f"{len(selected_minority)}个少数类样本")
		
		return selected_idx
	
	def _add_diversity_samples(self, selected_idx, embeddings, idxs_unlabeled, n, logger, al_round=0):
		"""使用KMeans或HNSW聚类添加多样性样本"""
		scale_adapter = getattr(self, 'scale_adapter', None)
		if scale_adapter is not None:
			self.kmeans_clusters = scale_adapter.get_kmeans_k(
				int(self.args.AL.total_budget / max(self.args.AL.num_rounds, 1))
			)
		remaining_budget = getattr(self, '_diversity_budget_hint', None)
		if remaining_budget is None:
			remaining_budget = n - len(selected_idx)
		else:
			remaining_budget = max(0, min(remaining_budget, n - len(selected_idx)))
		self._diversity_budget_hint = None
		
		if remaining_budget <= 0:
			return selected_idx
		
		# 获取剩余样本索引（尚未选择的）
		remaining_indices = np.setdiff1d(np.arange(len(embeddings)), selected_idx)
		
		if len(remaining_indices) == 0:
			logger.warning("没有剩余样本用于多样性选择")
			return selected_idx
		
		# 根据方法选择多样性样本
		if self.diversity_method == 'KMeans':
			diversity_idx = self._kmeans_diversity_sampling(
				embeddings[remaining_indices], remaining_budget, logger
			)
		elif self.diversity_method == 'HNSW':
			diversity_idx = self._hnsw_diversity_sampling(
				embeddings[remaining_indices], remaining_budget, logger
			)
		else:
			logger.warning(f"未知多样性方法: {self.diversity_method}, 使用随机采样")
			diversity_idx = np.random.choice(
				len(remaining_indices), 
				min(remaining_budget, len(remaining_indices)), 
				replace=False
			)
		
		# 映射回原始索引
		diversity_idx = remaining_indices[diversity_idx]
		
		# 与之前选择的样本合并
		final_idx = np.concatenate([selected_idx, diversity_idx])
		final_idx = np.unique(final_idx)
		
		# 确保返回整数类型
		final_idx = final_idx.astype(int)
		
		logger.info(f"使用{self.diversity_method}添加了{len(diversity_idx)}个多样性样本")
		
		return final_idx
	
	def _kmeans_diversity_sampling(self, embeddings, n_samples, logger):
		"""使用KMeans聚类进行多样性采样"""
		try:
			if len(embeddings) == 0 or n_samples == 0:
				return np.array([])
			
			# 确定聚类数量
			n_clusters = min(self.kmeans_clusters, len(embeddings), n_samples)
			
			if n_clusters <= 0:
				return np.array([])
			
			# 执行KMeans聚类
			kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
			cluster_labels = kmeans.fit_predict(embeddings)
			cluster_centers = kmeans.cluster_centers_
			
			# 计算每个聚类的样本数
			samples_per_cluster = n_samples // n_clusters
			extra_samples = n_samples % n_clusters
			
			selected_indices = []
			
			for cluster_id in range(n_clusters):
				# 获取该聚类中的样本
				cluster_mask = cluster_labels == cluster_id
				cluster_indices = np.where(cluster_mask)[0]
				
				if len(cluster_indices) == 0:
					continue
				
				# 计算到聚类中心的距离
				cluster_embeddings = embeddings[cluster_indices]
				center = cluster_centers[cluster_id]
				distances = np.linalg.norm(cluster_embeddings - center, axis=1)
				
				# 选择最接近中心的样本（最具代表性）
				n_select = samples_per_cluster + (1 if cluster_id < extra_samples else 0)
				n_select = min(n_select, len(cluster_indices))
				
				if n_select > 0:
					closest_indices = np.argsort(distances)[:n_select]
					selected_indices.extend(cluster_indices[closest_indices])
			
			return np.array(selected_indices)
			
		except Exception as e:
			logger.error(f"KMeans多样性采样错误: {e}")
			# 回退到随机采样
			return np.random.choice(len(embeddings), min(n_samples, len(embeddings)), replace=False)
	
	def _hnsw_diversity_sampling(self, embeddings, n_samples, logger):
		"""使用HNSW基于平均距离进行多样性采样"""
		try:
			if len(embeddings) == 0 or n_samples == 0:
				return np.array([])
			
			def calculate_average_distances(X, n_neighbors=None):
				if n_neighbors is None:
					n_neighbors = min(self.hnsw_neighbors, len(X) - 1)
				
				if n_neighbors <= 0:
					return np.ones(len(X))
				
				# 初始化HNSW索引
				dim = X.shape[1]
				index = hnswlib.Index(space='cosine', dim=dim)
				index.init_index(max_elements=len(X), ef_construction=200, M=16)
				index.add_items(X)
				index.set_ef(max(50, n_neighbors + 10))
				
				distances = []
				for i in range(len(X)):
					# 查询最近邻
					labels, dists = index.knn_query(X[i], k=min(n_neighbors + 1, len(X)))
					# 排除自身（第一个结果）并计算平均距离
					neighbor_dists = dists[0][1:] if len(dists[0]) > 1 else dists[0]
					avg_dist = np.mean(neighbor_dists) if len(neighbor_dists) > 0 else 0
					distances.append(avg_dist)
				
				return np.array(distances)
			
			# 计算所有样本的平均距离
			avg_distances = calculate_average_distances(embeddings)
			
			# 选择平均距离最大的样本（最多样化）
			diverse_indices = np.argsort(avg_distances)[::-1][:n_samples]
			
			return diverse_indices
			
		except Exception as e:
			logger.error(f"HNSW多样性采样错误: {e}")
			# 回退到随机采样
			return np.random.choice(len(embeddings), min(n_samples, len(embeddings)), replace=False)
	
	def _log_selection_results(self, final_idx, idxs_unlabeled, logger):
		"""记录样本选择的详细结果"""
		if len(final_idx) == 0:
			logger.warning("未选择任何样本!")
			return
		
		logger.info(f"选择结果:")
		logger.info(f"  总选择数: {len(final_idx)}")
	
	def update(self, idxs_lb):
		"""更新已标记样本索引"""
		self.idxs_lb = idxs_lb
	
	
	def _select_pseudo_samples(self, idxs_unlabeled, predictions, n, minority_class_id, logger):
		"""选择高置信度样本作为伪标签"""
		try:
			# 计算预测置信度
			probs = F.softmax(predictions, dim=1)
			max_probs, predicted_classes = torch.max(probs, dim=1)
			majority_class_id = 1 - minority_class_id
			
			# 设置置信度阈值
			confidence_threshold = 0.95
			high_confidence_mask = max_probs > confidence_threshold
			high_confidence_indices = torch.where(high_confidence_mask)[0]
			
			if len(high_confidence_indices) == 0:
				logger.warning("仍然没有高置信度样本，返回空数组")
				return np.array([])
			
			# 按推断的少数/多数类平衡选择
			minority_indices = high_confidence_indices[
				predicted_classes[high_confidence_indices] == minority_class_id
			]
			majority_indices = high_confidence_indices[
				predicted_classes[high_confidence_indices] == majority_class_id
			]
			
			# 每类最多选择 n 个样本
			max_per_class = max(1, n)
			
			selected_minority = minority_indices[:max_per_class] if len(minority_indices) > 0 else torch.tensor([])
			selected_majority = majority_indices[:max_per_class] if len(majority_indices) > 0 else torch.tensor([])
			
			# 合并选择的样本
			if len(selected_minority) > 0 and len(selected_majority) > 0:
				pseudo_indices = torch.cat([selected_minority, selected_majority])
			elif len(selected_minority) > 0:
				pseudo_indices = selected_minority
			elif len(selected_majority) > 0:
				pseudo_indices = selected_majority
			else:
				pseudo_indices = torch.tensor([])
			
			logger.info(
				f"伪标签: 少数类(class{minority_class_id})={len(selected_minority)}, "
				f"多数类(class{majority_class_id})={len(selected_majority)}"
			)
			
			return pseudo_indices.cpu().numpy()
			
		except Exception as e:
			logger.error(f"选择伪标签样本时出错: {e}")
			return np.array([])
