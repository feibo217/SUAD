import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import ActualSequentialSampler, kmeans_plus_plus_opt, row_norms
from .base import SamplingStrategy
from .registry import register_strategy

@register_strategy('BADGE')
class BADGESampling(SamplingStrategy):
	"""
	Implements BADGE: Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds (https://arxiv.org/abs/1906.03671)
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(BADGESampling, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)

	def query(self, n, logger, round_now):
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=self.args.batch_size, drop_last=False)
		self.model.eval()
		emb_dim = 256 	#emb_dim为feature的特征维度
		tgt_emb = torch.zeros([len(data_loader.sampler), self.num_classes])	#
		tgt_pen_emb = torch.zeros([len(data_loader.sampler), emb_dim])  #emb_dim为feature的特征维度  用于kmeans聚类
		tgt_lab = torch.zeros(len(data_loader.sampler))
		tgt_preds = torch.zeros(len(data_loader.sampler))	
		batch_sz = self.args.batch_size

		with torch.no_grad():
			for batch_idx, data in tqdm(enumerate(data_loader)):
				labels = data['label']
				labels = labels.to(self.device)
				labels = labels.squeeze()  # 将labels从[32, 1]变为[32]
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device) #e2,e1
				#按batch存入相应的张量中
				tgt_pen_emb[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, features.shape[0]), :] = features.cpu()
				tgt_emb[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, predicted_scores.shape[0]), :] = predicted_scores.cpu()
				tgt_lab[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, labels.shape[0])] = labels
				tgt_preds[batch_idx*batch_sz:batch_idx*batch_sz + min(batch_sz, predicted_scores.shape[0])] = predicted_scores.argmax(dim=1, keepdim=True).squeeze()#每个样本最有可能的预测索引
		# Compute uncertainty gradient
		tgt_scores = nn.Softmax(dim=1)(tgt_emb)  #预测得分转换为概率分布
		tgt_scores_delta = torch.zeros_like(tgt_scores) 
		tgt_scores_delta[torch.arange(len(tgt_scores_delta)), tgt_preds.long()] = 1   #.long()确保标签整形  对每个样本的预测类别
		# Uncertainty embedding
		badge_uncertainty = (tgt_scores-tgt_scores_delta)  #不确定性
		# Seed with maximum uncertainty example
		max_norm = row_norms(badge_uncertainty.cpu().numpy()).argmax() #计算不确定性向量每行的L2范数（各向量平方和的开放），找到范数最大的样本作为初始种子（即不确定性最高的样本）
		_, q_idxs = kmeans_plus_plus_opt(badge_uncertainty.cpu().numpy(), tgt_pen_emb.cpu().numpy(), n, init=[max_norm])  #使用初始种子聚类后选出最具代表性的样本索引
		return idxs_unlabeled[q_idxs]
