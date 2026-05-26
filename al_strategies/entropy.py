import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy

@register_strategy('entropy')
class EntropySampling1(SamplingStrategy):
	"""
	Entropy sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(EntropySampling1, self).__init__(dset, train_idx, model, device, args, certainty_set, balanced=False)
		self.dset = dset
		self.device = device

	def query(self, n, logger, round_now):
		self.model.eval()
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]#未标记样本索引
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
		
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				
				# if batch_idx > 500 :			#调试用
				# 	break
				# data = data.to(self.device)
				labels = data['label']
				labels = labels.to(self.device)
				features, predicted_scores, _ , _ = self.model(self.args, data, self.device)

				probs = F.softmax(predicted_scores, 1).to('cpu')
				log_probs = torch.log(probs)
				all_probs.append(probs)
				all_log_probs.append(log_probs)

		all_probs = torch.cat(all_probs) # 多个batch拼接
		all_log_probs = torch.cat(all_log_probs)
		uncertainties = (all_probs*all_log_probs).sum(1)  # 每个样本的熵，熵值越高其预测越不确定 p*logp
		return idxs_unlabeled[uncertainties.sort()[1][:n]] # sort升序，这里是最不确定的样本（商最大，负）在前
