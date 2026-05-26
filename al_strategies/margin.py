import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import ActualSequentialSampler
from .base import SamplingStrategy
from .registry import register_strategy

@register_strategy('margin')
class MarginSampling1(SamplingStrategy):
	"""
	Margin sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(MarginSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set)
		self.dset = dset

	def query(self, n, logger, round_now):
		self.model.eval()
		print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
		train_sampler = ActualSequentialSampler(self.train_idx[idxs_unlabeled])
		data_loader = DataLoader(self.dset, sampler=train_sampler, num_workers=0, batch_size=32, drop_last=False)
		
		all_log_probs, all_probs = [], []
		with torch.no_grad():
			for batch_idx, data in enumerate(tqdm(data_loader)):
				'''data preparation '''
				# if batch_idx > 500 :			#调试用
				# 	break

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

		return idxs_unlabeled[uncertainties.sort()[1][:n]]
