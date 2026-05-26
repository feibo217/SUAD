import numpy as np
from .base import SamplingStrategy
from .registry import register_strategy

@register_strategy('uniform')#随机采样策略
class RandomSampling1(SamplingStrategy):
	# np.random.seed(42)#固定随机方法挑选的样本

	"""
	Uniform sampling 
	"""
	def __init__(self, dset, train_idx, model, device, args, certainty_set, balanced=False):
		super(RandomSampling1, self).__init__(dset, train_idx, model, device, args, certainty_set,)

	def query(self, n, logger, round_now):
		# print("查询时的模型参数：{}".format(self.model.state_dict()['fc2.weight']))
		logger.info(f'返回随机选择样本{n}个')
		return np.random.choice(np.where(self.idxs_lb==0)[0], n, replace=False)
