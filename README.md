### 仅基学习器训练
```
AL.AL_TASK=False, DA.DA_TASK=False
```

### 基学习器 + 主动学习
```
AL.AL_TASK=True, DA.DA_TASK=False
```

### 基学习器 + 域适应
```
AL.AL_TASK=False, DA.DA_TASK=True, s1s2t1_crossdomain=True
```

### 基学习器 + 主动学习 + 域适应
```
AL.AL_TASK=True, DA.DA_TASK=False, s1s2t1_crossdomain=True
```

**train.py** - main部分
基学习器、基学习器+主动学习、基学习器+域适应、基学习器+主动学习+域适应
命令行参数：
--cfg_file  配置文件路径
--device    设备选择
--run_times 运行次数

**base_learner.py** - 基学习器
**AL.py** - 主动学习
**domain_adaptation.py** - 域适应模块


**al_strategies/** - 主动学习采样策略（`AL.py` 通过 `get_strategy` 加载；`sample.py` 为遗留单体文件，训练主流程不再使用）
`SamplingStrategy`：采样策略的通用接口
- 目前设计的策略
    **SUAD_1**结合不确定性、多样性和伪标签的混合策略
    - 不确定性采样：基于margin方法
    - 多样性采样：KMeans或HNSW聚类
    - 伪标签：对高置信度样本的自训练
    - 不平衡处理：针对少数类的特殊处理

还有很多已实现的主动学习方法

增加AL方法：使用装饰器 @register_strategy()注册新策略
    ### 添加新的主动学习策略
            ```python
            # 在 al_strategies/ 下新建模块，例如 my_strategy.py
            @register_strategy('new_strategy')
            class NewStrategy(SamplingStrategy):
                def __init__(self, dset, train_idx, model, device, args, certainty_set):
                    super().__init__(dset, train_idx, model, device, args, certainty_set)
                
                def query(self, n, logger, round_now):
                    # 实现查询逻辑
                    # 返回选中的样本索引
                    return selected_indices
            ```


**Data/data.py** - 数据加载和预处理
- `load_smiles_and_exp_data()` 函数：加载SMILES和基因表达数据
- `Load_Dataset` 类：单域数据集加载
  - 支持多种分子特征：KPGT、Molformer、MACCS、ECFP4、Pubchem、GCN
  - 支持多种表达特征降维：PCA、方差、自编码器、相关性
  - 预处理结果缓存为.pt文件
- `Load_Dataset_cross_s1s2t1` 类：跨域数据集加载
  - 支持源域和目标域的分离加载
  - 支持多个源域的组合


**data_loader.py** - 数据管理接口
- `load_source_data()`：加载源域数据
- `load_cross_domain_data()`：加载跨域数据
- `load_target_domain_data()`：加载目标域数据

**HSIC.py** - Hilbert-Schmidt独立性准则
- `HSIC_loss()` 函数：计算HSIC损失
- 用于注意力机制的正则化，确保基因和药物注意力的独立性




**checkpoints/** - 训练保存的部分
- `source/` - 源域基学习器模型
- `AL/` - 各轮主动学习模型
- `DA/` - 域适应模型

**result/** - 实验结果（按数据集分子目录，与 checkpoints 对应）
- `result/{数据集}/base/.../val_results.csv` - 基学习器验证曲线
- `result/{数据集}/AL/{AL方法}_{seed}/val_results.csv` - AL 每轮训练验证曲线
- `checkpoints/{数据集}/AL/.../AL_results.csv` - 各轮主动学习测试指标
- `checkpoints/{数据集}/AL/.../AL_selected_samples.csv` - 主动学习选中的样本






### 主动学习策略
- **SUAD**：不确定性 + 多样性 + 伪标签的混合策略
  - 不确定性：基于预测概率的margin方法
  - 多样性：KMeans聚类或HNSW近似最近邻
  - 伪标签：对高置信度样本的自训练
  - 不平衡处理：对少数类的特殊采样

### 分子表征
- KPGT：图神经网络特征
- Molformer：预训练分子表示
- MACCS：分子指纹
- ECFP4：扩展连接指纹
- Pubchem：Pubchem指纹
- UniMol：通用分子表示

### 基因表达特征降维
- PCA：主成分分析
- Variance：方差选择
- AE：自编码器
- Correlation：相关性过滤
- Correlation+Variance：混合方法

### 模型架构
- 基础模型：交叉注意力网络（CrossATT）
- 注意力机制：多头自注意力
- 正则化：HSIC损失确保特征独立性
- 优化器：AdamW + CyclicLR学习率调度




**config/config_PRISMcrossdomain.yml** - 主配置文件
- 基本参数：seed、batch_size、学习率、epoch数
- 数据配置：数据集名称、特征提取方法、维度
- 模型配置：注意力维度、HSIC权重、核函数带宽
- 主动学习配置：采样策略、预算、轮数、冷启动方式
- 域适应配置：方法选择、源域/目标域、数据量限制


### 数据
- `split_task`: 数据划分方式
- `source_data_name`: 源数据集名称
- `expdim_reduce_method`: 表达特征降维方法
- `drug_feature_method`: 分子特征提取方法
- `variances_dim`: 方差选择的维度

### 主动学习配置 (AL)
- `AL_TASK`: 是否启用主动学习
- `AL_START`: 采样策略名称
- `total_budget`: 总标注预算
- `num_rounds`: 主动学习轮数
- `AL_START_DATA`: 冷启动样本数
- `uncertainty_range`: 不确定样本比例
- `KMeans_center_nums`: 聚类簇数
- `Pseudo_task`: 是否使用伪标签
- `diversity_method`: 多样性采样方法（KMeans/HNSW）

### 域适应配置 (DA)
- `DA_TASK`: 是否启用域适应
- `DA_method`: 域适应方法
- `MMD_Epoch`: MMD训练轮数
- `lambda_mmd`: MMD损失权重
- `Source_domain_s1`: 源域名称
- `Target_doamin_t1`: 目标域名称
