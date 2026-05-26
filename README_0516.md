# 药物反应预测模型与SUAD主动学习方法

## 项目概述

本项目实现了一个基于主动学习的药物反应预测框架，结合了深度学习模型、主动学习采样策略和域适应技术。核心方法SUAD（Uncertainty-Aware Active Learning for Drug Response）通过整合不确定性采样、多样性选择和伪标签策略，在有限的标注预算下实现高效的模型训练。

---

## 一、药物反应预测模型

### 1.1 模型架构

项目采用交叉注意力网络（CrossATT）作为核心预测模型，位于 `models/models.py`。

**模型结构：**
- **药物特征编码器**：支持多种分子表征方法
  - KPGT (2304维) - 图神经网络特征
  - Molformer (768维) - 预训练分子表示
  - UniMol (512维) - 通用分子表示
  - ECFP4 (2048维) - 扩展连接指纹
  - MACCS (167维) - 分子指纹

- **基因表达特征处理**：
  - 支持PCA、方差选择、自编码器等多种降维方法
  - 默认降维至800维

- **交叉注意力机制（MCAN）**：
  ```python
  MCAN:
    LAYER: 1              # 注意力层数
    HIDDEN_SIZE: 16       # 隐藏层维度
    MULTI_HEAD: 2         # 多头注意力头数
    DROPOUT_R: 0          # Dropout比率
    FF_SIZE: 32           # 前馈网络维度
    HIDDEN_SIZE_HEAD: 8   # 每个头的维度
  ```

- **分类器**：
  - 三层全连接网络 (1056 → 1024 → 512 → 256 → 2)
  - BatchNorm + LeakyReLU + Dropout
  - 支持分类和回归任务

### 1.2 数据处理流程

**数据加载 (`Data/data.py`)：**

```
数据输入
    ├── 药物SMILES → 分子特征提取
    │   ├── KPGT: 预训练图神经网络
    │   ├── Molformer: 预训练Transformer
    │   ├── ECFP4/MACCS: 分子指纹
    │   └── UniMol: 通用分子表示
    │
    ├── 基因表达谱 → 降维处理
    │   ├── PCA: 主成分分析
    │   ├── Variance: 方差选择
    │   ├── AE: 自编码器
    │   └── Correlation: 相关性过滤
    │
    └── 标签 → 分类/回归任务
```

**支持的数据集：**
- GDSC2_AUC - GDSC药物敏感性数据
- PRISM_AUC - PRISM药物筛选数据
- Organoid数据集

### 1.3 训练配置

**基础训练参数：**
```yaml
seed: 100
batch_size: 32
Learning_rate: 5e-5
Epoch: 50
weight_decay: 0
predict_task: 'Classification'  # 或 'regression'
```

**优化策略：**
- 优化器：AdamW
- 学习率调度：CyclicLR（基学习器）/ ReduceLROnPlateau（主动学习）
- 早停机制：patience=5

---

## 二、SUAD主动学习方法

### 2.1 方法概述

SUAD（Sampling with Uncertainty-Aware Diversity）是一种综合性的主动学习采样策略，核心思想是在有限的标注预算下，通过智能选择最有价值的样本进行标注，从而最大化模型性能。

**核心组件：**
1. **不确定性采样**：识别模型预测不确定的样本
2. **多样性采样**：确保样本空间的覆盖度
3. **伪标签策略**：利用高置信度样本进行自训练
4. **不平衡处理**：针对少数类的特殊采样

### 2.2 不确定性采样

**Margin方法：**
```python
# 计算预测概率
probs = F.softmax(predicted_scores, 1)  # [N, 2]
uncertainties = probs[:, 0] - probs[:, 1]  # 两类概率差

# 选择最不确定的样本（概率差接近0）
Uncertainty_idx = abs(uncertainties).sort()[1][:n_uncertainty]
```

**样本分类：**
- **正类确定性样本**：`uncertainties > threshold`（模型高置信度预测为多数类）
- **负类确定性样本**：`uncertainties < -threshold`（模型高置信度预测为少数类）
- **不确定性样本**：`|uncertainties| < threshold`（模型预测不确定）

**累积置信度机制：**
```python
# 多轮累积置信度分数
certainty_set['Positive_certainty_score'][idx] += 1
certainty_set['Uncertainty_score'][idx] += 1
certainty_set['Negative_certainty_score'][idx] += 1
```

### 2.3 多样性采样

**方法一：KMeans聚类**
```python
# 在特征空间进行聚类
KMeans(n_clusters=500, random_state=114514)
cluster_learner.fit(embeddings)

# 从每个簇中选择距离中心最近的样本
for i in range(clusters):
    cluster_samples = embeddings[cluster_idxs == i]
    distances = np.linalg.norm(cluster_samples - centers[i], axis=1)
    selected_idx = cluster_samples[np.argmin(distances)]
```

**方法二：HNSW近似最近邻**
```python
# 计算样本间的平均余弦距离
def average_cosine_distance_hnsw(X, n_neighbors=20):
    p = hnswlib.Index(space='cosine', dim=dim)
    p.init_index(max_elements=len(X), ef_construction=200, M=16)
    p.add_items(X)
    
    # 选择与邻居距离最大的样本（最具代表性）
    for i in range(len(X)):
        labels, dists = p.knn_query(X[i], k=n_neighbors+1)
        avg_dist = np.mean(dists[0][1:])
        distances.append(avg_dist)
```

### 2.4 伪标签策略

**实现机制：**
```python
# 选择高置信度样本作为伪标签样本
Pseudo_idx = np.concatenate((
    update_negative_idx_sortidx[:n//10],  # 少数类伪标签
    update_positive_idx_sortidx[:n//10]   # 多数类伪标签
))

# 训练时使用伪标签
if Pseudo_task:
    train_loss = train(model, sup_loader, optimizer, Pseudo_loader)
```

**特征增强策略：**
```python
# 多层特征变换 + 噪声扰动
transfor_feature = self.leaky_relu(self.transfor_linear(feature))
transfor_feature = dropout(transfor_feature, p=0.1)
transfor_feature = transfor_feature + feature  # 残差连接

# 添加高斯噪声
if self.training:
    gaussian_noise = torch.randn_like(transfor_feature) * 0.1
    transfor_feature = transfor_feature + gaussian_noise
```

### 2.5 完整查询流程

```
SUAD查询流程
    │
    ├── 第1轮：冷启动
    │   ├── uncertainty: 不确定性采样
    │   └── diversity: KMeans聚类
    │
    └── 第2-10轮：主动查询
        │
        ├── 计算所有未标注样本的预测概率
        │
        ├── 不确定性采样
        │   ├── 计算margin分数
        │   ├── 更新累积置信度
        │   └── 选择不确定性样本
        │
        ├── 伪标签策略（可选）
        │   ├── 选择高置信度样本
        │   └── 自训练
        │
        ├── 不平衡处理（可选）
        │   └── 优先选择少数类样本
        │
        └── 多样性采样
            ├── KMeans: 聚类后选择簇中心样本
            └── HNSW: 选择最具代表性样本
```

### 2.6 配置参数

**主动学习配置：**
```yaml
AL:
  AL_TASK: True                    # 启用主动学习
  total_budget: 2000               # 总标注预算
  num_rounds: 10                   # 主动学习轮数
  retrain: True                    # 每轮是否重新训练
  
  # 冷启动设置
  Cold_start: False                # 是否使用随机冷启动
  AL_START_DATA: 100               # 启动样本数
  AL_START_Epoch: 20               # 每轮训练轮数
  AL_early_stop_num: 5             # 早停设置
  
  # 采样参数
  uncertainty_range: 0.05          # 不确定性样本比例
  certainty_range: 0.1             # 确定性样本比例
  KMeans_center_nums: 500          # 聚类簇数
  certainty_confidence: 1          # 置信度阈值
  
  # 策略选择
  Pseudo_task: True                # 是否使用伪标签
  imbalance_strategy: False        # 是否使用不平衡策略
  diversity_method: 'KMeans'       # 多样性方法：KMeans/HNSW
  cold_start_strategy: 'uncertainty'  # 冷启动策略
```

---

## 三、其他主动学习策略

### 3.1 Random Sampling（随机采样）
```python
@register_strategy('uniform')
class RandomSampling1(SamplingStrategy):
    def query(self, n, logger, round_now):
        return np.random.choice(np.where(self.idxs_lb==0)[0], n, replace=False)
```

### 3.2 Margin Sampling（边缘采样）
```python
@register_strategy('margin')
class MarginSampling1(SamplingStrategy):
    def query(self, n, logger, round_now):
        # 计算预测概率
        probs = F.softmax(predicted_scores, 1)
        # 选择最大概率差最小的样本
        uncertainties = probs_sorted[:, 0] - probs_sorted[:, 1]
        return idxs_unlabeled[uncertainties.sort()[1][:n]]
```

### 3.3 KMeans Sampling（聚类采样）
```python
@register_strategy('KMeans')
class KMeansSampling1(SamplingStrategy):
    def query(self, n, logger, round_now):
        # 在特征空间聚类
        kmeans = faiss.Kmeans(d=embeddings.shape[1], k=n, niter=20)
        kmeans.train(embeddings)
        # 从每个簇选择最近中心的样本
        for i in range(n):
            cluster_samples = embeddings[cluster_idxs == i]
            selected_idx = cluster_samples[np.argmin(distances)]
        return idxs_unlabeled[q_idxs]
```

---

## 四、整体训练流程

### 4.1 训练模式

项目支持四种训练模式：

**模式1：仅基学习器训练**
```python
AL.AL_TASK=False, DA.DA_TASK=False
```

**模式2：基学习器 + 主动学习**
```python
AL.AL_TASK=True, DA.DA_TASK=False
```

**模式3：基学习器 + 域适应**
```python
AL.AL_TASK=False, DA.DA_TASK=True, s1s2t1_crossdomain=True
```

**模式4：基学习器 + 主动学习 + 域适应**
```python
AL.AL_TASK=True, DA.DA_TASK=True, s1s2t1_crossdomain=True
```

### 4.2 完整训练流程

```
开始
  │
  ├── 数据准备
  │   ├── 加载源域数据（train/val/test）
  │   ├── 加载目标域数据（跨域模式）
  │   └── 特征预处理与缓存
  │
  ├── 基学习器训练
  │   ├── 初始化模型
  │   ├── 配置优化器（AdamW）
  │   ├── 训练循环
  │   │   ├── 前向传播
  │   │   ├── 计算损失（CrossEntropy + HSIC）
  │   │   ├── 反向传播
  │   │   └── 验证集评估
  │   └── 保存最佳模型
  │
  ├── 主动学习（可选）
  │   ├── 初始化标记状态
  │   ├── 冷启动（随机/策略）
  │   │   └── 选择初始样本
  │   │
  │   └── 迭代采样（10轮）
  │       │
  │       ├── 第i轮主动学习
  │       │   │
  │       │   ├── 查询新样本
  │       │   │   ├── 不确定性采样
  │       │   │   ├── 伪标签选择（可选）
  │       │   │   └── 多样性采样
  │       │   │
  │       │   ├── 更新标记集
  │       │   │
  │       │   ├── 模型训练
  │       │   │   ├── 有监督训练（已标注样本）
  │       │   │   └── 伪标签训练（可选）
  │       │   │
  │       │   └── 评估与保存
  │       │       ├── 测试集评估
  │       │       ├── 保存模型
  │       │       └── 记录结果
  │       │
  │       └── 返回最佳模型
  │
  ├── 域适应（可选）
  │   ├── 加载源域和目标域数据
  │   ├── MMD对齐
  │   │   ├── 计算最大均值差异
  │   │   └── 最小化域间分布差异
  │   └── 在目标域微调
  │
  └── 测试与保存
      ├── 最终模型评估
      ├── 保存结果到CSV
      └── 结束
```

### 4.3 命令行使用

**训练命令：**
```bash
python train.py \
    --cfg_file config/config_PRISMcrossdomain.yml \
    --device cuda:0 \
    --run_times 1
```

**参数说明：**
- `--cfg_file`: 配置文件路径
- `--device`: 设备选择（cuda:0, cuda:1, cpu）
- `--run_times`: 运行次数（用于多次实验取平均）

### 4.4 结果保存

**目录结构：**
```
checkpoints/
├── source/                          # 源域基学习器模型
│   └── {dataset}_source.pth
├── AL/                              # 主动学习模型
│   └── {strategy}_{run}/
│       ├── AL_results.csv           # 各轮性能
│       ├── AL_selected_samples.csv  # 选中的样本
│       └── {strategy}_round{i}.pth  # 各轮模型
└── DA/                              # 域适应模型

result/
├── val_results.csv                  # 验证集结果
├── test_results.csv                 # 测试集结果
└── AL_results.csv                   # 主动学习性能曲线
```

**性能指标（分类任务）：**
- AUC - 曲线下面积
- PRC - 精确率-召回率曲线下面积
- Accuracy - 准确率
- Precision - 精确率
- Sensitivity - 敏感性
- Specificity - 特异性
- F1 - F1分数
- Recall - 召回率

**性能指标（回归任务）：**
- MSE - 均方误差
- RMSE - 均方根误差
- MAE - 平均绝对误差
- R2 - 决定系数
- Pearson相关系数
- Spearman相关系数

---

## 五、扩展开发指南

### 5.1 添加新的主动学习策略

```python
# 在 sample.py 中添加
@register_strategy('new_strategy')
class NewStrategy(SamplingStrategy):
    def __init__(self, dset, train_idx, model, device, args, certainty_set):
        super().__init__(dset, train_idx, model, device, args, certainty_set)
    
    def query(self, n, logger, round_now):
        # 实现查询逻辑
        # 返回选中的样本索引
        return selected_indices
```

### 5.2 添加新的分子特征方法

```python
# 在 Data/data.py 的 process() 方法中添加
elif args.DATA.drug_feature_method == 'new_method':
    # 实现特征提取逻辑
    smiles_feature = extract_new_features(smiles)
```

### 5.3 自定义配置

创建新的配置文件 `config/custom_config.yml`：
```yaml
# 复制并修改现有配置
seed: 100
batch_size: 32
# ... 其他参数
```

---

## 六、注意事项

### 6.1 关键参数建议

**主动学习参数：**
- `total_budget / num_rounds` 应为偶数，避免计算错误
- `uncertainty_range` 建议设置在 0.05-0.2 之间
- `KMeans_center_nums` 应与每轮预算相匹配

**训练参数：**
- 分类任务学习率建议：5e-5
- 回归任务学习率建议：1e-5
- 早停patience建议：5

### 6.2 数据要求

- SMILES字符串需符合规范
- 基因表达谱需与样本ID对应
- 标签需为数值型（分类：0/1，回归：连续值）

### 6.3 资源需求

- GPU显存：建议≥8GB
- 内存：建议≥16GB（处理大规模数据集）
- 存储：预处理缓存约1-5GB

---

## 七、参考文献

如果使用本项目，请引用相关论文：

1. **KPGT** - Knowledge-guided Pre-training for Graph Neural Networks
2. **Molformer** - Molecular Transformer for Chemical Property Prediction
3. **UniMol** - Universal Molecular Representation Learning

---

## 八、联系方式

如有问题或建议，请通过以下方式联系：
- 提交Issue
- 发送邮件至项目维护者

---

**最后更新日期：2025年5月16日**
