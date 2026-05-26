"""Simple MLP base learner — ablation control for CrossATT."""

import torch
import torch.nn as nn
from models import BaseLearner


class SimpleMLP(BaseLearner):
    """A plain MLP that concatenates drug + expression features, then classifies.

    Used as an ablation baseline to demonstrate CrossATT's contribution.
    Shares the same forward signature as DR_crossatt_model for drop-in replacement.
    """

    def __init__(self, args, gene_embed_size: int, drug_embed_size: int,
                 attention_dim_size: int = 32):
        super().__init__()
        self.args_mcan = args.MCAN

        drug_hidden = 256
        self.drugfeature_linear = nn.Linear(drug_embed_size, drug_hidden)
        self.gene_linear = nn.Linear(gene_embed_size, 800)

        concat_dim = 800 + drug_hidden  # 1056
        self.leaky_relu = nn.LeakyReLU()
        self.dropout = nn.Dropout(0.1)

        self.fc1 = nn.Linear(concat_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.out = nn.Linear(256, 2)

    def classify(self, feature, output_f3=False):
        x = self.leaky_relu(self.bn1(self.fc1(feature)))
        x = self.dropout(x)
        x = self.leaky_relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        f3 = self.leaky_relu(self.bn3(self.fc3(x)))
        logits = self.out(f3)
        if output_f3:
            return logits, f3
        return logits

    def forward(self, args, data, device, Pseudo_task=False,
                output_origin_feature=False):
        smiles_feature = data['smiles_feature'].to(device)
        drug = self.leaky_relu(self.drugfeature_linear(smiles_feature))
        exp = data['exp_feature'].to(device, dtype=torch.float32)
        gene = self.gene_linear(exp)

        feature = torch.cat([gene, drug], dim=1)
        feature = self.dropout(feature)
        logits, f3 = self.classify(feature, output_f3=True)

        if Pseudo_task:
            return f3, logits, logits, None, None
        if output_origin_feature:
            return f3, logits, None, None, feature
        return f3, logits, None, None
