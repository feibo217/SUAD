"""Models package — base learner interface + implementations."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseLearner(ABC, nn.Module):
    """Abstract interface for all base learners (CrossATT, SimpleMLP, etc.)."""

    @abstractmethod
    def forward(self, args, data, device, **kwargs):
        """Forward pass returning (embedding, logits, att_gene, att_drug)."""
        ...

    @abstractmethod
    def classify(self, feature, output_f3=False):
        """Classifier head: feature -> logits."""
        ...

    def extract_embedding(self, args, data, device):
        """Return penultimate-layer embedding for diversity/t-SNE."""
        self.eval()
        with torch.no_grad():
            embedding, _, _, _ = self.forward(args, data, device)
        return embedding

    def get_drug_feature_dim(self) -> int:
        return self.drugfeature_linear.in_features

    def get_expression_feature_dim(self) -> int:
        return self.gene_unsqueeze  # subclasses should override if different
