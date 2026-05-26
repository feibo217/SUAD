"""Unit tests for bootstrap evaluation module."""
import numpy as np
import pytest

try:
    from sklearn.metrics import roc_auc_score
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

pytestmark = pytest.mark.skipif(not HAS_SKLEARN, reason="sklearn not fully installed")


def test_bootstrap_evaluate_mock():
    from suad_nr.bootstrap_eval import bootstrap_evaluate
    import torch
    import torch.nn as nn

    class MockModel(nn.Module):
        def forward(self, args, batch, device):
            n = batch['label'].shape[0]
            logits = torch.randn(n, 2)
            return None, logits, None, None

    model = MockModel()
    model.eval()

    class MockLoader:
        def __iter__(self):
            for _ in range(3):
                yield {'label': torch.randint(0, 2, (10, 1)),
                       'smiles_feature': torch.randn(10, 100),
                       'exp_feature': torch.randn(10, 800)}

    results = bootstrap_evaluate(model, None, MockLoader(), 'cpu', n_bootstrap=5)
    assert 'mean' in results
    assert 'ci_lo' in results
    assert 'ci_hi' in results
    assert len(results['predictions']) == 30
    assert len(results['labels']) == 30
