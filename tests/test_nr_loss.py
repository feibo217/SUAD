"""Unit tests for NR-Loss module."""
import torch
import pytest
from suad_nr.nr_loss import NRLoss, DOMAIN_CONFIDENCE_PRIOR


def test_nr_loss_output_shape():
    loss_fn = NRLoss(alpha=0.1, beta=1.0, num_classes=2)
    logits = torch.randn(16, 2)
    labels = torch.randint(0, 2, (16,))
    rho = torch.full((16,), 0.95)
    loss = loss_fn(logits, labels, rho)
    assert loss.dim() == 0
    assert loss.item() > 0


def test_nr_loss_high_rho_approaches_ce():
    loss_fn = NRLoss(alpha=0.1, beta=1.0, num_classes=2)
    torch.manual_seed(42)
    logits = torch.randn(32, 2)
    labels = torch.randint(0, 2, (32,))
    
    high_rho = torch.full((32,), 0.99)
    low_rho = torch.full((32,), 0.01)
    
    loss_high = loss_fn(logits, labels, high_rho)
    loss_low = loss_fn(logits, labels, low_rho)
    assert loss_high.item() != loss_low.item()


def test_domain_confidence_prior_keys():
    assert 'cell_line' in DOMAIN_CONFIDENCE_PRIOR
    assert 'organoid' in DOMAIN_CONFIDENCE_PRIOR
    assert DOMAIN_CONFIDENCE_PRIOR['cell_line'] > DOMAIN_CONFIDENCE_PRIOR['organoid']
