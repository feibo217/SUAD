"""Unit tests for ScaleAdapter module."""
import pytest
from suad_nr.scale_adapter import ScaleAdapter


def test_large_regime():
    sa = ScaleAdapter(n_target=8000, total_cycles=10)
    assert sa.regime == 'large'
    w = sa.get_weights(0)
    assert abs(w['w_unc'] + w['w_div'] + w['w_pseudo'] - 1.0) < 1e-6


def test_medium_regime():
    sa = ScaleAdapter(n_target=2000, total_cycles=10)
    assert sa.regime == 'medium'
    w = sa.get_weights(5)
    assert w['w_div'] > w['w_unc']


def test_small_regime():
    sa = ScaleAdapter(n_target=200, total_cycles=10)
    assert sa.regime == 'small'
    w = sa.get_weights(3)
    assert w['w_pseudo'] > w['w_unc']


def test_weight_progression_large():
    sa = ScaleAdapter(n_target=10000, total_cycles=10)
    w0 = sa.get_weights(0)
    w9 = sa.get_weights(9)
    assert w9['w_unc'] > w0['w_unc']
    assert w9['w_div'] < w0['w_div']


def test_kmeans_k():
    sa = ScaleAdapter(n_target=5000, total_cycles=10)
    k = sa.get_kmeans_k(batch_size=200)
    assert k >= 50
    assert k <= 5000
