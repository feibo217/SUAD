"""Tests for SUAD_1 certainty_set + current uncertainty combined selection."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

pytest.importorskip("torch")

from al_strategies.suad import SUAD_1


def _make_strategy(pool_size=20):
    args = SimpleNamespace(
        AL=SimpleNamespace(
            certainty_hist_weight=0.3,
            certainty_confident_penalty=0.2,
            certainty_medium_weight=0.1,
            certainty_candidate_min_ratio=0.05,
            certainty_candidate_batch_mult=10,
            minority_class_ratio=0.1,
            imbalance_strategy=False,
            diversity_method='KMeans',
            KMeans_center_nums=5,
            HNSW_n_neighbors=20,
            total_budget=2000,
            num_rounds=10,
        ),
        batch_size=32,
        predict_task='Classification',
    )
    strategy = SUAD_1.__new__(SUAD_1)
    strategy.args = args
    strategy.train_idx = np.arange(pool_size)
    strategy.certainty_set = strategy._initialize_certainty_set()
    return strategy


def test_combined_score_boosts_repeated_uncertainty():
    strategy = _make_strategy(pool_size=5)
    idxs_unlabeled = np.arange(5)
    # 样本 0 历史上多次高不确定
    strategy.certainty_set['Uncertainty_score'][0] = 5.0
    strategy.certainty_set['Positive_certainty_score'][4] = 5.0

    uncertainty = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])
    combined = strategy._compute_combined_uncertainty_scores(idxs_unlabeled, uncertainty, None)

    assert combined[0].item() > combined[4].item()


def test_select_prefers_high_combined_over_raw_uncertainty_order():
    strategy = _make_strategy(pool_size=4)
    strategy.certainty_set['Uncertainty_score'][2] = 10.0

    combined = torch.tensor([0.9, 0.8, 0.7, 0.1])
    high_pool = np.array([0, 1, 2])
    selected = strategy._select_uncertainty_and_minority_samples(
        high_pool, np.array([]), n=10, logger=None, al_round=1,
        combined_scores=combined,
    )
    assert 2 in selected
    assert selected[0] == 0


def test_candidate_pool_scales_with_batch_size():
    strategy = _make_strategy()
    n_pool = strategy._uncertainty_candidate_pool_size(1000, batch_size=200)
    assert n_pool == 1000  # capped by pool size; 10 * batch_size would be 2000
    n_pool_small = strategy._uncertainty_candidate_pool_size(5000, batch_size=50)
    assert n_pool_small >= 500  # 10 * 50
