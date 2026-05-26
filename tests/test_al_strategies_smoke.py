"""Smoke test for AL strategies module after sample.py split."""
import pytest

try:
    from al_strategies import al_dict, load_all_strategies
    load_all_strategies()
    HAS_DEPS = len(al_dict) > 0
except Exception:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="Full deps (sklearn/torch) not available")


def test_registry_imports():
    from al_strategies.registry import al_dict, register_strategy, get_strategy
    assert callable(register_strategy)
    assert callable(get_strategy)


def test_base_class_importable():
    from al_strategies.base import SamplingStrategy
    assert SamplingStrategy is not None


def test_all_strategies_registered():
    from al_strategies import al_dict
    expected_keys = [
        'uniform', 'margin', 'KMeans', 'Coreset', 'entropy',
        'BADGE', 'SUAD', 'SUAD_1', 'alpha_mix', 'Typiclust',
        'ProbCover', 'HNSW',
        'seals_uniform', 'seals_entropy', 'seals_MLP', 'seals_margin', 'seals_ID',
        'cluster_Knn_Margin', 'cluster_Knn_uncertainty',
    ]
    for key in expected_keys:
        assert key in al_dict, f"Strategy '{key}' not registered. Available: {list(al_dict.keys())}"


def test_get_strategy_raises_on_unknown():
    from al_strategies import get_strategy
    with pytest.raises(NotImplementedError):
        get_strategy('nonexistent_strategy_xyz')
