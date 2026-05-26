"""Unit tests for MMETrainer module."""
import pytest

try:
    from domain_adaptation import MMETrainer
    HAS_DEPS = True
except Exception:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="Full deps (sklearn/torch) not available")


def test_mme_trainer_exists():
    from domain_adaptation import MMETrainer
    assert MMETrainer is not None


def test_mme_trainer_has_adapt_method():
    from domain_adaptation import MMETrainer
    assert hasattr(MMETrainer, 'adapt')
    assert callable(getattr(MMETrainer, 'adapt'))
