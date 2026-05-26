"""SUAD-NR v3.2 — Enhancement modules for SUAD active transfer learning.

Modules:
    - NRLoss:         Noise-Robust loss with domain confidence priors
    - ScaleAdapter:   Scale-aware adaptive mixing weights
    - bootstrap_evaluate: Patient-set bootstrap evaluation
"""

from .nr_loss import NRLoss, DOMAIN_CONFIDENCE_PRIOR, resolve_domain_rho
from .scale_adapter import ScaleAdapter


def bootstrap_evaluate(*args, **kwargs):
    """Lazy-loaded wrapper to avoid heavy sklearn import at package init."""
    from .bootstrap_eval import bootstrap_evaluate as _fn
    return _fn(*args, **kwargs)


__all__ = [
    'NRLoss', 'DOMAIN_CONFIDENCE_PRIOR', 'ScaleAdapter',
    'resolve_domain_rho', 'bootstrap_evaluate',
]
