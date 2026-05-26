"""AL strategies package — split from the monolithic sample.py.

All strategies register themselves via @register_strategy when imported.
Call load_all_strategies() explicitly, or strategies auto-load on first get_strategy() call.
"""

import importlib
import warnings

from .registry import register_strategy, get_strategy, al_dict

_loaded = False

# Core strategies used by fig5 scripts; optional extras may be absent in partial checkouts.
_STRATEGY_MODULES = (
    'random_sampling',
    'margin',
    'kmeans',
    'coreset',
    'entropy',
    'badge',
    'typiclust',
    'alpha_mix',
    'cluster_knn',
    'seals',
    'suad',
)

_LEGACY_MODULES = (
    'dal',
    'anchoral',
    'cal',
    'real',
    'dropquery',
    'probcover',
    'hnsw_strategy',
)


def _import_submodule(module_name: str, *, package: str = __name__, required: bool = False) -> bool:
    """Import one strategy submodule; return False if missing."""
    try:
        importlib.import_module(f'.{module_name}', package)
        return True
    except ImportError as exc:
        if required:
            raise
        warnings.warn(
            f'al_strategies: skipped optional module "{module_name}" ({exc})',
            ImportWarning,
            stacklevel=3,
        )
        return False


def load_all_strategies():
    """Eagerly import strategy modules to populate al_dict (missing modules are skipped)."""
    global _loaded
    if _loaded:
        return

    for name in _STRATEGY_MODULES:
        _import_submodule(name, required=(name in ('random_sampling', 'suad')))

    for name in _LEGACY_MODULES:
        try:
            importlib.import_module(f'.legacy.{name}', __name__)
        except ImportError as exc:
            warnings.warn(
                f'al_strategies: skipped legacy module "{name}" ({exc})',
                ImportWarning,
                stacklevel=2,
            )

    _loaded = True


try:
    load_all_strategies()
except Exception:
    pass

__all__ = ['register_strategy', 'get_strategy', 'al_dict', 'load_all_strategies']
