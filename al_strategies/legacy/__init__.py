"""Legacy / experimental AL strategies — kept for backward compatibility."""

import importlib
import warnings

_LEGACY_NAMES = (
    'dal',
    'anchoral',
    'cal',
    'real',
    'dropquery',
    'probcover',
    'hnsw_strategy',
)


def _load_legacy(name: str) -> None:
    try:
        importlib.import_module(f'.{name}', __name__)
    except ImportError as exc:
        warnings.warn(
            f'al_strategies.legacy: skipped "{name}" ({exc})',
            ImportWarning,
            stacklevel=2,
        )


for _name in _LEGACY_NAMES:
    _load_legacy(_name)
