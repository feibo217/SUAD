"""Strategy registry — migrated from sample.py top-level al_dict / register_strategy / get_strategy."""

al_dict = {}


def register_strategy(name):
    def decorator(cls):
        al_dict[name] = cls
        return cls
    return decorator


def get_strategy(sample, *args):
    if sample not in al_dict:
        try:
            from . import load_all_strategies
            load_all_strategies()
        except Exception:
            pass
    if sample not in al_dict:
        raise NotImplementedError(
            f"Strategy '{sample}' not registered. Available: {list(al_dict.keys())}"
        )
    return al_dict[sample](*args)
