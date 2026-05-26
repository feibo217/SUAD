"""ScaleAdapter: Scale-aware adaptive mixing weights (SUAD-NR improvement 1).

Heuristically adjusts SUAD's uncertainty / diversity / pseudo-label weights
based on target domain size N_t (large / medium / small).
"""


class ScaleAdapter:
    """Adjust SUAD internal sampling weights based on target domain scale.

    Usage: injected into SUAD_1 via ALTrainer when args.SUAD_NR.scale_adapter.enabled.
    When disabled, SUAD_1 falls back to its original static weights.
    """

    def __init__(self, n_target: int, total_cycles: int,
                 thresholds: dict = None):
        self.n_target = n_target
        self.total_cycles = total_cycles
        self.thresholds = thresholds or {'large': 5000, 'medium': 500}
        self.regime = self._classify(n_target)

    def _classify(self, n: int) -> str:
        if n >= self.thresholds['large']:
            return 'large'
        elif n >= self.thresholds['medium']:
            return 'medium'
        else:
            return 'small'

    def get_weights(self, cycle: int) -> dict:
        """Return {'w_unc': float, 'w_div': float, 'w_pseudo': float} summing to 1.

        large:  ramp from diversity-heavy to uncertainty-heavy over cycles
        medium: static mix (diversity-dominant)
        small:  static mix (pseudo-label dominant)
        """
        if self.regime == 'large':
            progress = cycle / max(self.total_cycles - 1, 1)
            w_unc = 0.2 + 0.3 * progress
            w_div = 0.8 - 0.3 * progress
            w_pseudo = 0.0
        elif self.regime == 'medium':
            w_unc = 0.3
            w_div = 0.5
            w_pseudo = 0.2
        else:
            w_unc = 0.1
            w_div = 0.4
            w_pseudo = 0.5
        return {'w_unc': w_unc, 'w_div': w_div, 'w_pseudo': w_pseudo}

    def get_kmeans_k(self, batch_size: int) -> int:
        """Dynamic cluster count per cycle budget."""
        return max(min(batch_size * 2, self.n_target // 10), 50)
