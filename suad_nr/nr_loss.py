"""NR-Loss: Noise-Robust Loss with domain-level priors (SUAD-NR improvement 2).

Based on Symmetric Cross Entropy (Wang et al., ICCV 2019).
NR-Loss = rho * CE + (1 - rho) * SCE, where rho is a domain-level confidence prior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


DOMAIN_CONFIDENCE_PRIOR = {
    'cell_line': 0.95,
    'organoid': 0.85,
}


class NRLoss(nn.Module):
    """Noise-Robust Loss = rho * CE + (1 - rho) * SCE, rho is domain-level prior."""

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, num_classes: int = 2):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, labels: torch.Tensor,
                domain_rho: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:     [B, C] raw model output
            labels:     [B] long class indices
            domain_rho: [B] float in [0, 1], per-sample domain confidence prior
        Returns:
            scalar loss
        """
        ce = F.cross_entropy(logits, labels, reduction='none')

        pred = F.softmax(logits, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)
        label_one_hot = F.one_hot(labels, self.num_classes).float()
        label_one_hot = torch.clamp(label_one_hot, min=1e-4, max=1.0)
        rce = (-torch.sum(pred * torch.log(label_one_hot), dim=1))

        sce = self.alpha * ce + self.beta * rce

        loss = domain_rho * ce + (1 - domain_rho) * sce

        return loss.mean()


def resolve_domain_rho(args) -> float:
    """Domain confidence prior rho for NR-Loss (from target domain type in config)."""
    suad_nr = getattr(args, 'SUAD_NR', None)
    rho_map = None
    if suad_nr is not None:
        nr_loss_cfg = getattr(suad_nr, 'nr_loss', None)
        if nr_loss_cfg is not None and getattr(nr_loss_cfg, 'domain_rho', None) is not None:
            try:
                from omegaconf import OmegaConf
                rho_map = OmegaConf.to_container(nr_loss_cfg.domain_rho, resolve=True)
            except Exception:
                rho_map = dict(nr_loss_cfg.domain_rho)

    if not rho_map:
        rho_map = dict(DOMAIN_CONFIDENCE_PRIOR)

    meta = getattr(args, 'domain_meta', None)
    domain_meta = {}
    if meta is not None:
        try:
            from omegaconf import OmegaConf
            if OmegaConf.is_config(meta):
                domain_meta = OmegaConf.to_container(meta, resolve=True) or {}
        except Exception:
            pass
        if isinstance(meta, dict):
            domain_meta = meta

    domain_type = domain_meta.get('target_type')
    if domain_type is None:
        pair = str(getattr(args, 'domain_pair', '') or getattr(args, '_run_method', ''))
        domain_type = 'organoid' if 'organoid' in pair.lower() else 'cell_line'

    if domain_type in rho_map:
        return float(rho_map[domain_type])
    return float(rho_map.get('cell_line', DOMAIN_CONFIDENCE_PRIOR['cell_line']))
