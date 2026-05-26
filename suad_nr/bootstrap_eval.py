"""Bootstrap evaluation for experiment 3 (patient inference).

Computes AUC / AUPRC with 95% confidence intervals via bootstrap resampling.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score


def bootstrap_evaluate(model, args, patient_loader, device, n_bootstrap=10):
    """Run bootstrap evaluation on patient test set.

    Args:
        model: trained model (already loaded with best checkpoint)
        args: config namespace
        patient_loader: DataLoader for patient test.csv
        device: torch device
        n_bootstrap: number of bootstrap resamples

    Returns:
        dict with keys 'mean', 'ci_lo', 'ci_hi', 'predictions', 'labels'
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in patient_loader:
            _, logits, _, _ = model(args, batch, device)
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_preds.append(probs)
            all_labels.append(batch['label'].squeeze().cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    metrics_bs = []
    n = len(labels)
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        try:
            auc = roc_auc_score(labels[idx], preds[idx])
            auprc = average_precision_score(labels[idx], preds[idx])
        except ValueError:
            continue
        metrics_bs.append({'auc': auc, 'auprc': auprc})

    if not metrics_bs:
        return {'mean': {}, 'ci_lo': {}, 'ci_hi': {},
                'predictions': preds, 'labels': labels}

    return {
        'mean': {k: float(np.mean([m[k] for m in metrics_bs])) for k in metrics_bs[0]},
        'ci_lo': {k: float(np.percentile([m[k] for m in metrics_bs], 2.5)) for k in metrics_bs[0]},
        'ci_hi': {k: float(np.percentile([m[k] for m in metrics_bs], 97.5)) for k in metrics_bs[0]},
        'predictions': preds,
        'labels': labels,
    }
