"""Generate mock/simulated experiment results for visualization demo.

This produces realistic-looking AL curves, bootstrap metrics, and t-SNE embeddings
so that the plotting scripts can be tested without running actual GPU experiments.
"""

import os
import json
import numpy as np
import pandas as pd

np.random.seed(42)


def sigmoid(x, a=1, b=0):
    return 1 / (1 + np.exp(-a * (x - b)))


def generate_al_curve(method: str, n_rounds: int = 10, start_budget: int = 100,
                      budget_per_round: int = 200) -> pd.DataFrame:
    """Generate a realistic AL curve for a given method."""
    budgets = [start_budget + i * budget_per_round for i in range(n_rounds + 1)]
    
    method_params = {
        'random':        {'auc_max': 0.72, 'auc_start': 0.55, 'noise': 0.015, 'speed': 0.3},
        'margin':        {'auc_max': 0.76, 'auc_start': 0.56, 'noise': 0.012, 'speed': 0.35},
        'kmeans':        {'auc_max': 0.74, 'auc_start': 0.55, 'noise': 0.013, 'speed': 0.32},
        'ascent_hybrid': {'auc_max': 0.80, 'auc_start': 0.57, 'noise': 0.010, 'speed': 0.40},
        'suad_v1':       {'auc_max': 0.83, 'auc_start': 0.58, 'noise': 0.008, 'speed': 0.45},
        'suad_nr':       {'auc_max': 0.87, 'auc_start': 0.59, 'noise': 0.006, 'speed': 0.50},
    }
    
    params = method_params.get(method, method_params['random'])
    auc_range = params['auc_max'] - params['auc_start']
    
    aucs = []
    for i in range(n_rounds + 1):
        progress = sigmoid(i, a=params['speed'], b=n_rounds * 0.4)
        auc = params['auc_start'] + auc_range * progress + np.random.normal(0, params['noise'])
        aucs.append(np.clip(auc, 0.5, 0.98))
    
    return pd.DataFrame({
        'round': list(range(n_rounds + 1)),
        'budget': budgets,
        'auc': aucs,
        'method': method,
    })


def generate_bootstrap_results(method: str, domain: str) -> dict:
    """Generate mock bootstrap evaluation results for patient inference."""
    base_metrics = {
        'cell_only':     {'auc': 0.62, 'auprc': 0.55},
        'full_organoid': {'auc': 0.71, 'auprc': 0.64},
        'ascent_hybrid': {'auc': 0.74, 'auprc': 0.68},
        'suad_nr':       {'auc': 0.81, 'auprc': 0.76},
    }
    
    base = base_metrics.get(method, {'auc': 0.60, 'auprc': 0.53})
    noise_scale = 0.03
    
    auc_samples = np.random.normal(base['auc'], noise_scale, 10)
    auprc_samples = np.random.normal(base['auprc'], noise_scale, 10)
    
    return {
        'method': method,
        'domain': domain,
        'mean': {
            'auc': float(np.mean(auc_samples)),
            'auprc': float(np.mean(auprc_samples)),
        },
        'ci_lo': {
            'auc': float(np.percentile(auc_samples, 2.5)),
            'auprc': float(np.percentile(auprc_samples, 2.5)),
        },
        'ci_hi': {
            'auc': float(np.percentile(auc_samples, 97.5)),
            'auprc': float(np.percentile(auprc_samples, 97.5)),
        },
        'n_bootstrap': 10,
    }


def generate_tsne_embeddings(n_samples: int = 500, n_selected: int = 50) -> dict:
    """Generate mock t-SNE embeddings for visualization."""
    centers = np.array([[2, 3], [-2, -1], [4, -2], [-3, 3], [0, 0]])
    labels = np.random.choice(len(centers), n_samples)
    
    embeddings = np.zeros((n_samples, 2))
    for i, c in enumerate(centers):
        mask = labels == i
        n = mask.sum()
        embeddings[mask] = np.random.normal(c, 0.8, (n, 2))
    
    selected_idx = np.random.choice(n_samples, n_selected, replace=False)
    is_selected = np.zeros(n_samples, dtype=bool)
    is_selected[selected_idx] = True
    
    return {
        'embeddings': embeddings,
        'labels': labels,
        'is_selected': is_selected,
    }


def generate_ablation_results() -> pd.DataFrame:
    """Generate ablation results for NR-Loss, ScaleAdapter, DA methods."""
    configs = [
        ('SUAD v1 (baseline)',              0.83, 0.77),
        ('SUAD-NR (full)',                  0.87, 0.82),
        ('SUAD-NR w/o NR-Loss',            0.85, 0.79),
        ('SUAD-NR w/o ScaleAdapter',        0.84, 0.80),
        ('SUAD-NR + MMD (instead of MME)',  0.85, 0.79),
        ('SUAD-NR + AdaBN (instead of MME)', 0.84, 0.78),
    ]
    
    rows = []
    for name, auc_mean, auprc_mean in configs:
        for seed in [42, 100, 2024]:
            rows.append({
                'method': name,
                'seed': seed,
                'auc': auc_mean + np.random.normal(0, 0.012),
                'auprc': auprc_mean + np.random.normal(0, 0.015),
            })
    return pd.DataFrame(rows)


def main():
    os.makedirs('results/mock', exist_ok=True)
    os.makedirs('results/mock/exp1_cell2cell', exist_ok=True)
    os.makedirs('results/mock/exp2_cell2organoid', exist_ok=True)
    os.makedirs('results/mock/exp3_patient', exist_ok=True)
    os.makedirs('results/mock/ablation', exist_ok=True)
    os.makedirs('results/mock/tsne', exist_ok=True)
    
    # Experiment 1 & 2: AL curves
    methods = ['random', 'margin', 'kmeans', 'ascent_hybrid', 'suad_v1', 'suad_nr']
    seeds = [42, 100, 2024]
    
    for exp_name, domain in [('exp1_cell2cell', 'GDSC2'), ('exp2_cell2organoid', 'Organoid_COAD')]:
        all_curves = []
        for method in methods:
            for seed in seeds:
                np.random.seed(seed)
                df = generate_al_curve(method)
                df['seed'] = seed
                df['domain'] = domain
                all_curves.append(df)
        combined = pd.concat(all_curves, ignore_index=True)
        combined.to_csv(f'results/mock/{exp_name}/al_curves.csv', index=False)
        print(f'Generated: results/mock/{exp_name}/al_curves.csv')
    
    # Experiment 3: Bootstrap patient results
    patient_results = []
    for domain in ['Patient_COAD_TPM_GDSC', 'Patient_BLCA_TPM_GDSC']:
        for method in ['cell_only', 'full_organoid', 'ascent_hybrid', 'suad_nr']:
            for seed in seeds:
                np.random.seed(seed)
                res = generate_bootstrap_results(method, domain)
                res['seed'] = seed
                patient_results.append(res)
    
    with open('results/mock/exp3_patient/bootstrap_results.json', 'w') as f:
        json.dump(patient_results, f, indent=2)
    print('Generated: results/mock/exp3_patient/bootstrap_results.json')
    
    # t-SNE embeddings
    for method in ['random', 'suad_nr']:
        np.random.seed(42)
        data = generate_tsne_embeddings()
        np.savez(f'results/mock/tsne/{method}_tsne.npz', **data)
        print(f'Generated: results/mock/tsne/{method}_tsne.npz')
    
    # Ablation
    np.random.seed(42)
    ablation_df = generate_ablation_results()
    ablation_df.to_csv('results/mock/ablation/ablation_results.csv', index=False)
    print('Generated: results/mock/ablation/ablation_results.csv')
    
    print('\nAll mock data generated. Run plotting scripts to visualize.')


if __name__ == '__main__':
    main()
