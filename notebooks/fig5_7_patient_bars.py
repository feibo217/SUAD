"""Figure 5.7: Patient inference bootstrap results (bar chart with CI).

Usage:
    python notebooks/fig5_7_patient_bars.py --results results/mock/exp3_patient --output figures/fig5_7.png
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 11


METHOD_COLORS = {
    'cell_only': '#888888',
    'full_organoid': '#2196F3',
    'ascent_hybrid': '#FF9800',
    'suad_nr': '#E91E63',
}

METHOD_LABELS = {
    'cell_only': 'Cell-only\nBaseline',
    'full_organoid': 'Cell+Full\nOrganoid',
    'ascent_hybrid': 'ASCENT-\nHybrid',
    'suad_nr': 'SUAD-NR\n(Ours)',
}


def plot_patient_bars(results_dir: str, output_path: str):
    json_path = os.path.join(results_dir, 'bootstrap_results.json')
    with open(json_path) as f:
        results = json.load(f)
    
    domains = sorted(set(r['domain'] for r in results))
    methods = list(METHOD_COLORS.keys())
    
    fig, axes = plt.subplots(1, len(domains), figsize=(5 * len(domains), 5), sharey=True)
    if len(domains) == 1:
        axes = [axes]
    
    for ax, domain in zip(axes, domains):
        domain_results = [r for r in results if r['domain'] == domain]
        
        auc_means = []
        auc_ci_lo = []
        auc_ci_hi = []
        colors = []
        labels = []
        
        for method in methods:
            method_results = [r for r in domain_results if r['method'] == method]
            if not method_results:
                continue
            
            all_aucs = [r['mean']['auc'] for r in method_results]
            mean_auc = np.mean(all_aucs)
            ci_lo = np.mean([r['ci_lo']['auc'] for r in method_results])
            ci_hi = np.mean([r['ci_hi']['auc'] for r in method_results])
            
            auc_means.append(mean_auc)
            auc_ci_lo.append(mean_auc - ci_lo)
            auc_ci_hi.append(ci_hi - mean_auc)
            colors.append(METHOD_COLORS[method])
            labels.append(METHOD_LABELS[method])
        
        x = np.arange(len(auc_means))
        bars = ax.bar(x, auc_means, color=colors, width=0.6, alpha=0.85,
                      edgecolor='white', linewidth=0.8)
        ax.errorbar(x, auc_means, yerr=[auc_ci_lo, auc_ci_hi],
                    fmt='none', color='black', capsize=4, linewidth=1.5)
        
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0.45, 0.95)
        ax.set_ylabel('AUC' if ax == axes[0] else '', fontsize=12)
        ax.set_title(domain.replace('_', ' '), fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        for bar, val in zip(bars, auc_means):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    fig.suptitle('Experiment 3: Patient Inference (Bootstrap AUC with 95% CI)',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, default='results/mock/exp3_patient')
    parser.add_argument('--output', type=str, default='figures/fig5_7.png')
    args = parser.parse_args()
    plot_patient_bars(args.results, args.output)
