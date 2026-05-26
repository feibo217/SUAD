"""Figure 5.8-5.11: Ablation study bar charts.

Usage:
    python notebooks/fig5_ablation.py --results results/mock/ablation --output figures/fig5_ablation.png
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 11


ABLATION_COLORS = {
    'SUAD v1 (baseline)': '#9C27B0',
    'SUAD-NR (full)': '#E91E63',
    'SUAD-NR w/o NR-Loss': '#FF9800',
    'SUAD-NR w/o ScaleAdapter': '#4CAF50',
    'SUAD-NR + MMD (instead of MME)': '#2196F3',
    'SUAD-NR + AdaBN (instead of MME)': '#00BCD4',
}


def plot_ablation(results_dir: str, output_path: str):
    csv_path = os.path.join(results_dir, 'ablation_results.csv')
    df = pd.read_csv(csv_path)
    
    methods = df['method'].unique()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for ax, metric, metric_label in [(ax1, 'auc', 'AUC'), (ax2, 'auprc', 'AUPRC')]:
        means = []
        stds = []
        colors = []
        labels = []
        
        for method in methods:
            subset = df[df['method'] == method]
            means.append(subset[metric].mean())
            stds.append(subset[metric].std())
            colors.append(ABLATION_COLORS.get(method, '#888888'))
            labels.append(method)
        
        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=stds, color=colors, width=0.65,
                      alpha=0.85, capsize=4, edgecolor='white', linewidth=0.8,
                      error_kw={'linewidth': 1.5})
        
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8.5)
        ax.set_ylabel(metric_label, fontsize=12)
        ax.set_title(f'Ablation Study — {metric_label}', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        ymin = min(means) - max(stds) - 0.03
        ax.set_ylim(max(0.6, ymin), min(1.0, max(means) + max(stds) + 0.04))
        
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, default='results/mock/ablation')
    parser.add_argument('--output', type=str, default='figures/fig5_ablation.png')
    args = parser.parse_args()
    plot_ablation(args.results, args.output)
