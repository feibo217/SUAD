"""Figure 5.12: t-SNE visualization of sample selection quality.

Compares SUAD-NR selected samples vs Random in t-SNE embedding space.
Shows how SUAD-NR covers the data manifold more uniformly.

Usage:
    python scripts/fig5_12_tsne.py --results results/mock/tsne --output figures/fig5_12.png
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 11


def plot_tsne(results_dir: str, output_path: str):
    methods = ['random', 'suad_nr']
    titles = ['Random Sampling', 'SUAD-NR (Ours)']
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for ax, method, title in zip(axes, methods, titles):
        fpath = os.path.join(results_dir, f'{method}_tsne.npz')
        data = np.load(fpath)
        embeddings = data['embeddings']
        labels = data['labels']
        is_selected = data['is_selected'].astype(bool)
        
        unselected = ~is_selected
        scatter_bg = ax.scatter(
            embeddings[unselected, 0], embeddings[unselected, 1],
            c=labels[unselected], cmap='Set2', alpha=0.3, s=15,
            edgecolors='none'
        )
        
        ax.scatter(
            embeddings[is_selected, 0], embeddings[is_selected, 1],
            c=labels[is_selected], cmap='Set2', alpha=0.95, s=60,
            edgecolors='black', linewidths=1.0, marker='*',
            zorder=5
        )
        
        n_selected = is_selected.sum()
        ax.set_title(f'{title}\n(n_selected={n_selected})', fontsize=12, fontweight='bold')
        ax.set_xlabel('t-SNE dim 1')
        ax.set_ylabel('t-SNE dim 2')
        ax.grid(True, alpha=0.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    fig.suptitle('Sample Selection Quality: t-SNE Visualization',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, default='results/mock/tsne')
    parser.add_argument('--output', type=str, default='figures/fig5_12.png')
    args = parser.parse_args()
    plot_tsne(args.results, args.output)
