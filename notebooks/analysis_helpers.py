"""Shared helper functions for notebooks and plotting scripts.

Provides consistent styling, data loading, and metric computation
for all figure-generating scripts in this project.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib


def set_paper_style():
    """Set matplotlib style consistent with thesis figures."""
    matplotlib.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


METHOD_PALETTE = {
    'random': '#888888',
    'margin': '#2196F3',
    'kmeans': '#4CAF50',
    'ascent_hybrid': '#FF9800',
    'suad_v1': '#9C27B0',
    'suad_nr': '#E91E63',
    'cell_only': '#888888',
    'full_organoid': '#2196F3',
}

METHOD_LABELS = {
    'random': 'Random',
    'margin': 'Margin',
    'kmeans': 'KMeans',
    'ascent_hybrid': 'ASCENT-Hybrid',
    'suad_v1': 'SUAD v1',
    'suad_nr': 'SUAD-NR (Ours)',
    'cell_only': 'Cell-only Baseline',
    'full_organoid': 'Cell+Full Organoid',
}


def load_al_curves(results_dir: str) -> pd.DataFrame:
    """Load AL curve CSV from results directory."""
    csv_path = os.path.join(results_dir, 'al_curves.csv')
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"AL curves not found at {csv_path}")


def load_bootstrap_results(results_dir: str) -> list:
    """Load bootstrap JSON results."""
    json_path = os.path.join(results_dir, 'bootstrap_results.json')
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    raise FileNotFoundError(f"Bootstrap results not found at {json_path}")


def compute_summary_stats(df: pd.DataFrame, metric_col: str = 'auc',
                          group_cols=None) -> pd.DataFrame:
    """Compute mean ± std grouped by method and optionally other columns."""
    if group_cols is None:
        group_cols = ['method', 'budget']
    return df.groupby(group_cols)[metric_col].agg(['mean', 'std']).reset_index()


def save_figure(fig, output_path: str, formats=('png',)):
    """Save figure in one or more formats."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    base, _ = os.path.splitext(output_path)
    for fmt in formats:
        path = f'{base}.{fmt}'
        fig.savefig(path, dpi=300 if fmt == 'png' else None, bbox_inches='tight')
        print(f'Saved: {path}')
