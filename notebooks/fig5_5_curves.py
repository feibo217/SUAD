"""Figure 5.5/5.6: Active Learning curves from real training outputs.

Scans checkpoints/{dataset}/AL/*/AL_results.csv (test-set metrics per AL round).
Does not use result/*/val_results.csv (validation logs during retraining).

Usage:
    python notebooks/fig5_5_curves.py --dataset GDSC2_AUC_crossdomain
    python notebooks/fig5_5_curves.py --dataset PRISM_AUC_crossdomain --output figures/fig5_6.png
    python notebooks/fig5_5_curves.py --dataset GDSC2_AUC_crossdomain --seeds 42 100 2024
"""

from __future__ import annotations

import os
import re
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 11

# 目录名 -> 图例 key（目录名现为 --method：random/margin/kmeans/suad_v1/suad_nr）
AL_START_TO_METHOD = {
    'uniform': 'random',
    'random': 'random',
    'margin': 'margin',
    'KMeans': 'kmeans',
    'kmeans': 'kmeans',
    'BADGE': 'badge',
    'badge': 'badge',
    'Coreset': 'coreset',
    'coreset': 'coreset',
    'alpha_mix': 'alpha_mix',
    'entropy': 'entropy',
    'Typiclust': 'typiclust',
    'typiclust': 'typiclust',
    'cluster_Knn_Margin': 'ascent_hybrid',
    'ascent_hybrid': 'ascent_hybrid',
    'SUAD_1': 'suad_v1',
    'suad_v1': 'suad_v1',
    'suad_nr': 'suad_nr',
    'SUAD': 'suad_v1',
}

METHOD_STYLES = {
    'random':        {'color': '#888888', 'ls': '--',  'marker': 'o', 'label': 'Random'},
    'margin':        {'color': '#2196F3', 'ls': '-.',  'marker': 's', 'label': 'Margin'},
    'kmeans':        {'color': '#4CAF50', 'ls': ':',   'marker': '^', 'label': 'KMeans'},
    'badge':         {'color': '#00BCD4', 'ls': '-.',  'marker': 'P', 'label': 'BADGE'},
    'coreset':       {'color': '#795548', 'ls': ':',   'marker': 'h', 'label': 'Coreset'},
    'alpha_mix':     {'color': '#3F51B5', 'ls': '--',  'marker': 'X', 'label': 'AlphaMix'},
    'entropy':       {'color': '#FF5722', 'ls': '-.',  'marker': 'd', 'label': 'Entropy'},
    'typiclust':     {'color': '#673AB7', 'ls': '--',  'marker': 'H', 'label': 'Typiclust'},
    'ascent_hybrid': {'color': '#FF9800', 'ls': '-',   'marker': 'D', 'label': 'ASCENT-Hybrid'},
    'suad_v1':       {'color': '#9C27B0', 'ls': '-',   'marker': 'v', 'label': 'SUAD v1'},
    'suad_nr':       {'color': '#E91E63', 'ls': '-',   'marker': '*', 'label': 'SUAD-NR (Ours)'},
}

DEFAULT_STYLE = {'color': '#607D8B', 'ls': '-', 'marker': 'x', 'label': None}


def parse_run_dir_name(dirname: str) -> Tuple[str, str, str]:
    """Parse AL run folder: {AL_START}_{al_runs}_{run_times} e.g. uniform__42, SUAD_1__42."""
    name = dirname
    if name.endswith('_regression'):
        name = name[: -len('_regression')]

    if '__' in name:
        al_start, seed = name.split('__', 1)
        return al_start, '', seed

    match = re.match(r'^(.+)_(\d+)$', name)
    if match:
        return match.group(1), '', match.group(2)

    return name, '', '0'


def round_to_budget(
    al_round: int,
    total_budget: int = 2000,
    num_rounds: int = 10,
    start_data: int = 100,
) -> int:
    per_round = total_budget / num_rounds
    if al_round <= 0:
        return int(start_data)
    return int(start_data + al_round * per_round)


def discover_al_runs(
    checkpoints_root: str = 'checkpoints',
    dataset: Optional[str] = None,
    seeds: Optional[List[str]] = None,
) -> List[dict]:
    """Find all AL_results.csv under checkpoints/[dataset]/AL/ (and legacy checkpoints/AL/)."""
    runs: List[dict] = []
    seeds_set = set(seeds) if seeds else None

    scan_roots: List[Tuple[str, str]] = []
    if dataset:
        scan_roots.append((dataset, os.path.join(checkpoints_root, dataset, 'AL')))
    else:
        if os.path.isdir(checkpoints_root):
            for entry in sorted(os.listdir(checkpoints_root)):
                al_dir = os.path.join(checkpoints_root, entry, 'AL')
                if os.path.isdir(al_dir):
                    scan_roots.append((entry, al_dir))

    # 旧版扁平目录 checkpoints/AL/（仅在没有指定 dataset 或指定 dataset 下无结果时扫描）
    if dataset is None or not scan_roots:
        legacy_al = os.path.join(checkpoints_root, 'AL')
        if os.path.isdir(legacy_al):
            scan_roots.append((dataset or 'legacy', legacy_al))

    seen_paths = set()
    for ds_name, al_root in scan_roots:
        if not os.path.isdir(al_root):
            continue
        for run_name in sorted(os.listdir(al_root)):
            run_dir = os.path.join(al_root, run_name)
            csv_path = os.path.join(run_dir, 'AL_results.csv')
            if not os.path.isdir(run_dir) or not os.path.isfile(csv_path):
                continue
            if csv_path in seen_paths:
                continue
            seen_paths.add(csv_path)

            al_start, al_runs, seed = parse_run_dir_name(run_name)
            if seeds_set is not None and seed not in seeds_set:
                continue

            method_key = AL_START_TO_METHOD.get(al_start, al_start)
            if al_start in METHOD_STYLES:
                method_key = al_start
            runs.append({
                'dataset': ds_name,
                'run_dir': run_dir,
                'csv_path': csv_path,
                'al_start': al_start,
                'method': method_key,
                'seed': seed,
                'al_runs': al_runs,
            })

    return runs


def load_al_results_csv(
    csv_path: str,
    metric: str = 'AUC',
    start_round: int = 0,
    end_round: Optional[int] = None,
    total_budget: int = 2000,
    num_rounds: int = 10,
    start_data: int = 100,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    round_col = 'AL_ROUND' if 'AL_ROUND' in df.columns else df.columns[0]
    metric_col = metric if metric in df.columns else metric.upper()
    if metric_col not in df.columns:
        raise KeyError(f'Metric {metric!r} not in {csv_path}, columns={list(df.columns)}')

    df = df.copy()
    df[round_col] = pd.to_numeric(df[round_col], errors='coerce').astype(int)
    df[metric_col] = pd.to_numeric(df[metric_col], errors='coerce')
    df = df.sort_values(round_col)

    if end_round is not None:
        df = df[(df[round_col] >= start_round) & (df[round_col] <= end_round)]
    else:
        df = df[df[round_col] >= start_round]

    df['round'] = df[round_col].astype(int)
    df['auc'] = df[metric_col].astype(float)
    df['budget'] = df['round'].apply(
        lambda r: round_to_budget(int(r), total_budget, num_rounds, start_data)
    )
    return df[['round', 'budget', 'auc']]


def aggregate_runs_to_curves(
    runs: List[dict],
    metric: str = 'AUC',
    start_round: int = 0,
    end_round: Optional[int] = None,
    total_budget: int = 2000,
    num_rounds: int = 10,
    start_data: int = 100,
) -> pd.DataFrame:
    """One row per (method, seed, round) with auc and budget."""
    frames = []
    for run in runs:
        try:
            curve = load_al_results_csv(
                run['csv_path'], metric=metric,
                start_round=start_round, end_round=end_round,
                total_budget=total_budget, num_rounds=num_rounds,
                start_data=start_data,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            print(f'[skip] {run["csv_path"]}: {exc}')
            continue
        curve['method'] = run['method']
        curve['al_start'] = run['al_start']
        curve['seed'] = run['seed']
        curve['dataset'] = run['dataset']
        curve['run_dir'] = run['run_dir']
        frames.append(curve)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def plot_al_curves_from_checkpoints(
    df: pd.DataFrame,
    output_path: str,
    title: Optional[str] = None,
    x_axis: str = 'budget',
    y_label: str = 'AUC',
    method_order: Optional[List[str]] = None,
) -> None:
    if df.empty:
        raise RuntimeError('No AL_results.csv found or all files failed to load.')

    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
    x_col = 'budget' if x_axis == 'budget' else 'round'

    methods_in_data = df['method'].unique().tolist()
    if method_order:
        plot_methods = [m for m in method_order if m in methods_in_data]
        plot_methods += [m for m in methods_in_data if m not in plot_methods]
    else:
        plot_methods = [m for m in METHOD_STYLES if m in methods_in_data]
        plot_methods += [m for m in methods_in_data if m not in plot_methods]

    print(f'Plotting methods: {plot_methods}')
    for method in plot_methods:
        subset = df[df['method'] == method]
        if subset.empty:
            continue

        style = METHOD_STYLES.get(method, {**DEFAULT_STYLE, 'label': method})
        label = style.get('label') or method

        grouped = subset.groupby(x_col)['auc'].agg(['mean', 'std', 'count']).reset_index()
        grouped['std'] = grouped['std'].fillna(0)

        ax.plot(
            grouped[x_col], grouped['mean'],
            color=style['color'], linestyle=style['ls'],
            marker=style['marker'], markersize=6,
            linewidth=2, label=label,
        )
        if (grouped['count'] > 1).any():
            ax.fill_between(
                grouped[x_col],
                grouped['mean'] - grouped['std'],
                grouped['mean'] + grouped['std'],
                alpha=0.12, color=style['color'],
            )

    ax.set_xlabel('Annotation Budget' if x_axis == 'budget' else 'Active Learning Round', fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_ylim(0.50, 0.95)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if title:
        ax.set_title(title, fontsize=13, fontweight='bold')
    else:
        ds = df['dataset'].iloc[0]
        ax.set_title(f'Active Learning — {ds} ({y_label})', fontsize=13, fontweight='bold')

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot AL curves from checkpoints/*/AL/AL_results.csv')
    parser.add_argument('--dataset', type=str, default='GDSC2_AUC_crossdomain',
                        help='Dataset folder under checkpoints/ (e.g. GDSC2_AUC_crossdomain)')
    parser.add_argument('--checkpoints_root', type=str, default='checkpoints')
    parser.add_argument('--metric', type=str, default='AUC',
                        help='Column in AL_results.csv (AUC, PRC, F1, ...)')
    parser.add_argument('--seeds', type=str, nargs='*', default=None,
                        help='Only include these run_times seeds (default: all found)')
    parser.add_argument('--start_round', type=int, default=0)
    parser.add_argument('--end_round', type=int, default=None)
    parser.add_argument('--total_budget', type=int, default=2000)
    parser.add_argument('--num_rounds', type=int, default=10)
    parser.add_argument('--start_data', type=int, default=100)
    parser.add_argument('--x_axis', choices=('budget', 'round'), default='budget')
    parser.add_argument('--output', type=str, default='figures/fig5_5.png')
    parser.add_argument('--export_csv', type=str, default=None,
                        help='Optional: save aggregated long table for reuse')
    parser.add_argument('--title', type=str, default=None)
    args = parser.parse_args()

    runs = discover_al_runs(args.checkpoints_root, args.dataset, args.seeds)
    if not runs:
        raise SystemExit(
            f'No AL_results.csv under {args.checkpoints_root}/{args.dataset}/AL/\n'
            f'Run train.py first, e.g. fig5_5_cell2cell_baselines.sh'
        )

    print(f'Found {len(runs)} run(s):')
    for r in runs:
        print(f"  [{r['method']}] seed={r['seed']} al_start={r['al_start']} -> {r['csv_path']}")

    df = aggregate_runs_to_curves(
        runs, metric=args.metric,
        start_round=args.start_round, end_round=args.end_round,
        total_budget=args.total_budget, num_rounds=args.num_rounds,
        start_data=args.start_data,
    )
    if df.empty:
        raise SystemExit('No valid curves loaded.')

    if args.export_csv:
        os.makedirs(os.path.dirname(args.export_csv) or '.', exist_ok=True)
        df.to_csv(args.export_csv, index=False)
        print(f'Exported: {args.export_csv}')

    plot_al_curves_from_checkpoints(
        df, args.output, title=args.title, x_axis=args.x_axis,
        y_label=args.metric,
    )


if __name__ == '__main__':
    main()
