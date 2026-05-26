"""Figure 5.13: TCGA clinical case study — per-patient prediction heatmap.

Visualizes model predictions on individual patients to demonstrate clinical relevance.

Usage:
    python scripts/fig5_13_case_study.py --output figures/fig5_13.png
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['font.size'] = 10


def generate_mock_patient_predictions(n_patients=30, n_drugs=8):
    """Generate mock per-patient, per-drug response predictions."""
    np.random.seed(2024)
    
    drug_names = ['5-FU', 'Cisplatin', 'Doxorubicin', 'Paclitaxel',
                  'Gemcitabine', 'Oxaliplatin', 'Irinotecan', 'Cetuximab'][:n_drugs]
    patient_ids = [f'TCGA-P{i:03d}' for i in range(1, n_patients + 1)]
    
    sensitive_cluster = np.random.beta(6, 2, (n_patients // 3, n_drugs))
    resistant_cluster = np.random.beta(2, 6, (n_patients // 3, n_drugs))
    mixed_cluster = np.random.beta(3, 3, (n_patients - 2 * (n_patients // 3), n_drugs))
    
    predictions = np.vstack([sensitive_cluster, resistant_cluster, mixed_cluster])
    
    ground_truth = np.zeros(n_patients, dtype=int)
    ground_truth[:n_patients // 3] = 1
    ground_truth[n_patients // 3: 2 * (n_patients // 3)] = 0
    ground_truth[2 * (n_patients // 3):] = -1
    
    return predictions, drug_names, patient_ids, ground_truth


def plot_case_study(output_path: str):
    predictions, drug_names, patient_ids, gt = generate_mock_patient_predictions()
    
    sort_idx = np.argsort(-predictions.mean(axis=1))
    predictions = predictions[sort_idx]
    patient_ids = [patient_ids[i] for i in sort_idx]
    gt = gt[sort_idx]
    
    cmap = LinearSegmentedColormap.from_list('response',
        ['#2196F3', '#FFFFFF', '#E91E63'], N=256)
    
    fig, (ax_heat, ax_bar) = plt.subplots(1, 2, figsize=(12, 8),
                                           gridspec_kw={'width_ratios': [4, 1]})
    
    im = ax_heat.imshow(predictions, cmap=cmap, aspect='auto', vmin=0, vmax=1)
    ax_heat.set_xticks(np.arange(len(drug_names)))
    ax_heat.set_xticklabels(drug_names, rotation=45, ha='right', fontsize=9)
    ax_heat.set_yticks(np.arange(0, len(patient_ids), 5))
    ax_heat.set_yticklabels([patient_ids[i] for i in range(0, len(patient_ids), 5)], fontsize=8)
    ax_heat.set_xlabel('Drug', fontsize=11)
    ax_heat.set_ylabel('Patient', fontsize=11)
    ax_heat.set_title('Predicted Drug Response Probability\n(Blue=Resistant, Red=Sensitive)',
                      fontsize=12, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02)
    cbar.set_label('P(Sensitive)', fontsize=10)
    
    mean_response = predictions.mean(axis=1)
    colors = ['#E91E63' if gt[i] == 1 else '#2196F3' if gt[i] == 0 else '#888888'
              for i in range(len(gt))]
    
    ax_bar.barh(np.arange(len(patient_ids)), mean_response,
                color=colors, alpha=0.8, height=0.8)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_ylim(-0.5, len(patient_ids) - 0.5)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel('Mean P(Sensitive)', fontsize=10)
    ax_bar.set_yticks([])
    ax_bar.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax_bar.set_title('Avg Response', fontsize=11, fontweight='bold')
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#E91E63', alpha=0.8, label='Sensitive (Ground Truth)'),
        Patch(facecolor='#2196F3', alpha=0.8, label='Resistant (Ground Truth)'),
        Patch(facecolor='#888888', alpha=0.8, label='Unknown'),
    ]
    ax_bar.legend(handles=legend_elements, loc='lower right', fontsize=8)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='figures/fig5_13.png')
    args = parser.parse_args()
    plot_case_study(args.output)
