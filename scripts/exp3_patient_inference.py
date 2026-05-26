"""Experiment 3: Patient inference with bootstrap evaluation.

Usage:
    python scripts/exp3_patient_inference.py \
        --cfg_file config/base.yml \
        --domain_pair cell2organoid_gdsc_to_coad \
        --method suad_nr \
        --ckpt_path checkpoints/GDSC2_AUC_crossdomain/AL/SUAD_1__42/SUAD_1_round10.pth \
        --patient_dataset Patient_COAD_TPM_GDSC \
        --n_bootstrap 10
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import load_hierarchical_config, create_model
from data_loader import DataManager
from suad_nr import bootstrap_evaluate
from utils import get_logger


def main():
    parser = argparse.ArgumentParser(description='Experiment 3: Patient Inference')
    parser.add_argument('--cfg_file', type=str, default='config/base.yml')
    parser.add_argument('--domain_pair', type=str, default=None)
    parser.add_argument('--method', type=str, default=None)
    parser.add_argument('--ckpt_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--patient_dataset', type=str, default='Patient_COAD_TPM_GDSC')
    parser.add_argument('--n_bootstrap', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output_dir', type=str, default='results/exp3')
    cmd = parser.parse_args()

    args = load_hierarchical_config(cmd.cfg_file, domain_pair=cmd.domain_pair,
                                     method=cmd.method)
    args = OmegaConf.merge(args, OmegaConf.create({'device': cmd.device}))

    logger = get_logger(f'logs/exp3_{cmd.patient_dataset}.log')
    device = cmd.device

    model = create_model(args, device)
    state = torch.load(cmd.ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    logger.info(f'Loaded checkpoint: {cmd.ckpt_path}')

    data_manager = DataManager(args, logger)
    patient_loader = data_manager.load_patient_test(cmd.patient_dataset)

    results = bootstrap_evaluate(model, args, patient_loader, device,
                                  n_bootstrap=cmd.n_bootstrap)

    os.makedirs(cmd.output_dir, exist_ok=True)
    out_file = os.path.join(cmd.output_dir, f'{cmd.patient_dataset}_results.json')
    serializable = {
        'mean': results['mean'],
        'ci_lo': results['ci_lo'],
        'ci_hi': results['ci_hi'],
        'n_samples': int(len(results['labels'])),
        'n_bootstrap': cmd.n_bootstrap,
        'ckpt': cmd.ckpt_path,
    }
    with open(out_file, 'w') as f:
        json.dump(serializable, f, indent=2)
    logger.info(f'Results saved to {out_file}')

    pred_file = os.path.join(cmd.output_dir, f'{cmd.patient_dataset}_predictions.npz')
    np.savez(pred_file, predictions=results['predictions'], labels=results['labels'])
    logger.info(f'Predictions saved to {pred_file}')

    logger.info(f"=== Bootstrap Results ===")
    for k in results['mean']:
        logger.info(f"  {k}: {results['mean'][k]:.4f} "
                    f"[{results['ci_lo'][k]:.4f}, {results['ci_hi'][k]:.4f}]")


if __name__ == '__main__':
    main()
