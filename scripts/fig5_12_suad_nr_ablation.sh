#!/bin/bash
# Fig 5.12: Ablation — SUAD-NR component ablation
DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"
DOMAIN_PAIR="cell2organoid_gdsc_to_coad"
METHODS="suad_v1 suad_nr suad_nr_no_nrloss suad_nr_no_scale"

for seed in $SEEDS; do
  for method in $METHODS; do
    echo "[Fig5.12] seed=$seed method=$method"
    python train.py \
      --cfg_file config/base.yml \
      --domain_pair $DOMAIN_PAIR \
      --method $method \
      --device $DEVICE \
      --run_times $seed
  done
done
