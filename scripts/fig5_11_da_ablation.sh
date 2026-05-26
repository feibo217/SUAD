#!/bin/bash
# Fig 5.11: Ablation — DA methods (MMD / AdaBN / MME / MMD+AdaBN)
DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"
DOMAIN_PAIR="cell2organoid_gdsc_to_coad"
DA_METHODS="suad_nr_mmd suad_nr_adabn suad_nr suad_v1"

for seed in $SEEDS; do
  for method in $DA_METHODS; do
    echo "[Fig5.11] seed=$seed method=$method"
    python train.py \
      --cfg_file config/base.yml \
      --domain_pair $DOMAIN_PAIR \
      --method $method \
      --device $DEVICE \
      --run_times $seed
  done
done
