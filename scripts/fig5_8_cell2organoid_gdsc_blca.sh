#!/bin/bash
# Fig 5.8: Cell2Organoid GDSC->BLCA
DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"
DOMAIN_PAIR="cell2organoid_gdsc_to_blca"
METHODS="random margin kmeans suad_v1 suad_nr"

for seed in $SEEDS; do
  for method in $METHODS; do
    echo "[Fig5.8] seed=$seed method=$method"
    python train.py \
      --cfg_file config/base.yml \
      --domain_pair $DOMAIN_PAIR \
      --method $method \
      --device $DEVICE \
      --run_times $seed
  done
done
