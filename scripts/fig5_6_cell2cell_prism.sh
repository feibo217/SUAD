#!/bin/bash
# Fig 5.6: Cell2Cell baselines on PRISM s1->t1
DEVICE=${1:-cuda:0}
SEEDS="42 100 2024"
DOMAIN_PAIR="cell2cell_prism_s1_to_t1"
METHODS="random margin kmeans suad_v1 suad_nr"

for seed in $SEEDS; do
  for method in $METHODS; do
    echo "[Fig5.6] seed=$seed method=$method"
    python train.py \
      --cfg_file config/base.yml \
      --domain_pair $DOMAIN_PAIR \
      --method $method \
      --device $DEVICE \
      --run_times $seed
  done
done
