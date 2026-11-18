#!/usr/bin/env bash
# SRPBS (validation externe indépendante, dépression, Japon ; hyperparamètres gelés).
# Pré-requis : python scripts/srpbs_inventory.py puis python scripts/prepare_srpbs.py
# (écrivent SRPBS_MDD_cache/ : connectivité BAL-140 en Fisher z, étiquettes, sites et manifest.json).
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/common.sh
SC="$R/SRPBS_MDD_cache"
SEQ=$($PY -c "import json;print(','.join(map(str,json.load(open('$SC/manifest.json'))['seq_sites'])))")
HOLD=$($PY -c "import json;print(','.join(map(str,json.load(open('$SC/manifest.json'))['holdout_sites'])))")
$PY -m sailg "${PROTOCOL[@]}" --dataset fcnpz --fc_npz "$SC/srpbs_mdd_bal140.npz" --data_dir "$SC" --task_labels MDD,HC \
    --out "$R/SAIL_runs_srpbs_v63_final" --params "$REST_PARAMS" --seeds 0,1,2,3,4 --n_orders 5 --ens 3 \
    --methods "$CONT_METHODS" --seq_sites "$SEQ" --holdout_sites "$HOLD"
