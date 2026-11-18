#!/usr/bin/env bash
# ABIDE-I (validation externe, hyperparamètres gelés depuis REST-meta-MDD).
# Pré-requis : python scripts/prepare_abide.py (téléchargement PCP + audit, une seule fois).
# Usage : bash configs/abide.sh [quick|main]
# Séquence : NYU, UM_1, USM, UCLA_1, PITT, MAX_MUN (codes 7,17,19,15,10,6) ; externes : TRINITY, YALE (14,20).
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/common.sh
AB="$R/ABIDE_pcp_aal"
DATA=(--dataset abide --data_dir "$AB" --pheno "$AB/Phenotypic_ABIDE_pcp.csv" --cache "$AB/fc_cache_abide_0_116.npz"
      --params "$REST_PARAMS" --seq_sites 7,17,19,15,10,6 --holdout_sites 14,20)
case "${1:-main}" in
  quick) $PY -m sailg "${PROTOCOL[@]}" "${DATA[@]}" --out "$R/SAIL_runs_abide_rapide" --seeds 0,1 --n_orders 2 --ens 1 \
           --methods FT,JOINT,LOGREG,ER-mem,SAIL-G ;;
  main)  $PY -m sailg "${PROTOCOL[@]}" "${DATA[@]}" --out "$R/SAIL_runs_abide_v63_final" --seeds 0,1,2,3,4 --n_orders 5 --ens 3 \
           --methods "$CONT_METHODS" ;;
  *) sed -n '2,5p' "$0"; exit 1 ;;
esac
