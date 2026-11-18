#!/usr/bin/env bash
# REST-meta-MDD (cohorte de développement). Usage : bash configs/restmdd.sh <étape>
# Étapes, dans l'ordre de l'article :
#   quick          contrôle rapide (2 graines × 2 ordres)                         ~25 min GPU
#   main           campagne principale (sélection + 5 graines × 5 ordres, ens. 3) ~7-8 h GPU
#   ablations      SAIL-G-uniform, +shift, +proto (même dossier que main)          ~1-2 h GPU
#   complement     DER++ et EWC re-sélectionnés sur une grille élargie            ~1 h GPU
#   complement_ewc EWC jusqu'à λ = 1e6                                            ~30 min GPU
#   ablations2     noKD, noCE, KDcur                                              ~3-4 h GPU
#   forge          FORGE officiel porté, protocole de FORGE (5 graines × 1 ordre) ~2 h GPU
#   forge_5orders  mêmes comparaisons sur 5 graines × 5 ordres                    ~5 h GPU
#   forge_oracle   contrôle FORGE-off-oracle                                      ~1 h GPU
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/common.sh
DATA=(--data_dir "$R/REST-META-MDD" --cache "$R/SAIL_runs_v6_cache/fc_cache_v6_restmdd_0_116.npz")
OUT="$R/SAIL_runs_v62"; FORGE_OUT="$R/SAIL_runs_v63_forge"
FORGE=(--out "$FORGE_OUT" --params "$REST_PARAMS" --norefit --ens 1)
case "${1:-}" in
  quick)          $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$R/SAIL_runs_v62_rapide" --tune_seeds 99,98 \
                    --seeds 0,1 --n_orders 2 --ens 1 --methods FT,JOINT,LOGREG,ER,ER-mem,SAIL-G,SAIL-G+proto ;;
  main)           $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$OUT" --ens 3 --methods "$CONT_METHODS" ;;
  ablations)      $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$OUT" --ens 3 --methods SAIL-G-uniform,SAIL-G+shift,SAIL-G+proto ;;
  complement)     $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$OUT" --ens 3 --retune DERPP,EWC --methods DERPP,EWC ;;
  complement_ewc) $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$OUT" --ens 3 --retune EWC --methods EWC ;;
  ablations2)     $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" --tune --out "$OUT" --ens 3 --methods SAIL-G-noKD,SAIL-G-noCE,SAIL-G-KDcur ;;
  forge)          $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" "${FORGE[@]}" --seeds 0,1,2,3,4 --n_orders 1 \
                    --methods FT,SAIL-G,FORGE-off-FT,FORGE-off,FORGE-off-strict,FORGE-off-oracle ;;
  forge_5orders)  $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" "${FORGE[@]}" --seeds 0,1,2,3,4 --n_orders 5 \
                    --methods FT,SAIL-G,FORGE-off,FORGE-off-strict ;;
  forge_oracle)   $PY -m sailg "${DATA[@]}" "${PROTOCOL[@]}" "${FORGE[@]}" --seeds 0,1,2,3,4 --n_orders 1 --methods FORGE-off-oracle ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
