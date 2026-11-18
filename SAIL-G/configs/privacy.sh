#!/usr/bin/env bash
# Audit de confidentialité de la mémoire (section 4.5) : lecture seule des caches, aucun réentraînement.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
for d in restmdd abide srpbs; do $PY scripts/membership_inference.py --dataset "$d"; done   # tableau 10
$PY scripts/privacy_screening.py                                                         # tableau S5, fig. 8
$PY scripts/fig_privacy_tradeoff.py
