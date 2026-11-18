# Paramètres communs à toutes les campagnes de l'article (protocole verrouillé v6.3).
# SAILG_ROOT : dossier contenant les données et les résultats (Colab : /content/drive/MyDrive).
R="${SAILG_ROOT:-/content/drive/MyDrive}"
PY="${PYTHON:-python}"
PROTOCOL=(--selftest --methods_after_selftest
          --seq_sites auto --max_seq_sites 10 --val_frac 0.15 --test_frac 0.15
          --tune_convs gcn,gin,gat --tune_conns pearson --deploy inductive --refit)
CONT_METHODS="FT,JOINT,LOGREG,EWC,LWF,TWP,ER,ER-mem,DERPP,FORGE-lite,SAIL-G"
REST_PARAMS="$R/SAIL_runs_v62/tuned_params.json"   # hyperparamètres choisis sur REST-meta-MDD, puis gelés
