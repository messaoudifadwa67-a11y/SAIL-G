# =============================================================================
# ABIDE-I — Module 1 : téléchargement + audit (AUCUN entraînement)
# Cellule Colab autonome. Source : ABIDE Preprocessed (PCP), pipeline C-PAC,
# filtrage passe-bande, SANS régression du signal global (filt_noglobal),
# séries temporelles de l'atlas AAL (rois_aal, 116 régions).
# Les fichiers et le CSV phénotypique (SITE_ID, DX_GROUP) sont écrits sur le Drive,
# au format que SAIL-CGL v6.3 lit déjà (--dataset abide).
# =============================================================================
QUALITY_CHECKED = True        # True : sujets validés par les évaluateurs PCP (choix standard, à documenter)
MIN_TP = 100                  # même seuil que REST-meta-MDD (--min_tp)
MIN_SITE_N, MIN_CLASS_N = 40, 10   # mêmes règles d'éligibilité que REST-meta-MDD

import subprocess, sys, os, glob, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nilearn"], check=True)
import numpy as np, pandas as pd
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import drive_root
DRIVE = drive_root()

ROOT = DRIVE + "/ABIDE_pcp_aal"
os.makedirs(ROOT, exist_ok=True)

from nilearn import datasets
print("[abide] téléchargement (la 1re fois : 10 à 30 min ; relancer la cellule reprend là où elle s'est arrêtée)…")
ds = datasets.fetch_abide_pcp(data_dir=ROOT, pipeline="cpac", band_pass_filtering=True,
                              global_signal_regression=False, derivatives=["rois_aal"],
                              quality_checked=QUALITY_CHECKED, verbose=1)
ph = pd.DataFrame(ds.phenotypic)
files = sorted(glob.glob(os.path.join(ROOT, "**", "*_rois_aal.1D"), recursive=True))
print(f"[abide] {len(files)} fichiers rois_aal ; {len(ph)} lignes phénotypiques")

# CSV phénotypique au nom attendu par le chargeur SAIL-CGL (*henotypic*.csv)
ph_path = os.path.join(ROOT, "Phenotypic_ABIDE_pcp.csv")
ph.to_csv(ph_path, index=False)

# --- audit sujet par sujet
ph["FILE_ID"] = ph["FILE_ID"].astype(str)
phi = ph[ph["FILE_ID"] != "no_filename"].drop_duplicates("FILE_ID").set_index("FILE_ID")
rows = []
for f in files:
    fid = os.path.basename(f).split("_rois_")[0]
    ts = np.loadtxt(f)
    bad = float(np.mean(ts.std(0) < 1e-8)) if ts.ndim == 2 else 1.0
    r = phi.loc[fid] if fid in phi.index else None
    rows.append(dict(FILE_ID=fid, SITE_ID=None if r is None else r["SITE_ID"],
                     DX=None if r is None else ("ASD" if int(r["DX_GROUP"]) == 1 else "TD"),
                     T=ts.shape[0], R=ts.shape[1] if ts.ndim == 2 else 0, bad_roi=bad,
                     fd_mean=None if r is None else r.get("func_mean_fd", np.nan)))
au = pd.DataFrame(rows)
au["keep"] = au["SITE_ID"].notna() & (au["R"] == 116) & (au["T"] >= MIN_TP) & (au["bad_roi"] <= 0.05)
print(f"[audit] ROI par fichier : {sorted(au['R'].unique())} (attendu : 116)")
print(f"[audit] exclus : {int((~au['keep']).sum())} "
      f"(T < {MIN_TP} : {int((au['T'] < MIN_TP).sum())} ; ROI défectueuses : {int((au['bad_roi'] > 0.05).sum())} ; "
      f"sans phénotype : {int(au['SITE_ID'].isna().sum())})")
k = au[au["keep"]]
print(f"[audit] retenus : {len(k)} sujets (ASD {int((k.DX == 'ASD').sum())} / TD {int((k.DX == 'TD').sum())})")

tab = k.pivot_table(index="SITE_ID", columns="DX", values="FILE_ID", aggfunc="count", fill_value=0)
tab["n"] = tab.sum(1)
tab["T_median"] = k.groupby("SITE_ID")["T"].median()
tab["eligible"] = (tab["n"] >= MIN_SITE_N) & (tab.get("ASD", 0) >= MIN_CLASS_N) & (tab.get("TD", 0) >= MIN_CLASS_N)
tab = tab.sort_values("n", ascending=False)
print("\n[audit] effectifs par site (après contrôle qualité) :")
print(tab.to_string())

# --- répartition des sites fixée AVANT tout entraînement (même règle que v6.3, indépendante des résultats) :
# sites éligibles classés par taille ; les 2 plus petits éligibles = externes ; les autres = séquence (max 10)
elig = list(tab.index[tab["eligible"]])
hold = elig[-2:] if len(elig) >= 5 else []
seq = [s for s in elig if s not in hold][:10]
others = [s for s in tab.index if s not in elig]
print(f"\n[sites] séquence ({len(seq)}) : {seq}")
print(f"[sites] externes, règle v6.3 ({len(hold)}) : {hold}")
print(f"[sites] non éligibles (trop petits, {len(others)}) : {others}")

au.to_csv(os.path.join(ROOT, "audit_subjects.csv"), index=False)
tab.to_csv(os.path.join(ROOT, "audit_sites.csv"))
json.dump(dict(source="ABIDE Preprocessed (PCP)", pipeline="cpac", strategy="filt_noglobal", atlas="AAL (rois_aal)",
               quality_checked=QUALITY_CHECKED, min_tp=MIN_TP, n_files=len(files), n_kept=int(len(k)),
               seq_sites=seq, holdout_sites=hold, ineligible_sites=others),
          open(os.path.join(ROOT, "audit_manifest.json"), "w"), indent=2, default=str)
print(f"\n[abide] audit écrit dans {ROOT} (audit_subjects.csv, audit_sites.csv, audit_manifest.json)")
