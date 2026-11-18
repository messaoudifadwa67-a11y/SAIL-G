# =============================================================================
# SRPBS Multidisorder Connectivity — Module 0 : INVENTAIRE (lecture seule, AUCUN entraînement)
# Avant de choisir les sites, on lit chaque dossier pour savoir :
#   - l'atlas et le nombre de régions de chaque fichier .mat (BAL, AAL, R93…) ;
#   - le nombre de sujets et les diagnostics de chaque site (fichiers .tsv / .csv + README) ;
#   - quels sites ont à la fois des DÉPRESSIFS et des TÉMOINS (règle : n >= 40, >= 10 par classe).
# Pré-requis : dossiers des sites dans Google Drive : MyDrive/SRPBS_MDD (ou MyDrive/SRPBS_FC)
# =============================================================================
import os, glob, re, json
import numpy as np, pandas as pd, scipy.io as sio
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import drive_root
DRIVE = drive_root()

ROOT = next((p for p in (DRIVE + "/SRPBS_MDD", DRIVE + "/SRPBS_FC") if os.path.isdir(p)), None)
assert ROOT, "dossier MyDrive/SRPBS_MDD (ou SRPBS_FC) introuvable"
for sub in ("SRPBS_FC", "SRPBS_MDD"):                   # dossier imbriqué éventuel
    if os.path.isdir(os.path.join(ROOT, sub)):
        ROOT = os.path.join(ROOT, sub)
EXCLUS = {"TravelingSubjects"}   # mêmes personnes scannées dans plusieurs sites -> fuite : JAMAIS utilisé
sites_vus = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
print("[srpbs] dossier :", ROOT, "| sites :", [s for s in sites_vus if s not in EXCLUS],
      "| ignorés :", [s for s in sites_vus if s in EXCLUS])
for s in ("HiroshimaU", "KyotoU", "UTO", "ShowaU", "OsakaU"):
    if s not in sites_vus:
        print(f"[srpbs] ATTENTION : {s} absent du Drive")


def n_rois_from_edges(e):
    n = (1 + np.sqrt(1 + 8 * e)) / 2
    return int(n) if abs(n - round(n)) < 1e-9 else None


def mat_summary(p):
    try:
        m = sio.loadmat(p)
        items = {k: v for k, v in m.items() if not k.startswith("__")}
    except NotImplementedError:                         # MATLAB v7.3
        import h5py
        f = h5py.File(p, "r")
        items = {k: np.array(f[k]).T for k in f.keys() if isinstance(f[k], h5py.Dataset)}
    out = []
    for k, v in items.items():
        shp = getattr(v, "shape", None)
        info = dict(var=k, shape=str(shp), dtype=str(getattr(v, "dtype", "")))
        if isinstance(v, np.ndarray) and v.dtype.kind == "f" and v.ndim >= 2:
            if v.ndim == 2:   # [sujets x connexions] (vecteur triangle sup.) ou matrice carrée
                info["n_subjects"], info["n_rois"] = v.shape[0], n_rois_from_edges(v.shape[1]) or (v.shape[1] if v.shape[0] == v.shape[1] else None)
            else:
                info["n_subjects"], info["n_rois"] = v.shape[0] if v.shape[1] == v.shape[2] else v.shape[2], v.shape[1]
            info["valeurs"] = f"min={np.nanmin(v):.2f} max={np.nanmax(v):.2f} moy={np.nanmean(v):.3f} NaN={int(np.isnan(v).sum())}"
        out.append(info)
    return out


rows, tables = [], []
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.mat"), recursive=True)):
    site = os.path.relpath(p, ROOT).split(os.sep)[0]
    if site in EXCLUS:
        continue
    for info in mat_summary(p):
        rows.append(dict(site=site, fichier=os.path.relpath(p, ROOT), **info))
inv = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("\n[1] fichiers de connectivité (.mat) : atlas = nombre de régions")
print(inv.to_string(index=False))

print("\n[2] informations sujets (.tsv / .csv) : colonnes et diagnostics")
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.tsv"), recursive=True) + glob.glob(os.path.join(ROOT, "**", "*_SUB.csv"), recursive=True)
                + glob.glob(os.path.join(ROOT, "**", "Demographic*.tsv"), recursive=True)):
    try:
        d = pd.read_csv(p, sep="\t" if p.endswith(".tsv") else ",")
    except Exception as e:
        print("  illisible :", p, e); continue
    site = os.path.relpath(p, ROOT).split(os.sep)[0]
    if site in EXCLUS:
        continue
    dx_cols = [c for c in d.columns if re.search(r"diag|dx|group|disorder|patient|label|site|scanner|protocol|hosp", str(c), re.I)]
    print(f"\n  {os.path.relpath(p, ROOT)} : {len(d)} lignes ; colonnes = {list(d.columns)[:15]}")
    for c in dx_cols:
        vc = d[c].value_counts(dropna=False).to_dict()
        print(f"     {c} : {vc}")
        tables.append(dict(site=site, fichier=os.path.relpath(p, ROOT), colonne=c, n=len(d), comptes=json.dumps(vc, default=str)))

print("\n[3] codes de diagnostic indiqués dans les README (lignes contenant 'diag')")
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.txt"), recursive=True)):
    if os.path.relpath(p, ROOT).split(os.sep)[0] in EXCLUS:
        continue
    txt = open(p, errors="ignore").read()
    hits = [l.strip() for l in txt.splitlines() if re.search(r"diag|0\s*[:=]\s*HC|healthy|depress|MDD", l, re.I)]
    if hits:
        print(f"\n  {os.path.relpath(p, ROOT)}")
        for l in hits[:12]:
            print("     ", l[:160])

os.makedirs(ROOT + "_audit", exist_ok=True)
inv.to_csv(os.path.join(ROOT + "_audit", "inventaire_mat.csv"), index=False)
pd.DataFrame(tables).to_csv(os.path.join(ROOT + "_audit", "inventaire_diagnostics.csv"), index=False)
print(f"\n[srpbs] inventaire écrit dans {ROOT}_audit/ — envoyez-moi toute la sortie de cette cellule.")
