# =============================================================================
# SRPBS (dépression) — Module 1 : AUDIT + CONSTRUCTION DU JEU DE DONNÉES (AUCUN entraînement)
# Règles fixées AVANT tout résultat (mêmes principes que REST-meta-MDD et ABIDE) :
#   * tâche : dépression (y = 1) contre témoins sains (y = 0) ; autres diagnostics exclus ;
#   * atlas BAL (140 régions) pour tous les sites ;
#   * un « site » = un scanner (HiroshimaU a 4 scanners) ;
#   * contrôle qualité : sujet exclu si sa connectivité contient une valeur manquante (NaN) ou infinie ;
#   * éligibilité : n >= 40 et >= 10 sujets par classe ;
#   * sites externes = les 2 plus petits sites éligibles ; les autres = séquence (même règle que v6.3).
# Sortie : MyDrive/SRPBS_MDD_cache/ (matrices 140x140 en Fisher z, étiquettes, sites, manifeste).
# TravelingSubjects, ShowaU et OsakaU ne sont jamais lus (pas de dépressifs ou risque de fuite).
# =============================================================================
import os, glob, json, hashlib, re
import numpy as np, pandas as pd, scipy.io as sio
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import drive_root
DRIVE = drive_root()

ROOT = DRIVE + "/SRPBS_MDD"
OUT = DRIVE + "/SRPBS_MDD_cache"
N_ROI, N_EDGE = 140, 140 * 139 // 2
MIN_SITE_N, MIN_CLASS_N = 40, 10
os.makedirs(OUT, exist_ok=True)


def load_X(path):
    """Renvoie la matrice [sujets x 9730] (atlas BAL) contenue dans le .mat."""
    try:
        m = sio.loadmat(path)
        cands = [v for k, v in m.items() if not k.startswith("__") and isinstance(v, np.ndarray)
                 and v.dtype.kind == "f" and v.ndim == 2 and v.shape[1] == N_EDGE]
    except NotImplementedError:
        import h5py
        f = h5py.File(path, "r")
        cands = [np.array(f[k]).T for k in f.keys() if isinstance(f[k], h5py.Dataset)]
        cands = [v for v in cands if v.ndim == 2 and v.shape[1] == N_EDGE]
    assert len(cands) == 1, f"{path} : {len(cands)} matrices [sujets x {N_EDGE}] trouvées"
    return cands[0].astype(np.float64)


def find(pattern):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))
    return hits


def read_table(path):
    return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")


parts = []

# --- HiroshimaU : 4 scanners, Diagnosis (1 = sain, 2 = dépression)
hm, ht = find("DEP_BAL-UHIBP39_COR.mat"), find("SUBINFO_HiroshimaU.tsv")
assert hm and ht, "HiroshimaU : fichier .mat ou .tsv manquant"
X, t = load_X(hm[0]), read_table(ht[0])
assert len(X) == len(t), f"HiroshimaU : {len(X)} matrices pour {len(t)} lignes"
dx = t["Diagnosis(Healthy=1, Depression=2)"].astype(int)
for sc in sorted(t["Scanner"].unique()):
    k = (t["Scanner"] == sc).values & dx.isin([1, 2]).values
    parts.append(dict(site=f"HIR_S{int(sc)}", X=X[k], y=(dx[k] == 2).astype(int).values,
                      ids=t.loc[k, "participant_id"].astype(str).values))

# --- UTO : fichiers par diagnostic (00 = sain, 02 = dépression), atlas BAL
for code, lab in (("00", 0), ("02", 1)):
    m, s = find(f"UTO_GEMR750W_30_{code}_BAL_COR.mat"), find(f"UTO_GEMR750W_30_{code}_BAL_SUB.*")
    assert m and s, f"UTO {code} : fichier manquant"
    X, t = load_X(m[0]), read_table(s[0])
    assert len(X) == len(t)
    parts.append(dict(site="UTO", X=X, y=np.full(len(X), lab), ids=t["participant_id"].astype(str).values))

# --- KyotoU : témoins (HC) + dépressifs (DEP), même scanner TimTrio
kh, kd = find("BAL-KyotoU_UKY_HC_*_COR.mat"), find("BAL-KyotoU_UKY_DEP_*_COR.mat")
if not kh:
    print("[srpbs] ATTENTION : témoins de KyotoU absents (KyotoU/HC/BAL-KyotoU_UKY_HC_234_BAL_BP39_COR.mat) "
          "-> KyotoU non utilisable ; ajoutez ce dossier puis relancez")
else:
    for mats, tabs, lab in ((kh, find("SUBINFO_KyotoU_HC_*.tsv"), 0), (kd, find("SUBINFO_KyotoU_DEP_*.tsv"), 1)):
        X, t = load_X(mats[0]), read_table(tabs[0])
        assert len(X) == len(t)
        parts.append(dict(site="KYO", X=X, y=np.full(len(X), lab), ids=t["participant_id"].astype(str).values))

site = np.concatenate([[p["site"]] * len(p["X"]) for p in parts])
X = np.concatenate([p["X"] for p in parts]); y = np.concatenate([p["y"] for p in parts])
ids = np.concatenate([p["ids"] for p in parts])
print(f"[srpbs] {len(X)} sujets lus (dépression + témoins) ; doublons d'identifiants : {len(ids) - len(set(ids))}")
assert len(ids) == len(set(ids)), "identifiants en double"

# --- contrôle qualité (règle fixée : aucune valeur manquante ou infinie)
bad = ~np.isfinite(X).all(1)
print(f"[qc] exclus (NaN/inf) : {int(bad.sum())} sujets ->",
      pd.Series(site[bad]).value_counts().to_dict() if bad.any() else "aucun")
X, y, site, ids = X[~bad], y[~bad], site[~bad], ids[~bad]
print(f"[qc] plage des valeurs : {X.min():.3f} à {X.max():.3f} (corrélations de Pearson attendues dans [-1, 1])")
assert np.abs(X).max() <= 1.0 + 1e-6, "valeurs hors [-1, 1] : ce ne sont pas des corrélations"

# --- ordre du vecteur -> matrice 140 x 140 : choisi sur les DONNÉES (une matrice de corrélation est
# semi-définie positive ; le mauvais ordre la rend fortement non-SDP). Test sur 50 sujets, sans étiquette.
iu = np.triu_indices(N_ROI, 1)          # = triangle inférieur lu colonne par colonne (MATLAB)
il = np.tril_indices(N_ROI, -1)         # = triangle inférieur lu ligne par ligne


def to_mat(v, idx):
    M = np.eye(N_ROI)
    M[idx] = v
    M[(idx[1], idx[0])] = v
    return M


rng = np.random.default_rng(0)
smp = rng.choice(len(X), min(50, len(X)), replace=False)
score = {}
for name, idx in (("triangle inférieur, ordre MATLAB (colonnes)", iu), ("triangle inférieur, ordre lignes", il)):
    ev = [np.linalg.eigvalsh(to_mat(X[i], idx)).min() for i in smp]
    score[name] = float(np.median(ev))
    print(f"[ordre] {name:45s} : valeur propre minimale médiane = {score[name]:+.4f}")
best = max(score, key=score.get)
IDX = iu if "MATLAB" in best else il
print(f"[ordre] retenu : {best}")

# --- éligibilité et répartition des sites (règle fixée)
tab = pd.crosstab(site, y).rename(columns={0: "témoins", 1: "dépressifs"})
tab["n"] = tab.sum(axis=1)
tab["éligible"] = (tab.n >= MIN_SITE_N) & (tab["témoins"] >= MIN_CLASS_N) & (tab["dépressifs"] >= MIN_CLASS_N)
tab = tab.sort_values("n", ascending=False)
print("\n[sites] effectifs après contrôle qualité :"); print(tab.to_string())
elig = list(tab.index[tab["éligible"]])
hold = elig[-2:] if len(elig) >= 4 else elig[-1:] if len(elig) == 3 else []
seq = [s for s in elig if s not in hold]
print(f"\n[sites] séquence ({len(seq)}) : {seq}")
print(f"[sites] externes ({len(hold)}) : {hold}")
print(f"[sites] non éligibles : {[s for s in tab.index if s not in elig]}")
if len(seq) < 2 or not hold:
    print("[sites] ATTENTION : moins de 2 sites appris ou aucun site externe -> validation continue impossible")

# --- écriture : Fisher z, matrices 140 x 140, codes de site 1..K (ordre alphabétique, fixe)
keep = np.isin(site, elig)
codes = {s: i + 1 for i, s in enumerate(sorted(elig))}
fc = np.zeros((int(keep.sum()), N_ROI, N_ROI), np.float32)
for j, i in enumerate(np.where(keep)[0]):
    fc[j] = np.arctanh(np.clip(to_mat(X[i], IDX), -0.999999, 0.999999)).astype(np.float32)
    np.fill_diagonal(fc[j], 0.0)
np.savez_compressed(os.path.join(OUT, "srpbs_mdd_bal140.npz"), fc=fc, y=y[keep].astype(np.int64),
                    site=np.array([codes[s] for s in site[keep]]), ids=ids[keep].astype("U64"))
pd.DataFrame(dict(participant_id=ids[keep], site_name=site[keep], site=[codes[s] for s in site[keep]],
                  y=y[keep])).to_csv(os.path.join(OUT, "subjects.csv"), index=False)
man = dict(source="SRPBS Multidisorder Connectivity (DecNef)", atlas="BAL (140 ROIs)", task="MDD (1) vs HC (0)",
           qc="exclusion des sujets avec NaN/inf", vector_order=best, fisher_z=True,
           site_codes=codes, seq_sites=[codes[s] for s in seq], holdout_sites=[codes[s] for s in hold],
           n=int(keep.sum()), counts=tab.astype(str).to_dict(),
           sha256=hashlib.sha256(fc.tobytes()).hexdigest())
json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=2, ensure_ascii=False)
print(f"\n[srpbs] {int(keep.sum())} sujets écrits dans {OUT} (srpbs_mdd_bal140.npz, subjects.csv, manifest.json)")
print(f"[srpbs] codes : {codes} | séquence {man['seq_sites']} | externes {man['holdout_sites']}")
print("[srpbs] envoyez-moi toute la sortie : je prépare ensuite la campagne (protocole verrouillé).")
