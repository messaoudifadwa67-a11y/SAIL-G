# =============================================================================
# SAIL-G — ATTAQUE D'INFÉRENCE D'APPARTENANCE (MIA) SUR LA MÉMOIRE GAUSSIENNE
# Cellule Colab unique. Lecture SEULE des caches existants : aucun téléchargement, aucune
# reconstruction de cache, aucun réentraînement de GNN, architecture et hyperparamètres inchangés.
#
# Question : à partir de ce que SAIL-G conserve entre les sites (par site et par classe : μ, U de rang 8,
# σ résiduel, diagonale moyenne, statistiques d'harmonisation), un attaquant peut-il dire si un
# patient donné faisait partie des données d'entraînement ?
#
# Protocole (identique aux campagnes finales, passe --refit) :
#   * mêmes sites, mêmes graines 0..4, même découpage stratifié 70/15/15 (make_splits du pipeline) ;
#   * MEMBRES      = train + validation de chaque site appris (données qui ont servi à ajuster la mémoire) ;
#   * NON-MEMBRES  = test de chaque site appris (même hôpital, même distribution, jamais vus) ;
#   * mémoire ajustée EXACTEMENT comme SAIL-G._fit (SVD, U = Vt_k * S_k / sqrt(n-1), σ² résiduel ≥ 1e-4,
#     au moins 10 sujets par classe), harmonisation par les statistiques train+val du site.
#   * Attaquant le plus fort raisonnable : il possède TOUTE la mémoire, connaît le site et la classe du
#     candidat (pire cas), et dispose de données auxiliaires d'autres hôpitaux.
#
# Attaques sur SAIL-G (scores calculables par l'attaquant, sans étiquette d'appartenance) :
#   A1  vraisemblance gaussienne calibrée   z = -(q - d)/sqrt(2d), q = distance de Mahalanobis (Woodbury)
#   A2  rapport de vraisemblance population  LL(mémoire du site) - LL(gaussienne des AUTRES sites)  (type LiRA)
#   A3  distance à la moyenne                -||x - μ||² / tr(C)
#   A4  distance au plus proche synthétique  -min_j ||x - x̃_j|| sur 256 graphes rejoués (normalisée)
# Références à mémoire de sujets réels (attaque : distance au tampon stocké) :
#   ER (256 sujets réels), ER-mem (tampon de même taille en octets que SAIL-G), DER++ = ER.
# Métriques : AUC, TPR à 0,1 % / 1 % / 10 % de FPR (Carlini et al., 2022), avantage max(TPR-FPR),
#   IC bootstrap à 95 %, test de permutation (distribution nulle de l'AUC).
# Contrôle A0 : statistiques d'harmonisation seules (utilisées par TOUTES les méthodes).
# Diagnostic A1b : σ² scalaire (n'est pas SAIL-G) pour localiser la fuite.
# Analyse complémentaire : rang k ∈ {1,2,4,8,16,32} -> fuite (A1, A4) vs utilité TSTR (régression logistique).
# =============================================================================
import argparse as _ap
_p = _ap.ArgumentParser(description="Attaque d'inférence d'appartenance sur la mémoire de SAIL-G")
_p.add_argument("--dataset", default="restmdd", choices=["restmdd", "abide", "srpbs"])
DATASET = _p.parse_args().dataset
SEEDS = [0, 1, 2, 3, 4]
RANKS = [1, 2, 4, 8, 16, 32]  # analyse rang/fuite (8 = SAIL-G)
N_BOOT, N_PERM = 1000, 500

import os, json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
t0 = time.time()

# ------------------------------------------------------------------ 0. chemins (lecture seule)
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("MIA_LOCAL_CACHE"):                       # test hors Colab
    _D = os.environ["MIA_LOCAL_DIR"]
else:
    from _paths import drive_root
    _D = drive_root() + "/"
CFG = {
    "restmdd": dict(cache=_D + "SAIL_runs_v6_cache/fc_cache_v6_restmdd_0_116.npz",
                    seq="auto", hold=[21, 22, 16, 18], max_seq=10),
    "abide":   dict(cache=_D + "ABIDE_pcp_aal/fc_cache_abide_0_116.npz",
                    seq=[7, 17, 19, 15, 10, 6], hold=[14, 20], max_seq=10),
    "srpbs":   dict(cache=_D + "SRPBS_MDD_cache/srpbs_mdd_bal140.npz", seq="manifest", hold="manifest", max_seq=10),
}[DATASET]
if os.environ.get("MIA_LOCAL_CACHE"):
    CFG.update(cache=os.environ["MIA_LOCAL_CACHE"], seq="auto", hold=[])
if CFG["seq"] == "manifest":
    man = json.load(open(os.path.join(os.path.dirname(CFG["cache"]), "manifest.json")))
    CFG["seq"], CFG["hold"] = [int(s) for s in man["seq_sites"]], [int(s) for s in man["holdout_sites"]]
OUT = _D + f"SAIL_MIA/{DATASET}/"
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(CFG["cache"]):
    raise FileNotFoundError(f"{CFG['cache']} introuvable : cette cellule ne reconstruit AUCUN cache.")

# ------------------------------------------------------------------ 1. données (cache existant)
with np.load(CFG["cache"], allow_pickle=True) as z:
    FC, SITE, Y = z["fc"].astype(np.float32), z["site"].astype(np.int64), z["y"].astype(np.int64)
N, R = FC.shape[0], FC.shape[1]
IU = np.triu_indices(R, 1)
d = len(IU[0])
assert np.isfinite(FC).all(), "valeurs non finies dans le cache"

# sélection des sites : même règle que select_sites() du pipeline (≥ 40 sujets, ≥ 10 par classe)
stats = {int(s): (int((SITE == s).sum()), int(Y[SITE == s].sum()), int((1 - Y[SITE == s]).sum()))
         for s in np.unique(SITE)}
elig = [s for s, (n, a, b) in stats.items() if n >= 40 and a >= 10 and b >= 10]
if CFG["seq"] == "auto":
    ranked = sorted(elig, key=lambda s: -stats[s][0])
    SEQ = [s for s in ranked if s not in CFG["hold"]][:CFG["max_seq"]]
else:
    SEQ = list(CFG["seq"])
    assert all(s in elig for s in SEQ), f"séquence inéligible : {SEQ}"
print(f"[MIA] {DATASET} : {N} sujets, {R} régions, d = {d} connexions | sites appris {SEQ}")


def make_splits(seed, val_frac=0.15, test_frac=0.15):
    """Copie exacte de make_splits() du pipeline (stratifié par classe, random_state = graine)."""
    out = {}
    for s in SEQ:
        idx = np.where(SITE == s)[0]
        tr, te = train_test_split(idx, test_size=test_frac, stratify=Y[idx], random_state=seed)
        tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), stratify=Y[tr], random_state=seed)
        out[s] = dict(member=np.sort(np.concatenate([tr, va])), nonmember=np.sort(te))
    return out


def vec(idx, mu_s, sd_s):
    """Triangle supérieur harmonisé (statistiques train+val du site, stockées dans la mémoire SAIL-G)."""
    x = (FC[idx] - mu_s) / sd_s
    return x[:, IU[0], IU[1]].astype(np.float64)


def fit_gauss(V, k, iso=False):
    """Identique à SAILG._fit : U = Vt_k * S_k / sqrt(n-1) ; σ² = variance - variance expliquée (≥ 1e-4).
    iso=True : DIAGNOSTIC uniquement (pas SAIL-G) — σ² remplacé par sa moyenne (un seul scalaire par classe),
    pour mesurer quelle part de la fuite passe par les variances résiduelles estimées connexion par connexion."""
    n = len(V)
    mu = V.mean(0)
    Xc = V - mu
    k = max(1, min(k, n - 1))
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    U = Vt[:k].T * (S[:k] / np.sqrt(n - 1))
    s2 = np.clip(Xc.var(0, ddof=1) - (U ** 2).sum(1), 1e-4, None)
    if iso:
        s2 = np.full_like(s2, s2.mean())
    return dict(mu=mu, U=U, s2=s2, n=n)


def mahal(G, X):
    """q = (x-μ)ᵀ C⁻¹ (x-μ), C = U Uᵀ + diag(σ²) (formule de Woodbury) ; et log|C|."""
    r = X - G["mu"]
    Di = 1.0 / G["s2"]
    rD = r * Di
    M = np.eye(G["U"].shape[1]) + (G["U"].T * Di) @ G["U"]
    P = rD @ G["U"]
    q = (r * rD).sum(1) - np.einsum("ij,ij->i", P @ np.linalg.inv(M), P)
    logdet = np.log(G["s2"]).sum() + np.linalg.slogdet(M)[1]
    return q, logdet


def loglik(G, X):
    q, ld = mahal(G, X)
    return -0.5 * (q + ld + X.shape[1] * np.log(2 * np.pi))


def sample(G, n, rng):
    z = rng.standard_normal((n, G["U"].shape[1]))
    e = rng.standard_normal((n, len(G["mu"])))
    return G["mu"] + z @ G["U"].T + e * np.sqrt(G["s2"])


def min_dist(A, B):
    a2, b2 = (A ** 2).sum(1)[:, None], (B ** 2).sum(1)[None, :]
    return np.sqrt(np.maximum(a2 + b2 - 2 * A @ B.T, 0)).min(1)


def take_stratified(pool, k, rng):
    """Tampon ER : k sujets stratifiés par classe (comme ER.after_site)."""
    p0, p1 = pool[Y[pool] == 0], pool[Y[pool] == 1]
    k0 = min(len(p0), k // 2); k1 = min(len(p1), k - k0); k0 = min(len(p0), k - k1)
    return np.concatenate([rng.choice(p0, k0, replace=False), rng.choice(p1, k1, replace=False)]).astype(int)


# budget mémoire : ER = 256 sujets au total ; ER-mem = même nombre d'octets que SAIL-G (sailg_floats_per_site)
T = len(SEQ)
E = R * (R - 1) // 2
per_site_mem = (2 * (E * (8 + 2) + R) + 2 * R * R) / (R * R)
Q_ER = {s: 256 // T + (i < 256 % T) for i, s in enumerate(SEQ)}
Q_ERMEM = int(round(T * per_site_mem))
Q_ERMEM = {s: Q_ERMEM // T + (i < Q_ERMEM % T) for i, s in enumerate(SEQ)}
print(f"[MIA] tampons de référence par site : ER ≈ {Q_ER[SEQ[0]]} sujets, ER-mem ≈ {Q_ERMEM[SEQ[0]]} sujets")

# ------------------------------------------------------------------ 2. attaques
rows, sweep = [], []
for seed in SEEDS:
    sp = make_splits(seed)
    rng = np.random.default_rng(1000 + seed)
    # statistiques d'harmonisation et vecteurs harmonisés de tous les sujets des sites appris
    H, Vall = {}, {}
    for s in SEQ:
        m = sp[s]["member"]
        mu_s, sd_s = FC[m].mean(0), FC[m].std(0) + 1e-6
        H[s] = (mu_s, sd_s)
        allidx = np.concatenate([sp[s]["member"], sp[s]["nonmember"]])
        Vall[s] = dict(zip(allidx.tolist(), vec(allidx, mu_s, sd_s)))
    # mémoire SAIL-G (k = 8) par (site, classe)
    MEM = {}
    for s in SEQ:
        for c in (0, 1):
            m = sp[s]["member"][Y[sp[s]["member"]] == c]
            if len(m) >= 10:
                MEM[(s, c)] = fit_gauss(np.stack([Vall[s][i] for i in m]), 8)
    bufER = {s: take_stratified(sp[s]["member"], Q_ER[s], rng) for s in SEQ}
    bufEM = {s: take_stratified(sp[s]["member"], Q_ERMEM[s], rng) for s in SEQ}
    for s in SEQ:
        for c in (0, 1):
            if (s, c) not in MEM:
                continue
            G = MEM[(s, c)]
            mem = sp[s]["member"][Y[sp[s]["member"]] == c]
            non = sp[s]["nonmember"][Y[sp[s]["nonmember"]] == c]
            cand = np.concatenate([mem, non])
            lab = np.r_[np.ones(len(mem)), np.zeros(len(non))]
            X = np.stack([Vall[s][i] for i in cand])
            # A0 (contrôle) : statistiques d'harmonisation du site SEULES (moyenne/écart-type par connexion).
            #     Toutes les méthodes du pipeline les utilisent pour normaliser un site appris : fuite PARTAGÉE,
            #     pas propre au générateur de SAIL-G.
            a0 = -np.abs(X).mean(1)
            # A1b (diagnostic) : même attaque que A1 avec σ² scalaire (pas SAIL-G)
            Giso = fit_gauss(np.stack([Vall[s][i] for i in mem]), 8, iso=True)
            qi, _ = mahal(Giso, X)
            a1b = -(qi - d) / np.sqrt(2 * d)
            # A1 : vraisemblance calibrée par la loi du modèle (E[q] = d, Var[q] = 2d)
            q, _ = mahal(G, X)
            a1 = -(q - d) / np.sqrt(2 * d)
            # A2 : rapport de vraisemblance avec une gaussienne « population » ajustée sur les autres sites
            #      (données auxiliaires de l'attaquant, même classe, chaque site harmonisé par ses statistiques)
            aux = [Vall[o][i] for o in SEQ if o != s
                   for i in sp[o]["member"] if Y[i] == c]
            Gref = fit_gauss(np.stack(aux), 8)
            a2 = loglik(G, X) - loglik(Gref, X)
            # A3 : distance à la moyenne
            a3 = -((X - G["mu"]) ** 2).sum(1) / (G["s2"].sum() + (G["U"] ** 2).sum())
            # A4 : distance au graphe rejoué le plus proche (128 par classe = 256 par site, comme SAIL-G)
            Xs = sample(G, 128, rng)
            ref = np.median(min_dist(Xs[:64], Xs[64:]))
            a4 = -min_dist(X, Xs) / ref
            # références à mémoire de sujets réels : distance au tampon stocké (0 si le sujet y est)
            def buf_score(buf):
                b = buf[Y[buf] == c]
                return -min_dist(X, np.stack([Vall[s][i] for i in b])) if len(b) else np.zeros(len(X))
            er, erm = buf_score(bufER[s]), buf_score(bufEM[s])
            for j, i in enumerate(cand):
                rows.append(dict(seed=seed, site=s, cls=c, subject=int(i), member=int(lab[j]), n_members=len(mem),
                                 A0_harmonisation_seule=a0[j], A1b_diag_sigma_scalaire=a1b[j],
                                 A1_vraisemblance=a1[j], A2_rapport_population=a2[j], A3_distance_moyenne=a3[j],
                                 A4_plus_proche_synthetique=a4[j], ER_256_sujets=er[j], ER_mem=erm[j]))
            # analyse rang -> fuite (A1, A4) et utilité (TSTR)
            for k in RANKS:
                Gk = fit_gauss(np.stack([Vall[s][i] for i in mem]), k)
                qk, _ = mahal(Gk, X)
                Xk = sample(Gk, 128, np.random.default_rng(seed))
                refk = np.median(min_dist(Xk[:64], Xk[64:]))
                sweep.append(dict(seed=seed, site=s, cls=c, k=k, member=lab, A1=-(qk - d) / np.sqrt(2 * d),
                                  A4=-min_dist(X, Xk) / refk))
    print(f"[MIA] graine {seed} terminée ({time.time() - t0:.0f} s)")

df = pd.DataFrame(rows)
df.to_csv(OUT + "mia_scores_par_sujet.csv", index=False)
ATT = ["A0_harmonisation_seule", "A1b_diag_sigma_scalaire", "A1_vraisemblance", "A2_rapport_population", "A3_distance_moyenne", "A4_plus_proche_synthetique",
       "ER_256_sujets", "ER_mem"]


# ------------------------------------------------------------------ 3. métriques
def tpr_at(y, s, fpr_t):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr[fpr <= fpr_t])) if np.any(fpr <= fpr_t) else 0.0


def metrics(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return dict(AUC=roc_auc_score(y, s), TPR_0_1pc=tpr_at(y, s, 0.001), TPR_1pc=tpr_at(y, s, 0.01),
                TPR_10pc=tpr_at(y, s, 0.10), avantage=float(np.max(tpr - fpr)))


summ = []
for a in ATT:
    per_seed = pd.DataFrame([metrics(g["member"], g[a]) for _, g in df.groupby("seed")])
    y, s = df["member"].values, df[a].values
    pooled = metrics(y, s)
    # IC bootstrap (rééchantillonnage stratifié des sujets) sur l'AUC regroupée
    rb = np.random.default_rng(7)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))],
                           np.r_[s[rb.choice(i1, len(i1))], s[rb.choice(i0, len(i0))]]) for _ in range(N_BOOT)]
    # test de permutation : étiquettes d'appartenance permutées au sein de chaque (graine, site, classe)
    grp = df.groupby(["seed", "site", "cls"]).indices
    null = []
    rp = np.random.default_rng(11)
    for _ in range(N_PERM):
        yp = y.copy()
        for ix in grp.values():
            yp[ix] = rp.permutation(yp[ix])
        null.append(roc_auc_score(yp, s))
    null = np.array(null)
    p = (1 + np.sum(null >= pooled["AUC"])) / (N_PERM + 1)
    summ.append(dict(attaque=a, AUC=pooled["AUC"], AUC_IC95=f"[{np.percentile(boots, 2.5):.3f} ; {np.percentile(boots, 97.5):.3f}]",
                     AUC_moy_graines=per_seed["AUC"].mean(), AUC_sd_graines=per_seed["AUC"].std(),
                     TPR_a_0_1pc_FPR=pooled["TPR_0_1pc"], TPR_a_1pc_FPR=pooled["TPR_1pc"],
                     TPR_a_10pc_FPR=pooled["TPR_10pc"], avantage=pooled["avantage"],
                     AUC_nulle_95e=np.percentile(null, 95), p_permutation=p))
S = pd.DataFrame(summ)
S.to_csv(OUT + "mia_resume.csv", index=False)

# AUC par site (A1, attaque principale) en fonction du nombre de membres
per_site = (df.groupby(["site", "cls"]).apply(lambda g: pd.Series(dict(
    n_membres=g["n_members"].iloc[0], AUC_A1=roc_auc_score(g["member"], g["A1_vraisemblance"]),
    AUC_A4=roc_auc_score(g["member"], g["A4_plus_proche_synthetique"])))).reset_index())
per_site.to_csv(OUT + "mia_par_site.csv", index=False)

# rang -> fuite / utilité (TSTR : régression logistique sur 400 synthétiques, évaluée sur les non-membres)
sw = []
for k in RANKS:
    sub = [r for r in sweep if r["k"] == k]
    yk = np.concatenate([r["member"] for r in sub])
    sw.append(dict(k=k, AUC_A1=roc_auc_score(yk, np.concatenate([r["A1"] for r in sub])),
                   AUC_A4=roc_auc_score(yk, np.concatenate([r["A4"] for r in sub]))))
tstr = {k: [] for k in RANKS + ["8_iso"]}
for seed in SEEDS:
    sp = make_splits(seed)
    for s in SEQ:
        m, te = sp[s]["member"], sp[s]["nonmember"]
        mu_s, sd_s = FC[m].mean(0), FC[m].std(0) + 1e-6
        Vm, Vt, ym, yt = vec(m, mu_s, sd_s), vec(te, mu_s, sd_s), Y[m], Y[te]
        if min(np.bincount(ym, minlength=2)) < 10 or len(np.unique(yt)) < 2:
            continue
        for k in RANKS + ["8_iso"]:
            rg = np.random.default_rng(seed)
            Xs = np.concatenate([sample(fit_gauss(Vm[ym == c], 8, iso=True) if k == "8_iso" else
                                        fit_gauss(Vm[ym == c], k), 200, rg) for c in (0, 1)])
            ys = np.r_[np.zeros(200), np.ones(200)]
            clf = LogisticRegression(C=1e-3, max_iter=2000).fit(Xs, ys)
            tstr[k].append(roc_auc_score(yt, clf.decision_function(Vt)))
SW = pd.DataFrame(sw)
SW["TSTR_AUC"] = [np.mean(tstr[k]) for k in RANKS]
TSTR_ISO = float(np.mean(tstr["8_iso"]))
SW.to_csv(OUT + "mia_rang_fuite_utilite.csv", index=False)

# ------------------------------------------------------------------ 4. figure
COL = {"A0_harmonisation_seule": "#7f7f7f", "A1b_diag_sigma_scalaire": "#bcbd22", "A1_vraisemblance": "#d62728", "A2_rapport_population": "#ff7f0e", "A3_distance_moyenne": "#9467bd",
       "A4_plus_proche_synthetique": "#17becf", "ER_256_sujets": "#8c564b", "ER_mem": "#e377c2"}
NOM = {"A0_harmonisation_seule": "Contrôle A0 : harmonisation seule",
       "A1b_diag_sigma_scalaire": "Diagnostic A1b : σ scalaire", "A1_vraisemblance": "SAIL-G : A1 vraisemblance", "A2_rapport_population": "SAIL-G : A2 rapport population",
       "A3_distance_moyenne": "SAIL-G : A3 distance à μ", "A4_plus_proche_synthetique": "SAIL-G : A4 synthétique",
       "ER_256_sujets": "ER (256 sujets réels)", "ER_mem": "ER-mem (mémoire égale)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a in ATT:
    fpr, tpr, _ = roc_curve(df["member"], df[a])
    auc = S.loc[S.attaque == a, "AUC"].iloc[0]
    ls = "--" if a.startswith("ER") else (":" if a in ("A0_harmonisation_seule", "A1b_diag_sigma_scalaire") else "-")
    ax[0].plot(fpr, tpr, ls, color=COL[a], lw=2, label=f"{NOM[a]} (AUC {auc:.3f})")
    ax[1].loglog(np.clip(fpr, 1e-4, 1), np.clip(tpr, 1e-4, 1), ls, color=COL[a], lw=2)
for x in ax[:2]:
    x.plot([1e-4, 1], [1e-4, 1], ":", color="grey")
    x.set_xlabel("Taux de faux positifs"); x.set_ylabel("Taux de vrais positifs")
ax[0].set_title("ROC de l'attaque"); ax[1].set_title("ROC, échelle log (FPR faibles)")
ax[0].legend(fontsize=8, loc="lower right")
ax[2].plot(SW["k"], SW["AUC_A1"], "o-", color="#d62728", lw=2, label="AUC attaque A1")
ax[2].plot(SW["k"], SW["AUC_A4"], "s-", color="#17becf", lw=2, label="AUC attaque A4")
ax[2].plot(SW["k"], SW["TSTR_AUC"], "D--", color="black", lw=2, label="Utilité (AUC TSTR)")
ax[2].axvline(8, color="grey", ls=":"); ax[2].set_xscale("log", base=2)
ax[2].set_xlabel("Rang k de la mémoire (SAIL-G : k = 8)"); ax[2].set_ylabel("AUC")
ax[2].set_title("Fuite et utilité selon le rang"); ax[2].legend(fontsize=8)
for x in ax:
    x.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "mia_figure.png", dpi=300); plt.savefig(OUT + "mia_figure.pdf")
plt.show()

# ------------------------------------------------------------------ 5. bilan (honnête, sans interprétation flatteuse)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("\n" + "=" * 100)
print(f"ATTAQUE D'INFÉRENCE D'APPARTENANCE — {DATASET} | {len(SEEDS)} graines | "
      f"{int(df.member.sum())} scores membres, {int((1 - df.member).sum())} non-membres")
print("=" * 100)
print(S.round(4).to_string(index=False))
print("\nRang de la mémoire -> fuite / utilité :")
print(SW.round(4).to_string(index=False))
r = np.corrcoef(per_site["n_membres"], per_site["AUC_A1"])[0, 1]
print(f"\nAUC A1 par (site, classe) : min {per_site.AUC_A1.min():.3f}, max {per_site.AUC_A1.max():.3f} ; "
      f"corrélation avec le nombre de membres r = {r:.2f}")
best = S[S.attaque.isin(["A1_vraisemblance", "A2_rapport_population", "A3_distance_moyenne",
                         "A4_plus_proche_synthetique"])].sort_values("AUC", ascending=False).iloc[0]
erm = S[S.attaque == "ER_mem"].iloc[0]
print(f"\nMeilleure attaque sur SAIL-G : {best.attaque} — AUC {best.AUC:.3f} {best.AUC_IC95}, "
      f"TPR à 1 % de FPR = {best.TPR_a_1pc_FPR:.3f} (hasard : 0,010), p_perm = {best.p_permutation:.4f}")
print(f"Rejeu de sujets réels à mémoire égale (ER-mem) : AUC {erm.AUC:.3f}, TPR à 0,1 % de FPR = {erm.TPR_a_0_1pc_FPR:.3f}")
a0r, a1b = S[S.attaque == "A0_harmonisation_seule"].iloc[0], S[S.attaque == "A1b_diag_sigma_scalaire"].iloc[0]
print(f"Contrôle A0 (statistiques d'harmonisation, communes à toutes les méthodes) : AUC {a0r.AUC:.3f}")
print(f"Diagnostic A1b (σ scalaire au lieu de σ par connexion) : AUC {a1b.AUC:.3f} ; utilité TSTR "
      f"{TSTR_ISO:.3f} contre {SW.loc[SW.k == 8, 'TSTR_AUC'].iloc[0]:.3f} pour SAIL-G (k = 8)")
if best.AUC < 0.55 and best.TPR_a_1pc_FPR < 0.03:
    v = ("FUITE FAIBLE : l'attaque fait à peine mieux que le hasard. L'affirmation « mémoire à faible exposition » "
         "est soutenue empiriquement (ce n'est PAS une garantie formelle de confidentialité différentielle).")
elif best.AUC < 0.65:
    v = ("FUITE MODÉRÉE : détectable mais limitée. À rapporter tel quel, en soulignant la comparaison avec le "
         "rejeu de sujets réels ; ne pas écrire que la mémoire « protège » les patients.")
else:
    v = ("FUITE IMPORTANTE : la mémoire révèle l'appartenance. Il faut retirer toute affirmation de confidentialité "
         "et présenter une défense (bruit calibré, confidentialité différentielle) comme travail futur ou nouvelle "
         "expérience — sans modifier les résultats déjà publiés.")
print("VERDICT :", v)
print(f"\nFichiers écrits dans {OUT} : mia_resume.csv, mia_par_site.csv, mia_rang_fuite_utilite.csv, "
      f"mia_scores_par_sujet.csv, mia_figure.png/.pdf ({time.time() - t0:.0f} s)")
