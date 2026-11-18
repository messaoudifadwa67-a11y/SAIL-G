# =============================================================================
# SAIL-G-P — CRIBLAGE D'UNE MÉMOIRE PROTÉGÉE (fuite d'appartenance vs utilité), REST-meta-MDD
# Cellule Colab unique, ~20-30 min. Lecture SEULE du cache existant ; aucun GNN entraîné ;
# le TEST et les SITES EXTERNES ne sont JAMAIS lus (ils restent réservés à la campagne finale).
#
# Données utilisées (passe 1 du pipeline, validation disjointe) :
#   MEMBRES     = train (70 %) de chaque site appris -> la mémoire est ajustée dessus
#   NON-MEMBRES = validation (15 %) de chaque site appris
#   Harmonisation par les statistiques du train du site (comme en passe 1).
#
# Réglages testés (grille fixée AVANT de voir les résultats) :
#   rang k ∈ {1, 2, 4, 8}                       (8 = SAIL-G actuel)
#   bruit τ ∈ {0, 1, 2, 4, 8}                    ajouté UNE fois à l'ajustement de la mémoire :
#       μ̃ = μ + τ·ε_μ·sd/√n ;  Ũ = U + τ·E·(sd/√n)   (ε, E ~ N(0,1) ; sd = écart-type par connexion)
#       => bruit exprimé en multiples de l'erreur d'estimation de la moyenne (τ = 1 : du même ordre).
#   σ (variances résiduelles) inchangé : les tests précédents montrent que la fuite n'y passe pas.
#
# Mesures, par réglage (5 graines × 10 sites × 2 classes) :
#   FUITE   = AUC de la MEILLEURE des attaques A1 (vraisemblance), A2 (rapport face aux autres hôpitaux),
#             A4 (synthétique le plus proche). Attaquant au pire cas (mémoire complète, site et classe connus).
#   UTILITÉ = AUC TSTR : régression logistique (C = 1e-3, comme le pipeline) entraînée sur 400 graphes
#             synthétiques de la mémoire protégée, testée sur la validation réelle du site, moyennée.
#
# RÈGLE DE DÉCISION (fixée à l'avance) : un réglage est retenu si
#       FUITE ≤ 0,65   ET   UTILITÉ ≥ 0,65.
#   Parmi les réglages retenus : utilité la plus haute ; à égalité (± 0,005) : fuite la plus basse.
#   Aucun réglage retenu -> on soumet l'article actuel (section 4.5) ; SAIL-G-P devient un travail futur.
# =============================================================================
SEEDS = [0, 1, 2, 3, 4]
RANKS = [1, 2, 4, 8]
TAUS = [0.0, 1.0, 2.0, 4.0, 8.0]
FUITE_MAX, UTIL_MIN = 0.65, 0.65

import os, json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils.extmath import randomized_svd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
t0 = time.time()

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("MIA_LOCAL_CACHE"):
    _D, CACHE = os.environ["MIA_LOCAL_DIR"], os.environ["MIA_LOCAL_CACHE"]
    HOLD = []
else:
    from _paths import drive_root
    _D = drive_root() + "/"
    CACHE = _D + "SAIL_runs_v6_cache/fc_cache_v6_restmdd_0_116.npz"
    HOLD = [21, 22, 16, 18]
OUT = _D + "SAIL_MIA/criblage_restmdd/"
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(CACHE):
    raise FileNotFoundError(f"{CACHE} introuvable : cette cellule ne reconstruit AUCUN cache.")

with np.load(CACHE, allow_pickle=True) as z:
    FC, SITE, Y = z["fc"].astype(np.float32), z["site"].astype(np.int64), z["y"].astype(np.int64)
R = FC.shape[1]
IU = np.triu_indices(R, 1)
d = len(IU[0])
stats = {int(s): (int((SITE == s).sum()), int(Y[SITE == s].sum()), int((1 - Y[SITE == s]).sum()))
         for s in np.unique(SITE)}
elig = [s for s, (n, a, b) in stats.items() if n >= 40 and a >= 10 and b >= 10]
SEQ = [s for s in sorted(elig, key=lambda s: -stats[s][0]) if s not in HOLD][:10]
print(f"[criblage] {FC.shape[0]} sujets, d = {d} | sites appris {SEQ} | externes {HOLD} (jamais lus)")


def splits(seed, val_frac=0.15, test_frac=0.15):
    """make_splits() du pipeline ; on ne garde que train et validation (le test n'est pas renvoyé)."""
    out = {}
    for s in SEQ:
        idx = np.where(SITE == s)[0]
        tr, _te = train_test_split(idx, test_size=test_frac, stratify=Y[idx], random_state=seed)
        tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), stratify=Y[tr], random_state=seed)
        out[s] = dict(train=np.sort(tr), val=np.sort(va))
    return out


def fit(V, k, tau=0.0, rng=None):
    """Mémoire SAIL-G (même formule que SAILG._fit), puis bruit τ sur μ et U (SAIL-G-P)."""
    n = len(V)
    mu = V.mean(0)
    Xc = V - mu
    k = max(1, min(k, n - 1))
    if n > 300:
        _, S, Vt = randomized_svd(Xc, k, n_iter=5, random_state=0)
    else:
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        S, Vt = S[:k], Vt[:k]
    U = Vt.T * (S / np.sqrt(n - 1))
    var = Xc.var(0, ddof=1)
    s2 = np.clip(var - (U ** 2).sum(1), 1e-4, None)
    if tau > 0:
        se = np.sqrt(var / n)
        mu = mu + tau * rng.standard_normal(mu.shape) * se
        U = U + tau * rng.standard_normal(U.shape) * se[:, None]
    return dict(mu=mu, U=U, s2=s2)


def mahal(G, X):
    r = X - G["mu"]
    Di = 1.0 / G["s2"]
    rD = r * Di
    M = np.eye(G["U"].shape[1]) + (G["U"].T * Di) @ G["U"]
    P = rD @ G["U"]
    q = (r * rD).sum(1) - np.einsum("ij,ij->i", P @ np.linalg.inv(M), P)
    return q, np.log(G["s2"]).sum() + np.linalg.slogdet(M)[1]


def loglik(G, X):
    q, ld = mahal(G, X)
    return -0.5 * (q + ld)


def sample(G, n, rng):
    return G["mu"] + rng.standard_normal((n, G["U"].shape[1])) @ G["U"].T + \
        rng.standard_normal((n, len(G["mu"]))) * np.sqrt(G["s2"])


def min_dist(A, B):
    return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)).min(1)


rows = []
for seed in SEEDS:
    sp = splits(seed)
    V, Yv = {}, {}
    for s in SEQ:
        tr, va = sp[s]["train"], sp[s]["val"]
        mu_s, sd_s = FC[tr].mean(0), FC[tr].std(0) + 1e-6
        for part, idx in (("train", tr), ("val", va)):
            x = ((FC[idx] - mu_s) / sd_s)[:, IU[0], IU[1]].astype(np.float64)
            V[(s, part)], Yv[(s, part)] = x, Y[idx]
    # référence de l'attaquant A2 (données d'autres hôpitaux, sans bruit) : ne dépend que de k
    REF = {}
    for s in SEQ:
        for c in (0, 1):
            aux = np.concatenate([V[(o, "train")][Yv[(o, "train")] == c] for o in SEQ if o != s])
            for k in RANKS:
                REF[(s, c, k)] = fit(aux, k)
    for k in RANKS:
        for tau in TAUS:
            sc, lab, util = {"A1": [], "A2": [], "A4": []}, [], []
            for s in SEQ:
                rng = np.random.default_rng(10_000 * seed + 100 * s + int(10 * tau) + k)
                mem = {}
                for c in (0, 1):
                    Vm = V[(s, "train")][Yv[(s, "train")] == c]
                    if len(Vm) < 10:
                        continue
                    G = fit(Vm, k, tau, rng)
                    mem[c] = G
                    Vn = V[(s, "val")][Yv[(s, "val")] == c]
                    X = np.concatenate([Vm, Vn])
                    lab.append(np.r_[np.ones(len(Vm)), np.zeros(len(Vn))])
                    q, _ = mahal(G, X)
                    sc["A1"].append(-(q - d) / np.sqrt(2 * d))
                    sc["A2"].append(loglik(G, X) - loglik(REF[(s, c, k)], X))
                    Xs = sample(G, 128, rng)
                    sc["A4"].append(-min_dist(X, Xs) / np.median(min_dist(Xs[:64], Xs[64:])))
                yv = Yv[(s, "val")]
                if len(mem) == 2 and len(np.unique(yv)) == 2:
                    Xs = np.concatenate([sample(mem[c], 200, rng) for c in (0, 1)])
                    clf = LogisticRegression(C=1e-3, max_iter=2000).fit(Xs, np.r_[np.zeros(200), np.ones(200)])
                    util.append(roc_auc_score(yv, clf.decision_function(V[(s, "val")])))
            yl = np.concatenate(lab)
            aucs = {a: roc_auc_score(yl, np.concatenate(v)) for a, v in sc.items()}
            rows.append(dict(seed=seed, k=k, tau=tau, **{f"AUC_{a}": v for a, v in aucs.items()},
                             FUITE=max(aucs.values()), UTILITE_TSTR=float(np.mean(util))))
    print(f"[criblage] graine {seed} terminée ({time.time() - t0:.0f} s)")

df = pd.DataFrame(rows)
df.to_csv(OUT + "criblage_par_graine.csv", index=False)
G_ = df.groupby(["k", "tau"])
res = G_.mean(numeric_only=True).drop(columns="seed").reset_index()
res["FUITE_sd"] = G_["FUITE"].std().values
res["UTILITE_sd"] = G_["UTILITE_TSTR"].std().values
res["RETENU"] = (res.FUITE <= FUITE_MAX) & (res.UTILITE_TSTR >= UTIL_MIN)
res.to_csv(OUT + "criblage_resume.csv", index=False)

# ---------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.axvspan(0.45, FUITE_MAX, ymin=0, ymax=1, color="#2ca02c", alpha=0.06)
ax.axvline(FUITE_MAX, color="#2ca02c", ls="--", lw=1)
ax.axhline(UTIL_MIN, color="#2ca02c", ls="--", lw=1)
mk = {1: "o", 2: "s", 4: "^", 8: "D"}
cm = {0.0: "#d62728", 1.0: "#ff7f0e", 2.0: "#1f77b4", 4.0: "#9467bd", 8.0: "#17becf"}
for _, r in res.iterrows():
    ax.errorbar(r.FUITE, r.UTILITE_TSTR, xerr=r.FUITE_sd, yerr=r.UTILITE_sd, fmt=mk[int(r.k)],
                color=cm[r.tau], ms=9 if r.k == 8 and r.tau == 0 else 7, mec="black" if r.RETENU else cm[r.tau],
                capsize=2, lw=1)
for k in RANKS:
    ax.plot([], [], mk[k], color="grey", label=f"k = {k}")
for t in TAUS:
    ax.plot([], [], "o", color=cm[t], label=f"τ = {t:g}")
r0 = res[(res.k == 8) & (res.tau == 0)].iloc[0]
ax.annotate("SAIL-G actuel", (r0.FUITE, r0.UTILITE_TSTR), xytext=(-75, 12), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set_xlabel("Fuite : AUC de la meilleure attaque (0,5 = hasard)")
ax.set_ylabel("Utilité : AUC TSTR sur la validation")
ax.set_title("SAIL-G-P : fuite d'appartenance vs utilité (REST-meta-MDD, validation)")
ax.text(0.47, ax.get_ylim()[1] - 0.004, "zone retenue", color="#2ca02c", va="top")
ax.legend(fontsize=8, ncol=2, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + "criblage_figure.png", dpi=300)
plt.savefig(OUT + "criblage_figure.pdf")
plt.show()

# ---------- décision (règle fixée à l'avance)
pd.set_option("display.width", 200)
print("\n" + "=" * 92)
print("CRIBLAGE SAIL-G-P — REST-meta-MDD, validation (moyennes sur 5 graines)")
print("=" * 92)
print(res[["k", "tau", "AUC_A1", "AUC_A2", "AUC_A4", "FUITE", "FUITE_sd", "UTILITE_TSTR", "UTILITE_sd", "RETENU"]]
      .round(3).to_string(index=False))
print(f"\nRéférence SAIL-G actuel (k = 8, τ = 0) : fuite {r0.FUITE:.3f}, utilité TSTR {r0.UTILITE_TSTR:.3f}")
ok = res[res.RETENU].copy()
if len(ok):
    best_u = ok.UTILITE_TSTR.max()
    cand = ok[ok.UTILITE_TSTR >= best_u - 0.005].sort_values("FUITE")
    ch = cand.iloc[0]
    choix = dict(k=int(ch.k), tau=float(ch.tau), fuite_validation=float(ch.FUITE),
                 utilite_tstr_validation=float(ch.UTILITE_TSTR), regle=f"FUITE <= {FUITE_MAX} et UTILITE >= {UTIL_MIN}",
                 date=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(choix, open(OUT + "choix_sailgp.json", "w"), indent=1)
    print(f"\nDÉCISION : réglage RETENU k = {choix['k']}, τ = {choix['tau']:g} "
          f"(fuite {ch.FUITE:.3f}, utilité {ch.UTILITE_TSTR:.3f}). Il est figé dans choix_sailgp.json.")
    print("Étape suivante : une campagne SAIL-G-P sur REST-meta-MDD avec ce réglage, puis ABIDE-I (réglage gelé),")
    print("et l'attaque d'appartenance relancée sur la mémoire finale (train + validation, non-membres = test).")
else:
    print("\nDÉCISION : AUCUN réglage ne satisfait la règle. On soumet l'article actuel (section 4.5, option A) ;")
    print("SAIL-G-P reste un travail futur (confidentialité différentielle formelle, ou mémoire mutualisée entre sites).")
print(f"\nFichiers : {OUT} criblage_resume.csv, criblage_par_graine.csv, criblage_figure.png/.pdf "
      f"({time.time() - t0:.0f} s)")
