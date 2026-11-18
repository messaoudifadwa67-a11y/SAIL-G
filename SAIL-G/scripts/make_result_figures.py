# =============================================================================
# Figures de l'article (anglais) + analyse décalage/oubli corrigée — AUCUN entraînement
# Lit runs.csv, steps.csv et matrices/*.npy déjà écrits par les campagnes.
# Corrections :
#  (1) décalage/oubli : l'étape 2 (2e site appris) n'a qu'UN site précédent, donc aucune
#      distance de référence -> delta_tilde = 0,5 fixé par construction. Ces points
#      (amas vertical à x = 0,50) sont exclus ; Spearman recalculé + IC95 par bootstrap
#      hiérarchique (graines -> ordres), car les 4 étapes d'une même exécution ne sont pas indépendantes.
#  (2) matrices R : échelle de couleur adaptée aux données + valeurs affichées.
#  (3) courbes AA : légende hors du graphique (elle masquait JOINT/LOGREG), libellés anglais.
#  (4) nouvelle figure : HOLD_BA et HOLD_AUC par méthode avec IC95.
# =============================================================================
import os, glob, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sstats
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _paths import drive_root
DRIVE = drive_root()

D = DRIVE + "/"
DOSSIERS = {                       # dossier -> nom du jeu de données dans les titres
    D + "SAIL_runs_abide_v63_final": "ABIDE-I",
    D + "SAIL_runs_v62": "REST-meta-MDD",
}
CONT = ["FT", "EWC", "LWF", "TWP", "ER", "ER-mem", "DERPP", "FORGE-lite", "SAIL-G"]
LABEL = {"LWF": "LwF", "DERPP": "DER++"}
COL = dict(zip(CONT, ["#7f7f7f", "#ff7f0e", "#bcbd22", "#9467bd", "#8c564b", "#e377c2", "#1f77b4", "#17becf", "#d62728"]))
B = 2000
rng = np.random.default_rng(0)
lab = lambda m: LABEL.get(m, m)


def boot_runs(d, stat):
    """Bootstrap hiérarchique : graines tirées avec remise, puis ordres avec remise dans chaque graine."""
    by = {s: g for s, g in d.groupby("seed")}
    seeds = list(by)
    out = []
    for _ in range(B):
        parts = []
        for s in rng.choice(seeds, len(seeds)):
            g = by[s]
            oids = g["order_id"].unique()
            parts += [g[g.order_id == o] for o in rng.choice(oids, len(oids))]
        v = stat(pd.concat(parts))
        if np.isfinite(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def figures(out, name):
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    meths = [m for m in CONT if m in set(runs.method)]
    fdir = os.path.join(out, "figures_EN")
    os.makedirs(fdir, exist_ok=True)
    mats = {m: [np.load(p) for p in sorted(glob.glob(os.path.join(out, "matrices", f"R_{m}_s*_o*.npy")))] for m in meths}

    # (3) courbes AA
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for m in meths:
        cur = np.array([[np.nanmean(R[t, :t + 1]) for t in range(R.shape[0])] for R in mats[m]])
        mu = cur.mean(0)
        x = np.arange(1, len(mu) + 1)
        sg = m == "SAIL-G"
        ax.plot(x, mu, marker="o", ms=4 if not sg else 6, lw=2.6 if sg else 1.2, color=COL[m], label=lab(m), zorder=3 if sg else 2)
        if sg:
            se = cur.std(0, ddof=1) / np.sqrt(len(cur))
            ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=COL[m], alpha=0.15, lw=0)
    for m, ls, txt in (("JOINT", "--", "JOINT GNN (upper ref.)"), ("LOGREG", ":", "Joint logistic regression")):
        if m in set(runs.method):
            ax.axhline(runs[runs.method == m].AA.mean(), ls=ls, c="k", lw=1.2, label=txt)
    ax.set_xlabel("Number of sites learned")
    ax.set_ylabel("Mean balanced accuracy on seen sites (AA)")
    ax.set_title(name, fontsize=10)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(fdir, "fig_AA_curves_EN.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # (2) matrices R (moyenne par POSITION dans l'ordre : les sites diffèrent d'un ordre à l'autre)
    Ms = {m: np.nanmean(np.stack(mats[m]), 0) for m in meths}
    allv = np.concatenate([M[~np.isnan(M)].ravel() for M in Ms.values()])
    lo, hi = np.floor(np.percentile(allv, 2) * 20) / 20, np.ceil(np.percentile(allv, 98) * 20) / 20
    cols = 3
    rows = int(np.ceil(len(meths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False)
    for ax, m in zip(axes.ravel(), meths):
        M = Ms[m]
        im = ax.imshow(np.where(np.tril(np.ones_like(M)) > 0, M, np.nan), vmin=lo, vmax=hi, cmap="viridis")
        for i in range(M.shape[0]):
            for j in range(i + 1):
                ax.text(j, i, f"{M[i, j]:.2f}"[1:], ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] < (lo + hi) / 2 else "black")
        ax.set_title(lab(m), fontsize=9, fontweight="bold" if m == "SAIL-G" else "normal")
        ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
        ax.set_xticklabels(range(1, M.shape[1] + 1), fontsize=7); ax.set_yticklabels(range(1, M.shape[0] + 1), fontsize=7)
        ax.set_xlabel("Evaluated site (position)", fontsize=7)
        ax.set_ylabel("After learning site t", fontsize=7)
    for ax in axes.ravel()[len(meths):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5, label="Balanced accuracy")
    fig.suptitle(f"{name}: accuracy matrices (mean over runs, by sequence position)", fontsize=10)
    fig.savefig(os.path.join(fdir, "fig_R_matrices_EN.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # (4) sites externes : moyenne et IC95 (bootstrap hiérarchique)
    allm = [m for m in ["JOINT", "LOGREG"] + CONT if m in set(runs.method)]
    res = []
    for m in allm:
        d = runs[runs.method == m]
        for k in ("HOLD_BA", "HOLD_AUC"):
            lo_, hi_ = boot_runs(d, lambda x: x[k].mean())
            res.append(dict(method=m, metric=k, mean=d[k].mean(), lo=lo_, hi=hi_))
    res = pd.DataFrame(res)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, k in zip(axs, ("HOLD_BA", "HOLD_AUC")):
        r = res[res.metric == k].set_index("method").loc[allm]
        y = np.arange(len(allm))[::-1]
        for yi, (m, row) in zip(y, r.iterrows()):
            c = COL.get(m, "black")
            ax.errorbar(row["mean"], yi, xerr=[[row["mean"] - row.lo], [row.hi - row["mean"]]], fmt="o",
                        color=c, ms=7 if m == "SAIL-G" else 5, capsize=2, mfc="white" if m in ("JOINT", "LOGREG") else c)
        sg = r.loc["SAIL-G", "mean"] if "SAIL-G" in r.index else None
        if sg is not None:
            ax.axvline(sg, color=COL["SAIL-G"], lw=0.8, ls="--", alpha=0.6)
        ax.set_yticks(y); ax.set_yticklabels([lab(m) for m in allm], fontsize=8)
        ax.set_xlabel(("External-site balanced accuracy" if k == "HOLD_BA" else "External-site AUC") + " (95% CI)", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"{name}: generalisation to never-seen external sites (open markers = joint training)", fontsize=10)
    fig.savefig(os.path.join(fdir, "fig_holdout_CI_EN.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # (1) décalage vs oubli, corrigé
    st_path = os.path.join(out, "steps.csv")
    tab = []
    if os.path.exists(st_path):
        st = pd.read_csv(st_path).dropna(subset=["old_drop", "delta_tilde"])
        n0 = int((st["step"] == 1).sum())
        st = st[(st["step"] >= 2) & st.method.isin(meths)]
        for m in meths:
            g = st[st.method == m]
            if len(g) < 8:
                continue
            r = sstats.spearmanr(g.delta_tilde, g.old_drop)
            lo_, hi_ = boot_runs(g, lambda x: sstats.spearmanr(x.delta_tilde, x.old_drop).correlation)
            tab.append(dict(method=lab(m), rho=r.correlation, CI95_lo=lo_, CI95_hi=hi_, p_naive=r.pvalue, n=len(g),
                            mean_drop=g.old_drop.mean()))
        tab = pd.DataFrame(tab)
        fig, ax = plt.subplots(figsize=(5.6, 4))
        for m in [x for x in ("FT", "DERPP", "SAIL-G") if x in set(st.method)]:
            g = st[st.method == m]
            rr = tab.set_index("method").loc[lab(m)]
            ax.scatter(g.delta_tilde, g.old_drop, s=16, alpha=0.6, color=COL[m],
                       label=f"{lab(m)} (ρ = {rr.rho:.2f} [{rr.CI95_lo:.2f}, {rr.CI95_hi:.2f}])")
        ax.axhline(0, c="grey", lw=0.8)
        ax.set_xlabel(f"Normalised shift of the incoming site (steps 3–{int(st.step.max()) + 1})")
        ax.set_ylabel("Mean accuracy drop on previous sites")
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=7.5, frameon=False)
        fig.savefig(os.path.join(fdir, "fig_shift_vs_forgetting_EN.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\n[{name}] décalage vs oubli : {n0} transitions de l'étape 2 exclues (delta_tilde = 0,5 fixé, "
              f"pas de référence). Spearman sur étapes 3 à {int(st.step.max()) + 1}, IC95 bootstrap hiérarchique :")
        print(tab.round(3).to_string(index=False))
        tab.to_csv(os.path.join(fdir, "shift_vs_forgetting_corrected.csv"), index=False)
    print(f"\n[{name}] sites externes, moyenne [IC95] :")
    piv = res.assign(txt=res["mean"].map("{:.3f}".format) + " [" + res.lo.map("{:.3f}".format) + ", "
                     + res.hi.map("{:.3f}".format) + "]").pivot(index="method", columns="metric", values="txt").loc[allm]
    print(piv.to_string())
    res.to_csv(os.path.join(fdir, "holdout_CI.csv"), index=False)
    print(f"[{name}] figures écrites dans {fdir}")
    return fdir


for out, name in DOSSIERS.items():
    if os.path.exists(os.path.join(out, "runs.csv")):
        figures(out, name)
    else:
        print(f"[skip] {out} : runs.csv absent")

try:   # affichage dans Colab
    from IPython.display import Image, display
    for out, name in DOSSIERS.items():
        for f in sorted(glob.glob(os.path.join(out, "figures_EN", "*.png"))):
            print(f); display(Image(f, width=750))
except Exception:
    pass
