"""Figures de diagnostic produites à la fin d'une campagne.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import glob
import math
import os
import numpy as np
import pandas as pd

# =============================================================================
# 11  FIGURES
# =============================================================================
def make_figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(out, "runs.csv"))
    methods = [m for m in df.method.unique() if m not in ("JOINT", "LOGREG")]
    mats = {m: [np.load(p) for p in glob.glob(os.path.join(out, "matrices", f"R_{m}_s*_o*.npy"))] for m in methods}
    # matrices R moyennes (attention : les ordres diffèrent ; ici moyenne par position dans la séquence)
    n = len(methods)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for ax, m in zip(axes.ravel(), methods):
        M = np.nanmean(np.stack(mats[m]), 0)
        im = ax.imshow(M, vmin=0.4, vmax=0.9, cmap="viridis")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("site évalué (position)", fontsize=7)
        ax.set_ylabel("après le site t", fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="balanced accuracy")
    fig.savefig(os.path.join(out, "fig_R_matrices.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    # AA au fil des sites
    fig, ax = plt.subplots(figsize=(6, 4))
    palette = plt.cm.tab20(np.linspace(0, 1, max(len(methods), 2)))
    for ci, m in enumerate(methods):
        curves = [[np.nanmean(R[t, :t + 1]) for t in range(R.shape[0])] for R in mats[m]]
        mu = np.mean(curves, 0)
        ax.plot(range(1, len(mu) + 1), mu, marker="o", label=m, color=palette[ci],
                lw=2.4 if m in ("SAIL", "SAIL-G") else 1.2,
                ls=":" if (m.startswith("SAIL-") and m != "SAIL-G") else "-")
    if "JOINT" in set(df.method):
        ax.axhline(df[df.method == "JOINT"].AA.mean(), ls="--", c="k", label="JOINT GNN (borne)")
    if "LOGREG" in set(df.method):
        ax.axhline(df[df.method == "LOGREG"].AA.mean(), ls=":", c="grey", label="LOGREG joint (réf.)")
    ax.set_xlabel("nombre de sites appris")
    ax.set_ylabel("balanced accuracy moyenne sur les sites vus")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(os.path.join(out, "fig_AA_curves.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    # décalage vs oubli
    st_path = os.path.join(out, "steps.csv")
    if os.path.exists(st_path):
        st = pd.read_csv(st_path).dropna(subset=["old_drop"])
        st = st[st["step"] >= 2]   # delta_tilde = 0,5 fixé à l'étape 1 (pas de référence) : exclu
        fig, ax = plt.subplots(figsize=(5, 4))
        for m in [x for x in ["FT", "SAIL", "SAIL-G"] if x in set(st.method)]:
            g = st[st.method == m]
            ax.scatter(g.delta_tilde, g.old_drop, s=14, alpha=0.6, label=m)
        ax.axhline(0, c="grey", lw=0.8)
        ax.set_xlabel("décalage normalisé du site entrant")
        ax.set_ylabel("baisse moyenne sur les sites anciens")
        ax.legend()
        fig.savefig(os.path.join(out, "fig_shift_vs_forgetting.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"[fig] figures écrites dans {out}")
