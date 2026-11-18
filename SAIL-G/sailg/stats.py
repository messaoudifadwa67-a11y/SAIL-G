"""Statistiques : bootstrap hiérarchique, correction de Holm, tableaux.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats as sstats
from .training import INV_TOL

# =============================================================================
# 10  STATISTIQUES
# =============================================================================
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * p[i])
        adj[i] = min(1.0, running)
    return adj


def hboot(g, col, n=2000, seed=0):
    """Bootstrap HIÉRARCHIQUE (graines, puis ordres dans chaque graine tirée) de la moyenne de col.
    g : DataFrame avec colonnes seed, order_id. Renvoie le tableau des moyennes bootstrap."""
    g = g[["seed", "order_id", col]].dropna()
    if len(g) < 2:
        return np.array([])
    groups = [v[col].values.astype(float) for _, v in g.groupby("seed")]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(len(groups), size=len(groups))
        out[b] = np.mean([np.mean(rng.choice(groups[i], len(groups[i]), replace=True)) for i in pick])
    return out


def hboot_ci(g, col, n=2000, seed=0):
    bs = hboot(g, col, n, seed)
    return (np.nan, np.nan) if len(bs) == 0 else (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def add_intransigence(df, out):
    """IM = moyenne sur les sites de (BA de JOINT sur le site - BA juste après avoir appris ce site),
    même graine ; > 0 : la méthode apprend moins bien le nouveau site que l'entraînement joint."""
    op = os.path.join(out, "orders.csv")
    if "JOINT" not in set(df.method) or not os.path.exists(op):
        return df
    orders = {int(r.order_id): [int(x) for x in str(r.order).strip("[]").split(",")]
              for r in pd.read_csv(op).itertuples()}
    joint = {}
    for seed in df[df.method == "JOINT"].seed.unique():
        f = os.path.join(out, "matrices", f"R_JOINT_s{seed}_o0.npy")
        if os.path.exists(f):
            joint[int(seed)] = dict(zip(orders[0], np.load(f)[0]))
    im = []
    for r in df.itertuples():
        f = os.path.join(out, "matrices", f"R_{r.method}_s{r.seed}_o{r.order_id}.npy")
        if r.method in ("JOINT", "LOGREG") or int(r.seed) not in joint or not os.path.exists(f) \
                or int(r.order_id) not in orders:
            im.append(np.nan)
            continue
        Rm, o = np.load(f), orders[int(r.order_id)]
        im.append(float(np.mean([joint[int(r.seed)][s] - Rm[i, i] for i, s in enumerate(o)])))
    df = df.copy()
    df["IM"] = im
    return df


def per_site_table(df, out):
    """BA finale de chaque site de la séquence (dernière ligne de R), réindexée par identifiant de site."""
    op = os.path.join(out, "orders.csv")
    if not os.path.exists(op):
        return None
    orders = {int(r.order_id): [int(x) for x in str(r.order).strip("[]").split(",")]
              for r in pd.read_csv(op).itertuples()}
    rows = []
    for r in df.itertuples():
        f = os.path.join(out, "matrices", f"R_{r.method}_s{r.seed}_o{r.order_id}.npy")
        if not os.path.exists(f) or int(r.order_id) not in orders:
            continue
        last = np.load(f)[-1]
        for pos, site in enumerate(orders[int(r.order_id)]):
            rows.append(dict(method=r.method, site=site, ba=float(last[pos])))
    if not rows:
        return None
    t = pd.DataFrame(rows).pivot_table(index="method", columns="site", values="ba", aggfunc="mean")
    t.to_csv(os.path.join(out, "per_site.csv"))
    return t


def summarize(out, n_seq):
    df = add_intransigence(pd.read_csv(os.path.join(out, "runs.csv")), out)
    metrics = ["AA", "AAA", "BWT", "FOR", "PLAST", "AUC", "HOLD_BA", "EXP_RHO", "EXP_JAC", "DCR_RATIO",
               "MEM_BYTES", "AA_ACC", "AAA_ACC", "FOR_ACC", "FWT", "IM", "ECE", "GEN_MMD", "GEN_DCR",
               "GEN_TSTR", "GEN_TRTR", "GEN_KS", "GEN_DEG_R", "GEN_CLUST_REL",
               "HOLD_AUC", "FORGE_SYN_R", "FORGE_REAL_R", "FORGE_SYN_EDGES", "FORGE_REAL_EDGES",
               "AA_IND", "AA_TRA", "HOLD_BA_IND", "HOLD_BA_TRA", "HOLD_AUC_IND", "HOLD_AUC_TRA",
               "INV_GAP_IND", "INV_GAP_TRA", "seconds"]
    metrics = [m for m in metrics if m in df.columns]
    rows = []
    for m, g in df.groupby("method", sort=False):
        r = dict(method=m, n_runs=len(g))
        for k in metrics:
            r[f"{k}_mean"], r[f"{k}_sd"] = g[k].mean(), g[k].std()
            lo, hi = hboot_ci(g, k)
            r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = lo, hi
        rows.append(r)
    summ = pd.DataFrame(rows)
    # tests appariés SAIL vs chaque méthode (mêmes graines et ordres)
    tests = []
    refm = "SAIL-G" if "SAIL-G" in set(df.method) else "SAIL"
    if refm in set(df.method):
        ref = df[df.method == refm].set_index(["seed", "order_id"])
        for k in ["AA", "AUC", "FOR", "BWT", "HOLD_BA", "HOLD_AUC"]:
            comps, ps = [], []
            for m in df.method.unique():
                if m in (refm, "JOINT", "LOGREG"):
                    continue
                oth = df[df.method == m].set_index(["seed", "order_id"])
                common = ref.index.intersection(oth.index)
                a, b = ref.loc[common, k].values, oth.loc[common, k].values
                ok = ~(np.isnan(a) | np.isnan(b))
                a, b = a[ok], b[ok]
                if len(a) == 0:
                    continue        # métrique absente (ex. pas de holdout dans le protocole FORGE)
                if len(a) >= 3 and np.any(a != b):
                    pw = sstats.wilcoxon(a, b).pvalue
                else:
                    pw = 1.0
                # test principal : bootstrap hiérarchique de la différence appariée (graines -> ordres),
                # car les ordres d'une même graine partagent le découpage et ne sont pas indépendants
                dd = pd.DataFrame(dict(seed=[i[0] for i in common[ok]], order_id=[i[1] for i in common[ok]],
                                       d=a - b))
                bs = hboot(dd, "d")
                if len(bs):
                    # p bilatérale avec correction (k+1)/(B+1) : jamais exactement 0
                    n_le = min((bs <= 0).sum(), (bs >= 0).sum())
                    pb = float(min(1.0, 2 * (n_le + 1) / (len(bs) + 1)))
                    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
                else:
                    pb, lo, hi = 1.0, np.nan, np.nan
                comps.append((m, float(np.mean(a - b)), lo, hi, len(a), int(dd.seed.nunique()), pw))
                ps.append(pb)
            if ps:
                # deux familles de Holm distinctes : références (question principale) et ablations de la
                # méthode (question secondaire) ; les mélanger diluerait la correction de la question principale
                is_abl = [c[0].startswith(refm + "-") or c[0].startswith(refm + "+") for c in comps]
                padj = np.full(len(ps), np.nan)
                for fam in (False, True):
                    ix = [i for i, f in enumerate(is_abl) if f == fam]
                    if ix:
                        padj[ix] = holm([ps[i] for i in ix])
                for (m, diff, lo, hi, n, ns, pw), p, pa, ab in zip(comps, ps, padj, is_abl):
                    tests.append(dict(metric=k, vs=m + (" (ablation)" if ab else ""), mean_diff_ref_minus=diff,
                                      ci_lo=lo, ci_hi=hi, n_pairs=n, n_seeds=ns, p_boot=p, p_holm=pa, p_wilcoxon=pw))
        # références JOINTES (un seul ordre par graine) : différence appariée au niveau de la GRAINE
        # (moyenne de la méthode sur ses ordres), bootstrap sur les graines
        for k in ["AA", "AUC", "HOLD_BA", "HOLD_AUC"]:
            comps, ps = [], []
            for m in ("JOINT", "LOGREG"):
                if m not in set(df.method) or k not in df.columns:
                    continue
                a_s = df[df.method == refm].groupby("seed")[k].mean()
                b_s = df[df.method == m].groupby("seed")[k].mean()
                com = a_s.index.intersection(b_s.index)
                d = (a_s.loc[com] - b_s.loc[com]).dropna()
                if len(d) == 0:
                    continue
                rng_b = np.random.default_rng(0)
                bs = np.array([rng_b.choice(d.values, len(d), replace=True).mean() for _ in range(2000)])
                n_le = min((bs <= 0).sum(), (bs >= 0).sum())
                pb = float(min(1.0, 2 * (n_le + 1) / (len(bs) + 1))) if len(d) > 1 else 1.0
                comps.append((m, float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)),
                              len(d), len(d), np.nan))
                ps.append(pb)
            if ps:
                for (m, diff, lo, hi, n, ns, pw), p, pa in zip(comps, ps, holm(ps)):
                    tests.append(dict(metric=k, vs=m + " (graine)", mean_diff_ref_minus=diff, ci_lo=lo, ci_hi=hi,
                                      n_pairs=n, n_seeds=ns, p_boot=p, p_holm=pa, p_wilcoxon=pw))
    tests = pd.DataFrame(tests)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)

    def fmt(r, k, nd=3):
        mu, sd = r.get(f"{k}_mean", np.nan), r.get(f"{k}_sd", np.nan)
        return "—" if pd.isna(mu) else f"{mu:.{nd}f} ± {0 if pd.isna(sd) else sd:.{nd}f}"

    cols = [c for c in ["AA", "AAA", "BWT", "FOR", "AUC", "HOLD_BA", "HOLD_AUC", "EXP_RHO"] if f"{c}_mean" in summ.columns]
    md = ["| Méthode | " + " | ".join(cols) + " | Mémoire (Ko) | Données réelles stockées |",
          "|---" * (len(cols) + 3) + "|"]
    tex = ["\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", "\\toprule",
           "Method & " + " & ".join(c.replace("_", "\\_") for c in cols) + " & Memory (KB) \\\\", "\\midrule"]
    for _, r in summ.iterrows():
        mem = r.get("MEM_BYTES_mean", np.nan)
        mem_s = "—" if pd.isna(mem) else f"{mem / 1024:.0f}"
        real = df[df.method == r["method"]]["STORES_REAL"].iloc[0]
        md.append(f"| {r['method']} | " + " | ".join(fmt(r, c) for c in cols) + f" | {mem_s} | {'oui' if real else 'non'} |")
        tex.append(f"{r['method']} & " + " & ".join(fmt(r, c).replace('±', '$\\pm$') for c in cols) + f" & {mem_s} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    cols2 = [c for c in ["AA_ACC", "AAA_ACC", "FOR_ACC", "FWT", "IM", "ECE", "GEN_MMD", "GEN_DCR",
                         "GEN_TSTR", "GEN_TRTR", "GEN_KS", "GEN_DEG_R", "GEN_CLUST_REL", "seconds"]
             if f"{c}_mean" in summ.columns]
    cols3 = [c for c in ["AA_IND", "AA_TRA", "HOLD_BA_IND", "HOLD_BA_TRA", "HOLD_AUC_IND", "HOLD_AUC_TRA",
                         "INV_GAP_IND", "INV_GAP_TRA"]
             if f"{c}_mean" in summ.columns]
    md3 = ["| Méthode | " + " | ".join(cols3) + " |", "|---" * (len(cols3) + 1) + "|"]
    for _, r in summ.iterrows():
        md3.append(f"| {r['method']} | " + " | ".join(
            (f"{r.get(c + '_mean', np.nan):.1e}" if c.startswith("INV") and not pd.isna(r.get(c + '_mean')) else
             fmt(r, c)) for c in cols3) + " |")
    per_site = per_site_table(df, out)
    # sites externes (holdout) : BA et AUC par site ; la moyenne HOLD_* est non pondérée par site
    hcols = sorted([c for c in df.columns if c.startswith("HOLD_AUC_S") or c.startswith("HOLD_BA_S")],
                   key=lambda c: (c.split("_S")[0], int(c.split("_S")[1])))
    hold_tab = df.groupby("method", sort=False)[hcols].mean() if hcols else None
    if hold_tab is not None:
        hold_tab.to_csv(os.path.join(out, "per_holdout_site.csv"))
    mem_tab = None
    st_p = os.path.join(out, "steps.csv")
    if os.path.exists(st_p):
        stp = pd.read_csv(st_p)
        if "mem_bytes" in stp.columns:
            mem_tab = (stp.groupby(["method", "step"])["mem_bytes"].mean() / 1024).unstack("step")
            mem_tab = mem_tab[mem_tab.max(1) > 0]
            mem_tab.to_csv(os.path.join(out, "memory_per_step.csv"))
    md2 = ["| Méthode | " + " | ".join(cols2) + " |", "|---" * (len(cols2) + 1) + "|"]
    for _, r in summ.iterrows():
        md2.append(f"| {r['method']} | " + " | ".join(fmt(r, c, 1 if c == "seconds" else 3) for c in cols2) + " |")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# Résultats ({n_seq} sites séquentiels ; balanced accuracy)\n\n")
        try:
            _ds = json.load(open(os.path.join(out, "config.json"))).get("dataset", "restmdd")
        except Exception:
            _ds = "restmdd"
        if _ds != "restmdd":   # ABIDE, SRPBS… : sites externes jamais consultés avant la campagne
            f.write(f"**Sites externes ({_ds}) fixés par une règle avant tout entraînement et jamais consultés auparavant ; "
                    "hyperparamètres gelés depuis REST-meta-MDD.**\n\n")
        else:
          f.write("**Attention : les sites holdout ont déjà été consultés dans des expériences antérieures "
                "(v2 à v6). Ils ne constituent pas un test indépendant vierge pour CHOISIR une méthode ; "
                "le protocole et la méthode principale (SAIL-G) sont fixés avant cette campagne.**\n\n")
        f.write("\n".join(md) + "\n\n## Métriques complémentaires (ACC comparable à FORGE ; FWT, intransigeance IM, "
                "calibration ECE ; générateur : MMD, DCR (audit exploratoire, pas une garantie de "
                "confidentialité), utilité TSTR vs TRTR (AUC) ; temps en s)\n\n" + "\n".join(md2))
        f.write("\n\n## Scénarios de déploiement (IND = inductif, sujet par sujet ; TRA = transductif ; "
                "INV_GAP = écart max. de probabilité d'un sujet entre 4 compositions de lot ; critère "
                f"inductif < {INV_TOL:g} ; en transductif > 0 attendu : contrôle de sensibilité du test)\n\n"
                + "\n".join(md3))
        fcols = [c for c in ["FORGE_SYN_R", "FORGE_REAL_R", "FORGE_SYN_EDGES", "FORGE_REAL_EDGES"]
                 if f"{c}_mean" in summ.columns]
        if fcols and summ[[f"{c}_mean" for c in fcols]].notna().any().any():
            fr = summ[summ[f"{fcols[0]}_mean"].notna()]
            f.write("\n\n## FORGE officiel : diagnostic du générateur FCM-VAE (r moyen et part des arêtes r >= 0,4, "
                    "synthétique vs réel)\n\n| Méthode | " + " | ".join(fcols) + " |\n" + "|---" * (len(fcols) + 1) + "|\n"
                    + "\n".join(f"| {r['method']} | " + " | ".join(f"{r[c + '_mean']:.3f}" for c in fcols) + " |"
                                 for _, r in fr.iterrows()))
        if hold_tab is not None:
            f.write("\n\n## Sites externes (holdout, jamais vus) : BA et AUC par site (moyenne sur graines et "
                    "ordres ; HOLD_BA / HOLD_AUC = moyenne NON pondérée de ces sites)\n\n"
                    + hold_tab.to_markdown(floatfmt=".3f"))
        if mem_tab is not None:
            f.write("\n\n## Mémoire conservée après chaque site (Ko)\n\n" + mem_tab.to_markdown(floatfmt=".0f"))
        if per_site is not None:
            f.write("\n\n## BA finale par site (après toute la séquence ; moyenne sur graines et ordres)\n\n"
                    + per_site.to_markdown(floatfmt=".3f"))
        f.write("\n\nMémoire (MEM_BYTES) : données et statistiques conservées par la méthode entre les sites "
                "(sujets réels, logits, générateurs, prototypes, statistiques d'harmonisation). Les paramètres du "
                "modèle courant et de l'enseignant figé sont identiques pour toutes les méthodes à enseignant "
                "et ne sont pas comptés.")
        f.write(f"\n\n## Comparaisons appariées ({refm} vs autres) : bootstrap hiérarchique graines→ordres "
                f"(p_boot, IC95 de la différence), correction de Holm ; Wilcoxon en complément"
                + (" — ATTENTION : moins de 5 graines, p_boot peu fiable" if df.seed.nunique() < 5 else "")
                + "\n\n")
        f.write(tests.to_markdown(index=False) if len(tests) else "(pas assez d'exécutions)\n")
        st_path = os.path.join(out, "steps.csv")
        if os.path.exists(st_path):
            st = pd.read_csv(st_path).dropna(subset=["old_drop", "delta_tilde"])
            st = st[st["step"] >= 2]   # étape 1 : un seul site précédent -> delta_tilde = 0,5 par construction (exclu)
            f.write("\n\n## Décalage vs oubli à l'arrivée d'un site (Spearman ; étapes >= 3e site, "
                    "l'étape 2 n'a pas de distance de référence)\n\n")
            for m, g in st.groupby("method"):
                if len(g) > 4:
                    rho = sstats.spearmanr(g["delta_tilde"], g["old_drop"])
                    f.write(f"- {m} : rho = {rho.correlation:.3f}, p = {rho.pvalue:.3g}, n = {len(g)}\n")
    with open(os.path.join(out, "summary_table.tex"), "w") as f:
        f.write("\n".join(tex))
    print(open(os.path.join(out, "summary.md")).read())
