"""Réglage des hyperparamètres et exécution multi-graines × multi-ordres avec reprise.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import copy
import json
import os
import numpy as np
import pandas as pd
from .config import METHOD_MIN_VERSION, set_seed
from .data import io_retry
from .graphs import build_adjacency
from .sites import make_splits
from .shift import compute_shift
from .runners import run_cl, run_joint

# =============================================================================
# 09  EXÉCUTION
# =============================================================================
# Grilles de même taille (4 valeurs) pour chaque méthode (équité). Si la valeur retenue est
# en bordure de grille, élargir la grille de TOUTES les méthodes et relancer --tune.
# v4 : grilles de 4-5 valeurs centrées sur les zones retenues en v2/v3 (moins de candidats =
# moins de « malédiction du gagnant » sur des validations bruitées)
TUNE_GRID = {   # v6 : valeurs couvrant les grilles publiées (benchmarks CGL, FORGE) et les zones v2-v5
    "EWC": {"ewc_lambda": [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]},   # bordures : 1e4 puis 1e5
    "LWF": {"lwf_lambda": [0.3, 1.0, 3.0, 10.0, 30.0]},   # v5 : bordure à 10
    "DERPP": {"der_alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},   # campagne v6.2 : bordure à 10
    "TWP": {"twp_lambda": [10.0, 100.0, 1000.0, 10000.0]},
    "FORGE-lite": {"forge_scale": [0.3, 1.0, 3.0, 10.0]},
    "SAIL": {"sail_scale": [0.1, 0.3, 1.0, 3.0, 10.0]},
    "SAIL-G": {"sail_scale": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},   # v6.0 rapide : bordure à 10
}


def base_method(mname):
    if mname.startswith("SAIL-G"):
        return "SAIL-G"
    return "SAIL" if mname.startswith("SAIL") else mname


def method_args(args, mname, tuned):
    """Copie des arguments avec les hyperparamètres retenus pour la méthode
    (les ablations SAIL-* héritent des valeurs de SAIL, sans nouvelle sélection)."""
    margs = copy.copy(args)
    for k, v in tuned.get("_backbone", {}).items():
        setattr(margs, k, v)
    for k, v in tuned.get(base_method(mname), {}).items():
        setattr(margs, k, v)
    if args.override_conv:
        margs.conv = args.override_conv
    return margs


def load_params(args):
    if os.path.exists(args.params):
        with open(args.params) as f:
            tuned = json.load(f)
        print(f"[tune] hyperparamètres chargés depuis {args.params} : {tuned}")
        return tuned
    return {}


def _ver(v):
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def append_csv(path, df):
    """Ajout sûr : les colonnes sont alignées sur l'en-tête existant (jamais de décalage) ;
    si de nouvelles colonnes apparaissent, le fichier est réécrit avec l'union des colonnes."""
    if not os.path.exists(path):
        df.to_csv(path, index=False)
        return
    cols = list(pd.read_csv(path, nrows=0).columns)
    if set(df.columns) <= set(cols):
        df.reindex(columns=cols).to_csv(path, mode="a", header=False, index=False)
    else:
        pd.concat([pd.read_csv(path), df], ignore_index=True).to_csv(path, index=False)


def invalidate_old_runs(runs_csv, steps_csv):
    """Supprime les exécutions faites avec une version périmée d'une méthode (METHOD_MIN_VERSION)
    pour qu'elles soient refaites ; toutes les autres sont conservées telles quelles."""
    prev = pd.read_csv(runs_csv)
    if "code_version" not in prev.columns:
        prev["code_version"] = np.nan
    stale = np.zeros(len(prev), dtype=bool)
    for m, v in METHOD_MIN_VERSION.items():
        stale |= (prev.method == m).values & np.array([_ver(x) < _ver(v) for x in prev.code_version])
    if stale.any():
        bad = set(zip(prev.method[stale], prev.seed[stale], prev.order_id[stale]))
        print(f"[reprise] {int(stale.sum())} exécution(s) d'une ancienne version refaite(s) : "
              f"{sorted({b[0] for b in bad})}")
        prev = prev[~stale]
        prev.to_csv(runs_csv, index=False)
        if os.path.exists(steps_csv):
            st = pd.read_csv(steps_csv)
            keep = [(m, s, o) not in bad for m, s, o in zip(st.method, st.seed, st.order_id)]
            st[keep].to_csv(steps_csv, index=False)
    return prev


def retune_methods(args, data, store, seq_sites, hold_sites, order, tuned):
    """Complément d'équité : re-sélection, sur la validation et avec les MÊMES graines de sélection, des
    méthodes dont la valeur retenue était en bordure de grille. L'encodeur est figé ; les valeurs déjà
    évaluées sont reprises du point de reprise de la sélection (mêmes scores), seules les nouvelles sont
    calculées. Les exécutions finales de ces méthodes faites avec l'ancienne valeur sont archivées."""
    rt = [m.strip() for m in args.retune.split(",") if m.strip()]
    if not rt:
        return tuned
    done_path = os.path.join(args.out, f"retune_{'_'.join(rt)}.json")
    if os.path.exists(done_path):
        with open(done_path) as f:
            new = json.load(f)
        print(f"[retune] déjà fait, rechargé : {new}")
    else:
        rargs = copy.copy(args)
        for k, v in tuned.get("_backbone", {}).items():
            setattr(rargs, k, v)
        rargs.methods, rargs.no_tune_backbone = rt, True
        rargs._bb_for_key = tuned.get("_backbone", {})     # mêmes clés que la sélection initiale
        rargs.params = done_path + ".tmp"
        rargs.tune_log_name = f"tune_log_retune_{'_'.join(rt)}.csv"
        new = tune(rargs, data, store, seq_sites, hold_sites, order)
        new = {m: new[m] for m in rt if m in new}
        with open(done_path, "w") as f:
            json.dump(new, f, indent=2)
        if os.path.exists(rargs.params):
            os.remove(rargs.params)
    changed = [m for m in rt if m in new and tuned.get(m) != new[m]]
    for m in rt:
        print(f"[retune] {m} : {tuned.get(m)} -> {new.get(m)}" + ("" if m in changed else " (inchangé)"))
    if changed:
        bak, k = args.params.replace(".json", "_avant_retune.json"), 2
        while os.path.exists(bak):
            bak, k = args.params.replace(".json", f"_avant_retune{k}.json"), k + 1
        with open(bak, "w") as f:
            json.dump(tuned, f, indent=2)
        tuned = dict(tuned, **{m: new[m] for m in changed})
        with open(args.params, "w") as f:
            json.dump(tuned, f, indent=2)
        runs_csv, steps_csv = os.path.join(args.out, "runs.csv"), os.path.join(args.out, "steps.csv")
        for path in (runs_csv, steps_csv):
            if os.path.exists(path):
                df = pd.read_csv(path)
                old = df[df.method.isin(changed)]
                if len(old):
                    arch, k = path.replace(".csv", "_avant_retune.csv"), 2
                    while os.path.exists(arch):          # archives successives conservées
                        arch, k = path.replace(".csv", f"_avant_retune{k}.csv"), k + 1
                    old.to_csv(arch, index=False)
                    df[~df.method.isin(changed)].to_csv(path, index=False)
                    print(f"[retune] {len(old)} lignes de {os.path.basename(path)} archivées ({changed}) : refaites")
    return tuned



BACKBONE_GRID = dict(wd=[5e-4, 1e-2, 5e-2], dropout=[0.3], hidden=[32, 64], lr=[1e-3], density=[0.1])
CONN_COMPLEXITY = {"pearson": 0, "tangent": 1}
# ordre de simplicité pour la règle « à un écart-type près » (du plus simple au plus complexe)
CONV_COMPLEXITY = {"linear": 0, "mlp": 1, "gcn": 2, "gin": 3, "gat": 3, "bnt": 4, "mamba": 4}


def simplicity_key(cfg):
    return (CONV_COMPLEXITY.get(cfg["conv"], 9), CONN_COMPLEXITY.get(cfg.get("conn", "pearson"), 9),
            cfg["hidden"], -cfg["wd"], -cfg["dropout"])


def backbone_configs(convs, default_density, conns=("pearson",), override=""):
    import itertools
    G = dict(BACKBONE_GRID)
    if override:
        G.update({k: list(v) for k, v in json.loads(override).items()})
    out = []
    for conn in conns:
        for conv in convs:
            dens = G["density"] if conv != "mlp" else [default_density]
            for wd, dr, hd, lr, de in itertools.product(G["wd"], G["dropout"], G["hidden"], G["lr"], dens):
                out.append(dict(conv=conv, conn=conn, wd=wd, dropout=dr, hidden=hd, lr=lr, density=de))
    return out


def _tune_contexts(args, data, store, seq_sites, hold_sites, order):
    """Splits, normalisation et décalage pour chaque graine de sélection (jamais celles du test final)."""
    out = []
    for ts in args.tune_seeds:
        splits = make_splits(data, seq_sites + hold_sites, ts, args.val_frac, args.test_frac)
        out.append((ts, splits, compute_shift(data, splits, order, args, ts)))
    return out


def tune(args, data, store, seq_sites, hold_sites, order):
    """Sélection sans fuite, en deux temps, critère = AUC moyenne sur les ensembles de VALIDATION,
    moyennée sur plusieurs graines de split dédiées (--tune_seeds), ordre de référence.
      1) backbone (weight decay, dropout, taille) choisi sur la borne JOINT, puis appliqué à TOUTES
         les méthodes (même modèle pour tous) ;
      2) hyperparamètre propre à chaque méthode continue, avec le backbone retenu.
    Aucun ensemble test ni site holdout n'intervient ; les valeurs sont ensuite figées."""
    ctxs = _tune_contexts(args, data, store, seq_sites, hold_sites, order)
    tuned, log = {}, []
    # reprise de la sélection après une coupure : chaque configuration évaluée est sauvegardée
    ck_path = os.path.join(args.out, "tune_checkpoint.json")
    ck = {}
    if os.path.exists(ck_path):
        with open(ck_path) as f:
            ck = json.load(f)
        print(f"[tune] reprise : {len(ck)} configurations déjà évaluées rechargées ({ck_path})")
    ck_tag = f"v6.2|seeds={args.tune_seeds}|order={list(order)}|deploy={args.deploy}"

    def score(mname, margs, key=None):
        if key is not None and f"{ck_tag}|{key}" in ck:
            return tuple(ck[f"{ck_tag}|{key}"])
        out = _score(mname, margs)
        if key is not None:
            ck[f"{ck_tag}|{key}"] = list(out)

            def _w():
                tmp = ck_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(ck, f)
                os.replace(tmp, ck_path)
            io_retry(_w)
        return out

    def _score(mname, margs):
        margs = copy.copy(margs)
        margs.refit, margs.ens = False, 1          # sélection : un modèle, early stopping sur la validation
        store.set_conn(getattr(margs, "conn", "pearson"))
        vals = []
        for ts, splits, shift in ctxs:
            store.set_norm(splits, hold_sites)
            set_seed(ts)
            ctx = dict(data=data, store=store, splits=splits, rng=np.random.default_rng(ts), seed=ts)
            if mname == "JOINT":
                vals.append(run_joint(order, hold_sites, splits, ctx, margs)[0]["VAL_AUC"])
            else:
                vals.append(run_cl(mname, order, hold_sites, splits, ctx, margs, shift)[0]["VAL_AUC"])
        return float(np.mean(vals)), float(np.std(vals))

    if not args.no_tune_backbone:
        best, best_s = None, -np.inf
        adj_cache = {}
        cfgs = backbone_configs(args.tune_convs, args.density, args.tune_conns, getattr(args, "bb_grid", ""))
        results = []
        print(f"[tune] {len(cfgs)} configurations d'encodeur x {len(ctxs)} graines")
        for i, cfg in enumerate(cfgs, 1):
            if cfg["density"] not in adj_cache:
                a_args = copy.copy(args)
                a_args.density = cfg["density"]
                adj_cache[cfg["density"]] = build_adjacency(data["fc"], a_args)
            store.set_adjacency(adj_cache[cfg["density"]])
            margs = copy.copy(args)
            for k, v in cfg.items():
                setattr(margs, k, v)
            desc = ",".join(f"{k}={v}" for k, v in cfg.items())
            m, sd = score("JOINT", margs, key=f"BACKBONE|{desc}")
            log.append(dict(method="BACKBONE", param=desc, value=None, VAL_AUC=m, VAL_AUC_sd=sd))
            print(f"[tune] backbone {i:>2}/{len(cfgs)} {desc:<62} VAL_AUC={m:.4f} ± {sd:.4f}")
            results.append((cfg, m, sd))
            if m > best_s:
                best, best_s = cfg, m
        # règle « à un écart-type près » (Hastie et al.) : parmi les configurations dont la moyenne
        # dépasse  meilleure - SE(meilleure), on retient la PLUS SIMPLE ; SE = sd / sqrt(nb graines)
        sd_best = [r[2] for r in results if r[0] is best][0]
        se = sd_best / np.sqrt(len(ctxs))
        ok = [r for r in results if r[1] >= best_s - se]
        chosen, chosen_s, _ = min(ok, key=lambda r: simplicity_key(r[0]))
        print(f"[tune] meilleure moyenne : {best} (VAL_AUC={best_s:.4f}, SE={se:.4f}) ; "
              f"{len(ok)} configuration(s) à moins d'un SE")
        best, best_s = chosen, chosen_s
        tuned["_backbone"] = best
        for k, v in best.items():
            setattr(args, k, v)
        store.set_adjacency(adj_cache[best["density"]])
        store.set_conn(best.get("conn", "pearson"))
        print(f"[tune] backbone retenu (règle à un écart-type, le plus simple) : {best} (VAL_AUC={best_s:.4f})")

    bases = sorted({base_method(m) for m in args.methods if base_method(m) in TUNE_GRID})
    for b in bases:
        (param, grid), = TUNE_GRID[b].items()
        best_v, best_s = None, -np.inf
        for v in grid:
            margs = copy.copy(args)
            setattr(margs, param, v)
            bbd = tuned.get("_backbone") or getattr(args, "_bb_for_key", {})
            bb = ",".join(f"{k}={v2}" for k, v2 in sorted(bbd.items()))
            m, sd = score(b, margs, key=f"{b}|{param}={v}|{bb}")
            log.append(dict(method=b, param=param, value=v, VAL_AUC=m, VAL_AUC_sd=sd))
            print(f"[tune] {b:10s} {param}={v:<8} VAL_AUC={m:.4f} ± {sd:.4f}")
            if m > best_s:
                best_v, best_s = v, m
        tuned[b] = {param: best_v}
        if best_v in (grid[0], grid[-1]):
            print(f"[tune] ATTENTION : {b} retient une valeur en bordure de grille ({param}={best_v})")
    pd.DataFrame(log).to_csv(os.path.join(args.out, getattr(args, "tune_log_name", "tune_log.csv")), index=False)
    with open(args.params, "w") as f:
        json.dump(tuned, f, indent=2)
    print(f"[tune] retenu : {tuned} -> {args.params}")
    return tuned
