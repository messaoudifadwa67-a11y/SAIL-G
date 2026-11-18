"""Point d'entrée : python -m sailg …

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import copy
import glob
import json
import os
import time
import numpy as np
import pandas as pd
from .config import CODE_VERSION, NOTEBOOK_ARGS, get_args, set_seed
from .data import (
    atlas_check, build_dataset, demographics, find_pheno, io_retry, make_synthetic,
    mount_drive_if_needed)
from .graphs import build_adjacency
from .sites import make_splits, select_sites, site_orders
from .store import AUDIT, Store
from .shift import compute_shift
from .forge import run_forge_official
from .runners import run_cl, run_joint, run_logreg
from .experiment import append_csv, invalidate_old_runs, load_params, method_args, retune_methods, tune
from .selftest import run_selftest
from .stats import summarize
from .figures import make_figures

def main(argv=None):
    args = get_args(argv)
    if not args.synthetic:          # Drive monté AVANT toute écriture sous /content/drive
        mount_drive_if_needed(args.data_dir)
    os.makedirs(args.out, exist_ok=True)
    if args.selftest:
        run_selftest(args)
        if not args.methods_after_selftest:
            return
    if args.synthetic:
        args.data_dir = os.path.join(args.out, "synthetic_mat")
        if not glob.glob(os.path.join(args.data_dir, "*.mat")):
            print("[synth] génération des fichiers .mat synthétiques…")
            make_synthetic(args.data_dir)
        args.seq_sites, args.holdout_sites = "auto", "auto"
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=2, default=str)

    data = build_dataset(args)
    atlas_check(data["fc"], args, args.out)
    qc_path = os.path.join(args.out, "qc_log.csv")
    if os.path.exists(qc_path):
        q = pd.read_csv(qc_path)
        ex = q[~q["kept"].astype(bool)]
        if len(ex):
            print(f"[qc] {len(ex)} sujets écartés :", ex["reason"].astype(str).str.extract(r"^([a-z_]+)")[0].value_counts().to_dict())
    demographics(data, find_pheno(args), args.out)
    A = build_adjacency(data["fc"], args)
    store = Store(data, A, args.device, input_norm=args.input_norm, conn=args.conn, shrink=args.tangent_shrink)
    store.deploy = args.deploy
    print(f"[config] protocole={args.protocol} | graphe={args.adj} | refit={args.refit} | ensemble={args.ens}")
    seq_sites, hold_sites, _ = select_sites(data, args)
    args.n_seq_sites = len(seq_sites)          # ER-mem : budget mémoire égal à celui de SAIL-G
    print(f"[config] déploiement : {args.deploy} (prédiction "
          + ("sujet par sujet, sans statistique tirée des sujets évalués)" if args.deploy == "inductive"
             else "avec statistiques de l'ensemble non étiqueté évalué)"))
    orders = site_orders(seq_sites, args.n_orders)
    pd.DataFrame({"order_id": range(len(orders)), "order": [str(o) for o in orders]}).to_csv(
        os.path.join(args.out, "orders.csv"), index=False)

    if args.tune and not os.path.exists(args.params):
        tuned = tune(args, data, store, seq_sites, hold_sites, orders[0])
    else:  # reprise : la sélection déjà faite est rechargée, jamais refaite sur d'autres données
        tuned = load_params(args)
    bb = tuned.get("_backbone", {})
    a_args = copy.copy(args)
    a_args.density = bb.get("density", args.density)
    store.set_adjacency(build_adjacency(data["fc"], a_args))   # densité retenue
    store.set_conn(bb.get("conn", args.conn))                 # connectivité retenue
    if args.retune:
        tuned = retune_methods(args, data, store, seq_sites, hold_sites, orders[0], tuned)
    if bb:
        print(f"[modèle] encodeur utilisé par toutes les méthodes : {bb}"
              + (f" -> remplacé par {args.override_conv} (--override_conv)" if args.override_conv else ""))

    runs_csv = os.path.join(args.out, "runs.csv")
    steps_csv = os.path.join(args.out, "steps.csv")
    done = set()
    if os.path.exists(runs_csv):
        prev = invalidate_old_runs(runs_csv, steps_csv)
        done = set(zip(prev.method, prev.seed, prev.order_id))
    os.makedirs(os.path.join(args.out, "matrices"), exist_ok=True)

    t0 = time.time()
    for seed in args.seeds:
        splits = make_splits(data, seq_sites + hold_sites, seed, args.val_frac, args.test_frac)
        store.set_norm(splits, hold_sites)
        forbidden = set(np.concatenate([splits[q]["test"] for q in seq_sites]
                                       + [splits[q]["all"] for q in hold_sites]).tolist())
        for oid, order in enumerate(orders):
            shift = compute_shift(data, splits, order, args, seed)
            for mname in args.methods:
                if (mname, seed, oid) in done:
                    continue
                if mname in ("JOINT", "LOGREG") and oid > 0:
                    continue  # les références jointes ne dépendent pas de l'ordre
                margs = method_args(args, mname, tuned)
                set_seed(seed)
                ctx = dict(data=data, store=store, splits=splits, rng=np.random.default_rng(seed), seed=seed)
                tm = time.time()
                AUDIT["seen"].clear()
                if mname == "JOINT":
                    met, R, H, steps = run_joint(order, hold_sites, splits, ctx, margs)
                elif mname == "LOGREG":
                    met, R, H, steps = run_logreg(order, hold_sites, splits, ctx, margs)
                elif mname.startswith("FORGE-off"):
                    met, R, H, steps = run_forge_official(mname, order, hold_sites, splits, ctx, margs, shift)
                else:
                    met, R, H, steps = run_cl(mname, order, hold_sites, splits, ctx, margs, shift)
                leak = AUDIT["seen"] & forbidden
                if leak:
                    raise SystemExit(f"[audit] FUITE : {mname} a lu {len(leak)} sujets test/holdout hors évaluation "
                                     f"(ex. {sorted(leak)[:5]}) -> arrêt, résultats non enregistrés")
                met["AUDIT_READ"], met["AUDIT_LEAK"] = len(AUDIT["seen"]), 0
                row = dict(method=mname, seed=seed, order_id=oid, order=str(order),
                           seconds=round(time.time() - tm, 1), **met, code_version=CODE_VERSION)
                io_retry(append_csv, runs_csv, pd.DataFrame([row]))
                if steps:
                    st = pd.DataFrame(steps)
                    st.insert(0, "order_id", oid)
                    st.insert(0, "seed", seed)
                    st.insert(0, "method", mname)
                    io_retry(append_csv, steps_csv, st)
                io_retry(np.save, os.path.join(args.out, "matrices", f"R_{mname}_s{seed}_o{oid}.npy"), R)
                io_retry(np.save, os.path.join(args.out, "matrices", f"H_{mname}_s{seed}_o{oid}.npy"), H)
                print(f"[run] {mname:16s} seed={seed} order={oid} AA={met['AA']:.3f} "
                      f"FOR={met['FOR'] if not np.isnan(met['FOR']) else float('nan'):.3f} "
                      f"HOLD={met['HOLD_BA']:.3f} ({row['seconds']}s)")
    print(f"[run] terminé en {(time.time() - t0) / 60:.1f} min")
    summarize(args.out, len(seq_sites))
    make_figures(args.out)



def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


def run():
    if _in_notebook():
        print(f"[notebook] SAIL-CGL version {CODE_VERSION} | arguments utilisés : {NOTEBOOK_ARGS}")
        main(NOTEBOOK_ARGS)
    else:
        main()
