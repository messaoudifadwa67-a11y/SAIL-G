"""Exécution d'une séquence pour une méthode continue, l'entraînement joint et la régression logistique.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import numpy as np
import torch
from .store import evaluation_section, score
from .methods import Method
from .training import (
    _cl_core, acc_of, deploy_metrics, ece_of, evaluate_all, final_ece, hold_cols, new_model,
    refit_splits, train_on, val_score, with_refit)

def run_cl(method_name, order, hold, splits, ctx, args, shift):
    core = lambda o, h, sp, c, a, sh, n_models, fixed: _cl_core(method_name, o, h, sp, c, a, sh, n_models, fixed)
    return with_refit(core, order, hold, splits, ctx, args, shift)


def _joint_core(order, hold, splits, ctx, args, shift=None, n_models=1, fixed=None):
    """Borne supérieure : accès simultané à tous les sites de la séquence (non continu)."""
    data, store = ctx["data"], ctx["store"]
    models, eps = [], []
    for k in range(n_models):
        torch.manual_seed(1000 * ctx.get("seed", 0) + k)
        model = new_model(args, data["fc"].shape[1], "JOINT")
        _, ep = train_on(model, Method(args, data["fc"].shape[1]), [splits[s]["train"] for s in order],
                         [splits[s]["val"] for s in order], ctx, args,
                         fixed_epochs=None if fixed is None else fixed[0])
        models.append(model)
        eps.append(ep)
    rb, ra, hb, ha, rc = evaluate_all(models, store, splits, order, hold)
    met = dict(AA=float(rb.mean()), AAA=np.nan, BWT=np.nan, FOR=np.nan, PLAST=np.nan, FWT=np.nan,
               AA_ACC=float(rc.mean()), AAA_ACC=np.nan, FOR_ACC=np.nan,
               VAL_AUC=val_score(models, store, splits, order), AUC=float(np.nanmean(ra)),
               HOLD_BA=float(np.nanmean(hb)) if len(hold) else np.nan,
               ECE=final_ece(models, store, splits, order),
               EXP_RHO=np.nan, EXP_JAC=np.nan, MEM_BYTES=np.nan, STORES_REAL=1, DCR_RATIO=np.nan,
               GEN_MMD=np.nan, GEN_DCR=np.nan, GEN_TSTR=np.nan, GEN_TRTR=np.nan, N_MODELS=n_models)
    R = np.tile(rb, (len(order), 1))
    H = np.tile(hb if len(hold) else np.array([np.nan]), (len(order), 1))
    met.update(hold_cols(hold, hb, ha))
    met.update(deploy_metrics(models, store, splits, order, hold, met, H))
    return met, R, H, [], [int(round(np.mean(eps)))]


def run_joint(order, hold, splits, ctx, args):
    return with_refit(_joint_core, order, hold, splits, ctx, args, None)


@evaluation_section
def logreg_eval_feats(store, idx, iu):
    """Caractéristiques des sujets ÉVALUÉS (test, holdout) : utilisées seulement pour prédire."""
    x, _, y = store.get(idx)
    return x.cpu().numpy()[:, iu[0], iu[1]], y.cpu().numpy()


def run_logreg(order, hold, splits, ctx, args):
    """Référence linéaire : régression logistique L2 sur le triangle supérieur des connectivités (mêmes
    entrées que les GNN), entraînement joint, C choisi sur la VALIDATION ; --refit : réajustée sur
    train+validation avec le C retenu."""
    from sklearn.linear_model import LogisticRegression
    store = ctx["store"]
    n = ctx["data"]["fc"].shape[1]
    iu = np.triu_indices(n, 1)

    def feats(idx):
        x, _, y = store.get(idx)
        return x.cpu().numpy()[:, iu[0], iu[1]], y.cpu().numpy()

    Xtr, ytr = map(np.concatenate, zip(*[feats(splits[s]["train"]) for s in order]))
    best = None
    for C in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1):
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        v = np.mean([score(clf.predict_proba(feats(splits[s]["val"])[0])[:, 1], feats(splits[s]["val"])[1])[1]
                     for s in order])
        if best is None or v > best[0]:
            best = (v, clf, C)
    vauc, clf, C = best
    if getattr(args, "refit", False):
        sp2 = refit_splits(splits, hold)
        store.set_norm(sp2, hold)
        try:
            X2, y2 = map(np.concatenate, zip(*[feats(sp2[s]["train"]) for s in order]))
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X2, y2)
            te = {s: logreg_eval_feats(store, sp2[s]["test"], iu) for s in order}
            ho = {s: logreg_eval_feats(store, sp2[s]["all"], iu) for s in hold}
        finally:
            store.set_norm(splits, hold)
    else:
        te = {s: logreg_eval_feats(store, splits[s]["test"], iu) for s in order}
        ho = {s: logreg_eval_feats(store, splits[s]["all"], iu) for s in hold}
    pt = {s: clf.predict_proba(te[s][0])[:, 1] for s in order}
    rb, ra = zip(*[score(pt[s], te[s][1]) for s in order])
    rc = [acc_of(pt[s], te[s][1]) for s in order]
    hs = [score(clf.predict_proba(ho[s][0])[:, 1], ho[s][1]) for s in hold]
    hb, ha = [h[0] for h in hs], [h[1] for h in hs]
    ece = ece_of(np.concatenate([pt[s] for s in order]), np.concatenate([te[s][1] for s in order]))
    met = dict(AA=float(np.mean(rb)), AAA=np.nan, BWT=np.nan, FOR=np.nan, PLAST=np.nan, FWT=np.nan,
               AA_ACC=float(np.mean(rc)), AAA_ACC=np.nan, FOR_ACC=np.nan, VAL_AUC=float(vauc),
               AUC=float(np.nanmean(ra)), HOLD_BA=float(np.mean(hb)) if hold else np.nan, ECE=ece,
               EXP_RHO=np.nan, EXP_JAC=np.nan, MEM_BYTES=np.nan, STORES_REAL=1, DCR_RATIO=np.nan,
               GEN_MMD=np.nan, GEN_DCR=np.nan, N_MODELS=1)
    met.update(hold_cols(hold, hb, ha))
    met["HOLD_AUC_IND" if store.deploy == "inductive" else "HOLD_AUC_TRA"] = met["HOLD_AUC"]
    R = np.tile(np.array(rb), (len(order), 1))
    H = np.tile(np.array(hb) if hold else np.array([np.nan]), (len(order), 1))
    return met, R, H, []
