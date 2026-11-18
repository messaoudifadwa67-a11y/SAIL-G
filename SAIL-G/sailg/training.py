"""Entraînement, protocole incrémental par domaine, évaluation inductive et métriques.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sstats
from .model import Net
from .store import batches, class_weights, evaluation_section, predict_set, score
from .shift import compute_shift
from .explain import dcr_audit, roi_saliency
from .methods import SAIL, make_method

# =============================================================================
# 06  ENTRAÎNEMENT ET PROTOCOLE
# =============================================================================
def train_on(model, method, groups_train, groups_val, ctx, args, fixed_epochs=None):
    """groups_* : liste de tableaux d'indices homogènes en site. Early stopping sur la validation
    (AUC moyenne des groupes de validation) ; jamais sur un ensemble test.
    fixed_epochs : réentraînement (--refit) avec un nombre d'époques déjà choisi, sans validation.
    Renvoie (meilleur score de validation, nombre d'époques du meilleur état)."""
    store, rng = ctx["store"], ctx["rng"]
    ytr = np.concatenate([ctx["data"]["y"][g] for g in groups_train])
    ctx["cw"] = class_weights(ytr, args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, wait, best_ep = -1.0, copy.deepcopy(model.state_dict()), 0, 0
    n_ep = int(fixed_epochs) if fixed_epochs else args.epochs
    for ep in range(n_ep):
        model.train()
        chunks = [c for g in groups_train for c in batches(g, args.bs, rng)]
        order = rng.permutation(len(chunks))
        for j in order:
            x, a, y = store.get(chunks[j])
            out = model(x, a)
            loss = F.cross_entropy(out[3], y, weight=ctx["cw"])
            loss = loss + method.extra_loss(model, out, x, a, y, ctx)
            if not torch.isfinite(loss):           # garde-fou : un pas non fini n'est jamais appliqué
                ctx["nonfinite"] = ctx.get("nonfinite", 0) + 1
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if fixed_epochs:
            continue
        sc = [score(*predict_set(model, store, g)[:2]) for g in groups_val]
        # critère : AUC de validation (sans seuil, plus stable que la BA sur ~25 sujets) ;
        # la BA ne sert que si une validation ne contient qu'une classe
        vsc = np.mean([auc if args.es_metric == "auc" and not np.isnan(auc) else ba for ba, auc in sc])
        if ep < args.min_epochs:
            if ep == args.min_epochs - 1:
                best, best_state, best_ep = vsc, copy.deepcopy(model.state_dict()), ep + 1
            continue
        if vsc > best + 1e-4:
            best, best_state, wait, best_ep = vsc, copy.deepcopy(model.state_dict()), 0, ep + 1
        else:
            wait += 1
            if wait >= args.patience:
                break
    if fixed_epochs:
        return np.nan, n_ep
    model.load_state_dict(best_state)
    return best, max(best_ep, 1)


def new_model(args, n_rois, method_name):
    norm = "none" if method_name == "SAIL-noSiteNorm" else "site"
    net = Net(n_rois, args.hidden, args.layers, args.conv, args.dropout, norm=norm,
              heads=args.heads, ssm_state=args.ssm_state, readout=args.readout).to(args.device)
    net.latent_mode = getattr(args, "deploy", "inductive")
    return net


def predict_ens(models, store, idx):
    """Probabilités moyennées sur les modèles de l'ensemble (un seul modèle si --ens 1)."""
    models = models if isinstance(models, (list, tuple)) else [models]
    ps = [predict_set(m, store, idx) for m in models]
    return np.mean([p[0] for p in ps], 0), ps[0][1]


def acc_of(p, y):
    return float(np.mean((np.nan_to_num(p, nan=0.5) >= 0.5).astype(int) == y))


def ece_of(p, y, bins=10):
    """Expected Calibration Error (confiance de la classe prédite, 10 intervalles)."""
    p = np.nan_to_num(p, nan=0.5)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    edges = np.linspace(0.5, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


@evaluation_section
def evaluate_all(models, store, splits, seq, hold):
    """BA, AUC, ACC sur le test de chaque site de la séquence ; BA sur chaque site holdout."""
    row_ba, row_auc, row_acc, hold_ba, hold_auc = [], [], [], [], []
    for s in seq:
        p, y = predict_ens(models, store, splits[s]["test"])
        ba, auc = score(p, y)
        row_ba.append(ba)
        row_auc.append(auc)
        row_acc.append(acc_of(p, y))
    for s in hold:  # site jamais vu : tout le site est un ensemble de test
        p, y = predict_ens(models, store, splits[s]["all"])
        ba, auc = score(p, y)
        hold_ba.append(ba)
        hold_auc.append(auc)
    return np.array(row_ba), np.array(row_auc), np.array(hold_ba), np.array(hold_auc), np.array(row_acc)


def set_deploy(models, store, mode, splits, hold):
    store.deploy = mode
    store.set_norm(splits, hold)
    for m in models:
        if hasattr(m, "latent_mode"):
            m.latent_mode = mode


INV_TOL = 1e-5


@torch.no_grad()
@evaluation_section
def invariance_gap(models, store, idx, other=None):
    """Indépendance de la prédiction vis-à-vis du lot. Pour les mêmes sujets (mode évaluation, aucun
    aléa), compare la prédiction de chaque sujet : (1) seul, (2) dans un lot de son site, (3) dans un
    lot mêlé à des sujets d'un autre site, (4) dans le lot (2) permuté. Renvoie l'écart maximal de
    probabilité ; critère d'acceptation : < INV_TOL. En transductif, l'écart doit être > 0 (contrôle
    de sensibilité du test)."""
    idx = np.asarray(idx)[:20]
    if len(idx) < 2:
        return np.nan
    p_one = np.array([predict_ens(models, store, idx[i:i + 1])[0][0] for i in range(len(idx))])
    p_site, _ = predict_ens(models, store, idx)
    gaps = [np.abs(p_site - p_one)]
    perm = np.random.default_rng(0).permutation(len(idx))
    p_perm, _ = predict_ens(models, store, idx[perm])
    gaps.append(np.abs(p_perm - p_site[perm]))
    if other is not None and len(other):
        mix = np.concatenate([idx, np.asarray(other)[:20]])
        p_mix, _ = predict_ens(models, store, mix)
        gaps.append(np.abs(p_mix[:len(idx)] - p_one))
    return float(max(g.max() for g in gaps))


def hold_cols(hold, hb, ha):
    """BA et AUC de chaque site externe (holdout) + moyennes NON pondérées par site."""
    out = dict(HOLD_AUC=float(np.nanmean(ha)) if len(hold) else np.nan)
    for s_, b_, a_ in zip(hold, hb, ha):
        out[f"HOLD_BA_S{s_}"], out[f"HOLD_AUC_S{s_}"] = float(b_), float(a_)
    return out


def deploy_metrics(models, store, splits, order, hold, met, H):
    """AA et HOLD_BA dans les DEUX scénarios de déploiement (inductif / transductif), plus le test
    d'invariance au lot. Le scénario principal (--deploy) est celui des colonnes AA / HOLD_BA."""
    main = store.deploy
    oth = splits[order[1]]["test"] if len(order) > 1 else None
    out = {f"AA_{main[:3].upper()}": met["AA"],
           f"HOLD_BA_{main[:3].upper()}": float(np.nanmean(H[-1])) if len(hold) else np.nan,
           f"HOLD_AUC_{main[:3].upper()}": met.get("HOLD_AUC", np.nan),
           f"INV_GAP_{main[:3].upper()}": invariance_gap(models, store, splits[order[0]]["test"], oth)}
    if main == "inductive" and out["INV_GAP_IND"] > INV_TOL:
        print(f"[warn] test d'invariance ÉCHOUÉ en inductif : écart {out['INV_GAP_IND']:.2e} > {INV_TOL}")
    alt = "transductive" if main == "inductive" else "inductive"
    try:
        set_deploy(models, store, alt, splits, hold)
        ba, _, hb, ha, _ = evaluate_all(models, store, splits, order, hold)
        out[f"AA_{alt[:3].upper()}"] = float(np.mean(ba))
        out[f"HOLD_BA_{alt[:3].upper()}"] = float(np.nanmean(hb)) if len(hold) else np.nan
        out[f"HOLD_AUC_{alt[:3].upper()}"] = float(np.nanmean(ha)) if len(hold) else np.nan
        out[f"INV_GAP_{alt[:3].upper()}"] = invariance_gap(models, store, splits[order[0]]["test"], oth)
    finally:
        set_deploy(models, store, main, splits, hold)
    return out


@evaluation_section
def final_ece(models, store, splits, seq):
    ps, ys = zip(*[predict_ens(models, store, splits[s]["test"]) for s in seq])
    return ece_of(np.concatenate(ps), np.concatenate(ys))


def cl_metrics(R, b=None):
    """b : BA de chaque site pour le modèle NON entraîné (FWT standard de Lopez-Paz & Ranzato, 2017) ;
    à défaut, 0,5 (hasard en BA)."""
    T = R.shape[0]
    final = R[-1, :T]
    aa = float(final.mean())
    aaa = float(np.mean([R[t, :t + 1].mean() for t in range(T)]))
    plast = float(np.mean([R[i, i] for i in range(T)]))
    if T > 1:
        bwt = float(np.mean([R[-1, i] - R[i, i] for i in range(T - 1)]))
        forg = float(np.mean([R[i:T - 1, i].max() - R[-1, i] for i in range(T - 1)]))
        bb = np.full(T, 0.5) if b is None else np.asarray(b, dtype=float)
        fwt = float(np.mean([R[t - 1, t] - bb[t] for t in range(1, T)]))
    else:
        bwt = forg = 0.0
        fwt = np.nan
    return dict(AA=aa, AAA=aaa, BWT=bwt, FOR=forg, PLAST=plast, FWT=fwt)


def val_score(models, store, splits, order):
    """AUC moyenne sur les ensembles de VALIDATION de tous les sites après la séquence.
    Sert uniquement à la sélection d'hyperparamètres (--tune), jamais à l'early stopping ni au test."""
    vals = [score(*predict_ens(models, store, splits[s]["val"]))[1] for s in order]
    return float(np.nanmean(vals))


def refit_splits(splits, hold):
    """Train := train + validation pour les sites de la séquence (le test et les holdout sont inchangés)."""
    out = {}
    for s, sp in splits.items():
        sp2 = dict(sp)
        if s not in hold:
            sp2["train"] = np.sort(np.concatenate([sp["train"], sp["val"]]))
        out[s] = sp2
    return out


def with_refit(run_core, order, hold, splits, ctx, args, shift=None):
    """Exécute run_core avec --ens / --refit. Refit : passe 1 = sélection (early stopping sur la
    validation, 1 modèle) -> nombre d'époques par site ; passe 2 = nouveaux modèles entraînés sur
    train+validation avec ces époques, évalués sur le test. VAL_AUC rapportée = celle de la passe 1."""
    if not getattr(args, "refit", False):
        return run_core(order, hold, splits, ctx, args, shift, n_models=args.ens, fixed=None)[:4]
    met1, _, _, _, eps = run_core(order, hold, splits, ctx, args, shift, n_models=1, fixed=None)
    store = ctx["store"]
    sp2 = refit_splits(splits, hold)
    store.set_norm(sp2, hold)
    shift2 = compute_shift(ctx["data"], sp2, order, args, ctx.get("seed", 0)) if shift is not None else None
    ctx2 = dict(ctx, splits=sp2)
    try:
        met, R, H, steps, _ = run_core(order, hold, sp2, ctx2, args, shift2, n_models=args.ens, fixed=eps)
    finally:
        store.set_norm(splits, hold)
    met["VAL_AUC"] = met1["VAL_AUC"]
    met["EPOCHS"] = float(np.mean(eps))
    # utilité du générateur : mesurée en passe 1, où la validation est disjointe du train
    for k in ("GEN_TSTR", "GEN_TRTR"):
        if k in met1:
            met[k] = met1[k]
    return met, R, H, steps


def _cl_core(method_name, order, hold, splits, ctx, args, shift, n_models=1, fixed=None):
    data, store = ctx["data"], ctx["store"]
    n_rois = data["fc"].shape[1]
    models, methods = [], []
    for k in range(n_models):
        torch.manual_seed(1000 * ctx.get("seed", 0) + k)
        models.append(new_model(args, n_rois, method_name))
        methods.append(make_method(method_name, args, n_rois))
    ctx["shift"] = shift
    T = len(order)
    R, RA, RC = np.full((T, T), np.nan), np.full((T, T), np.nan), np.full((T, T), np.nan)
    H = np.full((T, max(1, len(hold))), np.nan)
    sal0, exp_rho, exp_jac, steps, eps = None, [], [], [], []
    first = order[0]
    b0 = evaluate_all(models, store, splits, order, [])[0]    # modèles non entraînés (FWT)
    for t, s in enumerate(order):
        for model, method in zip(models, methods):
            method.before_site(t, s, ctx)
            _, ep = train_on(model, method, [splits[s]["train"]], [splits[s]["val"]], ctx, args,
                             fixed_epochs=None if fixed is None else fixed[t])
            method.after_site(t, s, model, ctx)
        eps.append(ep)
        R[t], RA[t], hb, ha, RC[t] = evaluate_all(models, store, splits, order, hold)
        if len(hold):
            H[t] = hb
        sal = evaluation_section(roi_saliency)(models[0], store, splits[first]["test"])   # stabilité : mesure
        if sal0 is None:
            sal0 = sal
        else:
            exp_rho.append(sstats.spearmanr(sal0, sal).correlation)
            top0, top = set(np.argsort(sal0)[-10:]), set(np.argsort(sal)[-10:])
            exp_jac.append(len(top0 & top) / len(top0 | top))
        old_drop = float(np.mean(R[t - 1, :t] - R[t, :t])) if t > 0 else np.nan
        steps.append(dict(step=t, site=s, mem_bytes=methods[0].memory_bytes(),
                          delta=shift[s][0], tau=shift[s][1], delta_tilde=shift[s][2],
                          old_drop=old_drop, plasticity=R[t, t]))
    met = cl_metrics(R, b0)
    mc = cl_metrics(RC)
    method = methods[0]
    met.update(hold_cols(hold, hb, ha))
    met.update(deploy_metrics(models, store, splits, order, hold, met, H))
    met.update(AA_ACC=mc["AA"], AAA_ACC=mc["AAA"], FOR_ACC=mc["FOR"],
               VAL_AUC=val_score(models, store, splits, order),
               AUC=float(np.nanmean(RA[-1])),
               HOLD_BA=float(np.nanmean(H[-1])) if len(hold) else np.nan,
               ECE=final_ece(models, store, splits, order),
               EXP_RHO=float(np.mean(exp_rho)) if exp_rho else np.nan,
               EXP_JAC=float(np.mean(exp_jac)) if exp_jac else np.nan,
               MEM_BYTES=method.memory_bytes(),
               STORES_REAL=int(method.stores_real_data),
               DCR_RATIO=np.nan, GEN_MMD=np.nan, GEN_DCR=np.nan, N_MODELS=n_models)
    if isinstance(method, SAIL) and method.protos:
        met["DCR_RATIO"] = dcr_audit(models[0], store, splits, order, method.protos, rng=np.random.default_rng(0))
    met.update(GEN_TSTR=np.nan, GEN_TRTR=np.nan, GEN_KS=np.nan, GEN_DEG_R=np.nan, GEN_CLUST_REL=np.nan)
    if getattr(method, "gen_audit", None):
        met["GEN_MMD"] = float(np.nanmean([g[0] for g in method.gen_audit]))
        met["GEN_DCR"] = float(np.nanmean([g[1] for g in method.gen_audit]))
        met["GEN_TSTR"] = float(np.nanmean([g[2] for g in method.gen_audit]))
        met["GEN_TRTR"] = float(np.nanmean([g[3] for g in method.gen_audit]))
        met["GEN_KS"] = float(np.nanmean([g[0] for g in method.gen_quality]))
        met["GEN_DEG_R"] = float(np.nanmean([g[1] for g in method.gen_quality]))
        met["GEN_CLUST_REL"] = float(np.nanmean([g[2] for g in method.gen_quality]))
    return met, R, H, steps, eps
