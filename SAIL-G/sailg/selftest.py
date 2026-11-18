"""Tests automatiques du protocole (--selftest), dont tests de mutation.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import copy
import glob
import os
import time
import numpy as np
import pandas as pd
import torch
from scipy import io as sio
from . import data as _data_mod
from .data import build_dataset, io_retry
from .graphs import build_adjacency
from .sites import make_splits
from .store import AUDIT, Store
from .methods import ER, ERMem, sailg_floats_per_site
from .training import (
    INV_TOL, cl_metrics, evaluate_all, invariance_gap, new_model, refit_splits, set_deploy)
from .forge import DenseGCNConv, FCMVAE, FCMVAE_CFG
from .stats import hboot, hboot_ci

# =============================================================================
# 09b  TESTS UNITAIRES DU PROTOCOLE (--selftest)
# =============================================================================
def run_selftest(args):
    """Vérifie, indépendamment des résultats, les composants dont dépend la validité du protocole."""
    import tempfile
    res = []

    def check(name, ok, detail=""):
        res.append((name, bool(ok), detail))
        print(f"[selftest] {'OK   ' if ok else 'ÉCHEC'} {name} {detail}")

    # 1. FWT standard et autres métriques sur une matrice connue
    R = np.array([[0.8, 0.6, 0.55], [0.7, 0.9, 0.65], [0.6, 0.8, 0.85]])
    m = cl_metrics(R, b=np.array([0.5, 0.52, 0.48]))
    check("FWT = moyenne(R[t-1,t] - b[t])", abs(m["FWT"] - np.mean([0.6 - 0.52, 0.65 - 0.48])) < 1e-12)
    check("FOR / BWT", abs(m["FOR"] - np.mean([0.8 - 0.6, 0.9 - 0.8])) < 1e-12
          and abs(m["BWT"] - np.mean([0.6 - 0.8, 0.8 - 0.9])) < 1e-12)

    # 2. bootstrap hiérarchique
    g = pd.DataFrame(dict(seed=np.repeat([0, 1, 2], 3), order_id=np.tile([0, 1, 2], 3), x=np.full(9, 0.7)))
    lo, hi = hboot_ci(g, "x", n=200)
    check("bootstrap hiérarchique : constante -> IC dégénéré", abs(lo - 0.7) < 1e-12 and abs(hi - 0.7) < 1e-12)
    g2 = g.assign(x=np.repeat([0.1, 0.2, 0.9], 3))
    b2 = hboot(g2, "x", n=500)
    check("bootstrap hiérarchique : variance inter-graines conservée", b2.std() > 0.1, f"(sd={b2.std():.3f})")

    # 3. données jouets : 3 sites séquentiels + 1 holdout
    rng = np.random.default_rng(0)
    Rr, n_s = 12, 40
    fc, site, y = [], [], []
    for s_ in range(4):
        for j in range(n_s):
            M = rng.normal(0.3 * s_, 1.0, (Rr, Rr)).astype(np.float32)
            M = (M + M.T) / 2
            np.fill_diagonal(M, 0)
            fc.append(M); site.append(s_ + 1); y.append(j % 2)
    data = dict(fc=np.stack(fc), site=np.array(site), y=np.array(y), ids=np.arange(len(y)))
    targs = copy.copy(args)
    targs.device, targs.density, targs.hidden, targs.conv, targs.deploy = "cpu", 0.2, 16, "gcn", "inductive"
    A = build_adjacency(data["fc"], targs)
    st = Store(data, A, "cpu")
    seq, hold = [1, 2, 3], [4]
    sp = make_splits(data, seq + hold, 0, 0.15, 0.15)
    st.deploy = "inductive"
    st.set_norm(sp, hold)
    tr_all = np.concatenate([sp[q]["train"] for q in seq])
    pool_mu = torch.from_numpy(data["fc"][tr_all]).mean(0)
    mu_h, _ = st.stats_for(sp[4]["all"][:3])
    check("holdout inductif : statistiques = train groupé des sites appris", torch.allclose(mu_h, pool_mu, atol=1e-6))
    xh = st.get(sp[4]["all"][:5])[0]
    xh_ref = (torch.from_numpy(data["fc"][sp[4]["all"][:5]]) - pool_mu) / st.SD[st.pool_id]
    check("holdout inductif : entrée normalisée sans données du site", torch.allclose(xh, xh_ref, atol=1e-5))
    st.deploy = "transductive"
    st.set_norm(sp, hold)
    mu_t, _ = st.stats_for(sp[4]["all"][:3])
    check("holdout transductif : statistiques du site lui-même (scénario v5)",
          torch.allclose(mu_t, torch.from_numpy(data["fc"][sp[4]["all"]]).mean(0), atol=1e-6))
    st.deploy = "inductive"
    st.set_norm(sp, hold)
    disj = all(len(set(sp[q]["train"]) & set(sp[q]["test"])) == 0 and len(set(sp[q]["val"]) & set(sp[q]["test"])) == 0
               for q in seq)
    sp2 = refit_splits(sp, hold)
    check("splits disjoints ; refit = train+val, test inchangé",
          disj and all(np.array_equal(sp2[q]["test"], sp[q]["test"]) for q in seq)
          and all(len(set(sp2[q]["train"]) & set(sp[q]["test"])) == 0 for q in seq))

    # 4. invariance au lot : satisfaite en inductif, VIOLÉE en transductif (le test est sensible)
    net = new_model(targs, Rr, "FT")
    net.train()
    for q in seq:      # quelques passes d'entraînement pour renseigner les moyennes glissantes
        x, a, _ = st.get(sp[q]["train"])
        net(x, a)
    g_ind = invariance_gap([net], st, sp[1]["test"], sp[2]["test"])
    check("invariance au lot (inductif) < tolérance", g_ind < INV_TOL, f"(écart {g_ind:.1e})")
    set_deploy([net], st, "transductive", sp, hold)
    g_tra = invariance_gap([net], st, sp[1]["test"], sp[2]["test"])
    check("test d'invariance sensible : écart > 0 en transductif", g_tra > 1e-4, f"(écart {g_tra:.1e})")
    set_deploy([net], st, "inductive", sp, hold)

    # 4b. détecteur de fuite : une lecture du test hors évaluation est détectée ; dans une section
    #     d'évaluation elle ne l'est pas
    forb = set(sp[1]["test"].tolist())
    AUDIT["seen"].clear()
    st.get(sp[1]["train"])
    ok_clean = not (AUDIT["seen"] & forb)
    st.get(sp[1]["test"])                                   # défaut introduit volontairement
    caught = bool(AUDIT["seen"] & forb)
    AUDIT["seen"].clear()
    evaluate_all([net], st, sp, seq, hold)
    ok_eval = not (AUDIT["seen"] & forb)
    check("détecteur de fuite : défaut volontaire détecté, évaluation autorisée", ok_clean and caught and ok_eval)
    # 4c. défaut volontaire sur la normalisation : en transductif le holdout utilise ses propres données,
    #     ce que le test 3 doit distinguer (contrôle de sensibilité)
    st.deploy = "transductive"
    st.set_norm(sp, hold)
    mu_bad, _ = st.stats_for(sp[4]["all"][:3])
    check("test holdout sensible au défaut (statistiques propres en transductif)",
          not torch.allclose(mu_bad, pool_mu, atol=1e-6))
    st.deploy = "inductive"
    st.set_norm(sp, hold)
    AUDIT["seen"].clear()

    # 4d. FORGE officiel : couche GCN dense = formule de GCNConv (boucles propres, normalisation symétrique)
    torch.manual_seed(0)
    conv = DenseGCNConv(4, 3)
    xg = torch.randn(1, 5, 4)
    wg = torch.zeros(1, 5, 5)
    for (i, j, v) in ((0, 1, 0.5), (1, 2, 1.0), (3, 4, 0.7)):
        wg[0, i, j] = wg[0, j, i] = v
    ah = wg[0] + torch.eye(5)
    dd = ah.sum(1) ** -0.5
    ref = (dd[:, None] * ah * dd[None, :]) @ (xg[0] @ conv.lin.weight.T) + conv.bias
    vae = FCMVAE(12, dict(FCMVAE_CFG, latent_dim=6, K=4, enc_d_model=16, enc_heads=2, enc_d_ff=16, enc_out_dim=8,
                          enc_k_pe=4))
    syn = vae.sample(torch.tensor([0, 1, 1]))
    check("FORGE officiel : GCN dense = GCNConv ; FCM-VAE produit des FC symétriques dans [-1, 1]",
          torch.allclose(conv(xg, wg)[0], ref, atol=1e-5) and syn.shape == (3, 12, 12)
          and torch.allclose(syn, syn.transpose(1, 2), atol=1e-6) and float(syn.abs().max()) <= 1.0)

    # 5. budget mémoire ER-mem = SAIL-G
    margs = copy.copy(targs)
    margs.n_seq_sites, margs.gen_rank = 10, 8
    er = ERMem(margs, 116)
    gaps = []
    for t_ in range(1, 11):     # capacité d'ER-mem après t sites vs mémoire de SAIL-G après t sites
        cap = max(4, int(round(t_ * er.per_site))) * 116 * 116 * 4
        gaps.append(abs(cap - t_ * sailg_floats_per_site(116, 8) * 4))
    check("ER-mem : budget = SAIL-G à CHAQUE étape (±1 sujet)", max(gaps) <= 116 * 116 * 4,
          f"(écart max {max(gaps) / 1e6:.3f} Mo ; après 10 sites "
          f"{max(4, int(round(10 * er.per_site))) * 116 * 116 * 4 / 1e6:.2f} vs "
          f"{10 * sailg_floats_per_site(116, 8) * 4 / 1e6:.2f} Mo)")
    # tampon réellement rempli (et non la capacité théorique) : 3 sites jouets, capacité 25
    er2 = ER(targs, Rr)
    er2.buffer = 25
    cctx = dict(rng=np.random.default_rng(0), splits=sp, data=data, store=st)
    for t_, q in enumerate(seq):
        er2.after_site(t_, q, net, cctx)
    filled = sum(len(v) for v in er2.buf.values())
    check("tampon ER rempli exactement à sa capacité", filled == 25, f"({filled}/25)")

    # 6. manifeste du cache : acceptation, refus si configuration/fichiers changent, détection d'altération
    tmp = tempfile.mkdtemp()
    ddir = os.path.join(tmp, "mats")
    rng2 = np.random.default_rng(1)
    os.makedirs(ddir)
    for s_ in (1, 2):
        for j in range(6):
            sio.savemat(os.path.join(ddir, f"ROISignals_S{s_}-{1 + j % 2}-{j + 1:04d}.mat"),
                        {"ROISignals": rng2.normal(0, 1, (120, 20))})
    cargs = copy.copy(args)
    cargs.dataset, cargs.data_dir, cargs.roi_start, cargs.roi_end = "restmdd", ddir, 0, 20
    cargs.min_tp, cargs.max_bad_roi, cargs.exclude_sites, cargs.synthetic = 50, 0.05, "", False
    cargs.out, cargs.cache, cargs.cache_spot, cargs.allow_legacy_cache = tmp, os.path.join(tmp, "c.npz"), 100, False
    cargs.atlas_check = "warn"          # fichiers jouets à 20 colonnes (le format 1833 est testé plus bas)
    d0 = build_dataset(cargs)

    def refused(a):
        try:
            build_dataset(a)
            return False
        except SystemExit:
            return True

    check("cache reconstruit puis rechargé avec manifeste", not refused(cargs) and len(d0["ids"]) == 12)
    c3 = copy.copy(cargs)
    c3.atlas_check = "strict"
    check("format brut refusé s'il n'est pas temps x 1833 ROI (REST-meta-MDD)", refused(c3))
    c2 = copy.copy(cargs)
    c2.min_tp = 60
    check("cache refusé si un paramètre de prétraitement change", refused(c2))
    sio.savemat(os.path.join(ddir, "ROISignals_S2-1-0099.mat"), {"ROISignals": rng2.normal(0, 1, (120, 20))})
    check("cache refusé si la liste des fichiers change", refused(cargs))
    os.remove(os.path.join(ddir, "ROISignals_S2-1-0099.mat"))
    dd = dict(np.load(cargs.cache, allow_pickle=True))
    dd["fc"] = dd["fc"].copy()
    dd["fc"][3] += 0.01
    np.savez_compressed(cargs.cache, **dd)
    check("cache refusé si les FC ne correspondent plus aux fichiers bruts", refused(cargs))
    np.savez_compressed(cargs.cache, **dict(np.load(cargs.cache, allow_pickle=True)))
    dd["fc"][3] -= 0.01
    np.savez_compressed(cargs.cache, **dd)
    f0 = sorted(glob.glob(os.path.join(ddir, "*.mat")))[0]
    raw0 = sio.loadmat(f0)["ROISignals"]
    time.sleep(1.1)
    sio.savemat(f0, {"ROISignals": raw0 + 1e-3})          # contenu d'un fichier source modifié
    check("cache refusé si le CONTENU d'un fichier source change", refused(cargs))
    sio.savemat(f0, {"ROISignals": raw0})
    os.remove(cargs.cache + ".manifest.json")
    check("cache sans manifeste (antérieur à v6) refusé par défaut", refused(cargs))
    # lecture robuste : une déconnexion transitoire de Drive est absorbée, une panne durable arrête
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError(107, "Transport endpoint is not connected")
        return "ok"

    _sleep, _rem = time.sleep, _data_mod._remount_drive
    time.sleep = lambda *_: None
    _data_mod._remount_drive = lambda: False      # simulation : ne JAMAIS remonter le vrai Drive
    print("[selftest] simulation d'une déconnexion de Drive : les messages [io] qui suivent sont ATTENDUS")
    try:
        ok_retry = io_retry(flaky) == "ok"

        def dead():
            raise OSError(107, "Transport endpoint is not connected")
        try:
            io_retry(dead)
            ok_stop = False
        except SystemExit:
            ok_stop = True
    finally:
        time.sleep = _sleep
        _data_mod._remount_drive = _rem
    check("Drive déconnecté : nouvel essai puis arrêt explicite si la panne dure", ok_retry and ok_stop)

    n_ok = sum(r[1] for r in res)
    print(f"[selftest] {n_ok}/{len(res)} tests réussis")
    pd.DataFrame(res, columns=["test", "ok", "detail"]).to_csv(os.path.join(args.out, "selftest.csv"), index=False)
    if n_ok < len(res):
        raise SystemExit("[selftest] des tests ont échoué : ne pas lancer la campagne")
    return res
