"""Saillance par région et audit DCR.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import numpy as np
import torch
from .store import evaluation_section, predict_set

# =============================================================================
# 08  SAILLANCE PAR ROI ET AUDIT DE CONFIDENTIALITÉ
# =============================================================================
def roi_saliency(model, store, idx):
    """|gradient x entrée| du logit MDD-HC par rapport aux profils de connectivité, moyenné par ROI."""
    model.eval()
    x, a, _ = store.get(idx)
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        _, _, _, logits = model(x, a)
        (logits[:, 1] - logits[:, 0]).sum().backward()
    s = (x.grad * x).abs().sum(-1).mean(0).detach().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return s / (s.sum() + 1e-12)


@evaluation_section
def dcr_audit(model, store, splits, sites, protos, n_samples=500, rng=None):
    """Distance to Closest Record : pseudo-latents de la mémoire vs latents réels d'entraînement,
    comparée à la distance des latents test réels. Ratio ≈ 1 ou > 1 : pas de mémorisation visible."""
    rng = rng or np.random.default_rng(0)
    train_z, test_z = [], []
    for s in sites:
        train_z.append(predict_set(model, store, splits[s]["train"])[2].cpu().numpy())
        test_z.append(predict_set(model, store, splits[s]["test"])[2].cpu().numpy())
    train_z, test_z = np.concatenate(train_z), np.concatenate(test_z)
    synth = sample_protos(protos, n_samples, rng)[0]
    if synth is None:
        return np.nan

    def dcr(q):
        d = ((q[:, None, :] - train_z[None, :, :]) ** 2).sum(-1)
        return np.sqrt(d.min(1))

    return float(np.median(dcr(synth)) / (np.median(dcr(test_z)) + 1e-12))


def sample_protos(protos, n, rng):
    if not protos:
        return None, None
    keys = list(protos.keys())
    pick = rng.integers(0, len(keys), n)
    zs, ys = [], []
    for k in keys:
        cnt = int((pick == keys.index(k)).sum())
        if cnt == 0:
            continue
        mu, L = protos[k]["mu"], protos[k]["L"]
        zs.append(mu + rng.standard_normal((cnt, len(mu))) @ L.T)
        ys.append(np.full(cnt, k[1]))
    return np.concatenate(zs).astype(np.float32), np.concatenate(ys)
