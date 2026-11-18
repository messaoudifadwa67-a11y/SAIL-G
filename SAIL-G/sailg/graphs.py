"""Construction des graphes de connectivité (Fisher z, arêtes top-k, espace tangent).

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import numpy as np
import torch

# =============================================================================
# 02  GRAPHES
# =============================================================================
def topk_adjacency(fc, density):
    """Adjacence binaire symétrique conservant la fraction 'density' des |z| les plus forts."""
    fc = np.asarray(fc)
    n, r, _ = fc.shape
    iu = np.triu_indices(r, 1)
    k = max(1, int(round(density * len(iu[0]))))
    A = np.zeros((n, r, r), dtype=np.uint8)
    for i in range(0, n, 512):                      # vectorisé par blocs (mémoire bornée)
        v = np.abs(fc[i:i + 512][:, iu[0], iu[1]])
        thr = np.partition(v, -k, axis=1)[:, -k]
        A[i:i + 512, iu[0], iu[1]] = (v >= thr[:, None]).astype(np.uint8)
    return A | A.transpose(0, 2, 1)


def build_adjacency(fc, args):
    """Graphe binaire par sujet : top-k des |z| (défaut) ou seuil |r| > tau (protocole FORGE)."""
    if getattr(args, "adj", "topk") == "threshold":
        r = np.abs(np.tanh(np.asarray(fc, dtype=np.float32)))
        A = (r > args.tau).astype(np.uint8)
        idx = np.arange(A.shape[-1])
        A[:, idx, idx] = 0
        return A
    return topk_adjacency(fc, args.density)


# ---------- espace tangent (Varoquaux et al. 2010 ; Dadi et al. 2019) ----------
def _eig_apply(S, fn):
    w, V = torch.linalg.eigh(S)
    return (V * fn(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def _spd_corr(z, shrink):
    C = torch.tanh(z.double())
    eye = torch.eye(C.shape[-1], dtype=C.dtype)
    C = C * (1 - eye) + eye
    return (1 - shrink) * C + shrink * eye


def tangent_features(z_all, z_ref, shrink=0.1):
    """Coordonnées tangentes log(G^-1/2 C G^-1/2), G = moyenne log-euclidienne des matrices de référence.
    La référence ne contient que des données autorisées (train du site, ou holdout non étiqueté)."""
    G = _eig_apply(_eig_apply(_spd_corr(z_ref, shrink), lambda w: w.clamp_min(1e-8).log()).mean(0),
                   torch.exp)
    W = _eig_apply(G, lambda w: w.clamp_min(1e-8).pow(-0.5))
    out = []
    for i in range(0, len(z_all), 256):
        C = _spd_corr(z_all[i:i + 256], shrink)
        out.append(_eig_apply(W @ C @ W, lambda w: w.clamp_min(1e-8).log()))
    return torch.cat(out).float()
