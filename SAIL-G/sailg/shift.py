"""Mesure du décalage inter-site (distance de Fréchet sur projections aléatoires).

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import math
import numpy as np
from scipy import linalg as slinalg

# =============================================================================
# 07  DÉCALAGE INTER-SITE (indépendant du modèle, statistiques agrégées)
# =============================================================================
class ShiftMeter:
    """Projette le triangle supérieur des FC dans un espace aléatoire fixe de faible dimension
    et mesure la distance de Fréchet entre sites, normalisée par le bruit d'échantillonnage
    intra-site (split-half). Seules des moyennes/covariances par site sont conservées."""

    def __init__(self, n_rois, dim, seed=0):
        rng = np.random.default_rng(seed)
        self.iu = np.triu_indices(n_rois, 1)
        self.P = rng.normal(0, 1 / math.sqrt(dim), (len(self.iu[0]), dim)).astype(np.float32)
        self.stats = {}

    def feats(self, fc):
        return fc[:, self.iu[0], self.iu[1]] @ self.P

    @staticmethod
    def gauss(f):
        mu = f.mean(0)
        S = np.cov(f, rowvar=False)
        S = 0.5 * S + 0.5 * np.diag(np.diag(S))  # rétrécissement vers la diagonale
        return mu, S

    @staticmethod
    def frechet(m1, S1, m2, S2):
        cs = slinalg.sqrtm(S1 @ S2)
        cs = np.real(cs)
        return float(max(0.0, ((m1 - m2) ** 2).sum() + np.trace(S1 + S2 - 2 * cs)))

    def noise_floor(self, f, rng, reps=3):
        vals = []
        for _ in range(reps):
            p = rng.permutation(len(f))
            h = len(f) // 2
            vals.append(self.frechet(*self.gauss(f[p[:h]]), *self.gauss(f[p[h:]])))
        return float(np.mean(vals)) + 1e-8

    def register(self, site, fc_train):
        self.stats[site] = self.gauss(self.feats(fc_train))

    def shift(self, fc_train, prev_sites, rng):
        """Retourne (delta brut, plancher de bruit intra-site, delta normalisé dans (0,1)).
        Normalisation relative : delta_tilde = delta / (delta + médiane des distances entre sites
        déjà vus) ; 0,5 = décalage typique, > 0,5 = site plus atypique que d'habitude.
        (Une normalisation par le seul bruit intra-site sature vers 1 car les écarts inter-sites
        dépassent largement le bruit d'échantillonnage.)"""
        if not prev_sites:
            return np.nan, np.nan, 0.0
        f = self.feats(fc_train)
        m, S = self.gauss(f)
        delta = float(np.mean([self.frechet(m, S, *self.stats[s]) for s in prev_sites]))
        tau = self.noise_floor(f, rng)
        ref = [self.frechet(*self.stats[a], *self.stats[b])
               for i, a in enumerate(prev_sites) for b in prev_sites[i + 1:]]
        if not ref:   # un seul site précédent : pas de référence ; 0,5 = valeur neutre pour l'entraînement,
            return delta, tau, 0.5   # exclue des analyses décalage/oubli (step >= 2 dans summary et figures)
        dt = delta / (delta + float(np.median(ref)) + 1e-12)
        return delta, tau, dt



def compute_shift(data, splits, order, args, seed):
    """Décalage de chaque site par rapport aux sites précédents (données train uniquement)."""
    sm = ShiftMeter(data["fc"].shape[1], args.shift_dim, seed=0)
    rng_s = np.random.default_rng(seed)
    shift = {}
    for t, s in enumerate(order):
        fc_tr = data["fc"][splits[s]["train"]]
        shift[s] = sm.shift(fc_tr, order[:t], rng_s)
        sm.register(s, fc_tr)
    return shift


# v6 : wd 5e-4 ajouté (valeur courante des GNN cérébraux et des benchmarks CGL) ; Pearson seule
# (l'espace tangent n'a apporté aucun gain sur la validation en v5)
