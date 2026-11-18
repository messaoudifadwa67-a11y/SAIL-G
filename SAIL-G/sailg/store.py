"""Accès aux données sur GPU, harmonisation par site, audit du flux de données, scores.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from .graphs import tangent_features

# =============================================================================
# Utilitaires d'accès aux données sur GPU
# =============================================================================
# Audit du flux de données (actif sur les VRAIES données à chaque exécution) : toute lecture d'un sujet
# hors d'une section d'évaluation déclarée est enregistrée ; après chaque exécution, aucun sujet test
# ou holdout ne doit y figurer, sinon arrêt.
AUDIT = dict(depth=0, seen=set())


def evaluation_section(fn):
    """Sections autorisées à lire le test / le holdout : uniquement pour MESURER (jamais ajuster)."""
    import functools

    @functools.wraps(fn)
    def w(*a, **k):
        AUDIT["depth"] += 1
        try:
            return fn(*a, **k)
        finally:
            AUDIT["depth"] -= 1
    return w


class Store:
    """Accès aux graphes. Avec --input_norm site, chaque connexion est standardisée par site
    (harmonisation de type ComBat simplifiée, sans étiquettes) :
      - site de la séquence : moyenne/écart-type du TRAIN de ce site, appliqués à son train, sa
        validation et son test (statistiques agrégées, conservables sans stocker de sujets) ;
      - site holdout (jamais vu) : --deploy inductive (défaut v6) -> statistiques groupées du TRAIN des
        sites appris (aucune donnée du site évalué) ; --deploy transductive -> statistiques de ses
        propres données non étiquetées (scénario v5).
    Le graphe (adjacence) reste construit sur les FC brutes."""

    def __init__(self, data, A, device, input_norm="site", conn="pearson", shrink=0.1):
        self.fc_z = torch.from_numpy(data["fc"])   # Fisher z (brut, jamais modifié)
        self.fc = self.fc_z                         # représentation courante (pearson ou tangente)
        self.A = torch.from_numpy(A)
        self.y = torch.from_numpy(data["y"]).long()
        self.device = device
        self.input_norm = input_norm
        self.conn, self.shrink = conn, shrink
        self._tcache = {}                           # cache des transformations tangentes par split
        self.stat_id = torch.full((len(self.y),), -1, dtype=torch.long)
        self.hold_mask = torch.zeros(len(self.y), dtype=torch.bool)
        self.pool_id = -1
        self.deploy = "inductive"
        self.audit = AUDIT         # audit du flux de données (sujets lus hors évaluation)
        self.MU, self.SD = None, None

    def set_conn(self, conn):
        self.conn = conn

    def _apply_conn(self, splits, hold_sites):
        """Espace tangent : chaque site a sa référence (son TRAIN ; holdout : ses données non étiquetées).
        Transformation par sujet, sans étiquette ni donnée de test dans la référence."""
        if self.conn == "pearson":
            self.fc = self.fc_z
            return
        key = (self.shrink, self.deploy) + tuple((int(s), int(s in hold_sites), len(sp["train"]), int(np.sum(sp["train"])))
                                     for s, sp in sorted(splits.items()))
        if key not in self._tcache:
            out = self.fc_z.clone()
            seq_tr = np.concatenate([sp["train"] for s, sp in splits.items() if s not in hold_sites])
            for s, sp in splits.items():
                # holdout : ses données non étiquetées (transductif) ou les sites appris (inductif)
                ref = ((sp["all"] if self.deploy == "transductive" else seq_tr)
                       if s in hold_sites else sp["train"])
                idx = torch.as_tensor(sp["all"])
                out[idx] = tangent_features(self.fc_z[idx], self.fc_z[torch.as_tensor(ref)], self.shrink)
            if len(self._tcache) >= 6:              # mémoire : 6 transformations au plus (≈ 120 Mo chacune)
                self._tcache.pop(next(iter(self._tcache)))
            self._tcache[key] = out
        self.fc = self._tcache[key]

    def set_norm(self, splits, hold_sites):
        self._apply_conn(splits, hold_sites)
        if self.input_norm == "none":
            self.MU, self.SD = None, None
            self.stat_id.fill_(-1)
            return
        self.stat_id.fill_(-1)
        self.hold_mask.fill_(False)
        mus, sds = [], []
        # 1) sites de la séquence : statistiques de LEUR train uniquement
        for s, sp in splits.items():
            if s in hold_sites:
                continue
            x = self.fc[torch.as_tensor(sp["train"])]
            mus.append(x.mean(0))
            sds.append(x.std(0) + 1e-6)
            self.stat_id[torch.as_tensor(sp["all"])] = len(mus) - 1
        # 2) train groupé des sites appris : référence d'un site jamais vu en inductif
        seq_tr = np.concatenate([sp["train"] for s, sp in splits.items() if s not in hold_sites])
        x = self.fc[torch.as_tensor(seq_tr)]
        mus.append(x.mean(0))
        sds.append(x.std(0) + 1e-6)
        self.pool_id = len(mus) - 1
        # 3) sites holdout : inductif -> statistiques groupées (rien n'est calculé sur le site) ;
        #    transductif -> statistiques de ses propres données NON étiquetées (scénario déclaré)
        for s in hold_sites:
            if s not in splits:
                continue
            idx = torch.as_tensor(splits[s]["all"])
            self.hold_mask[idx] = True
            if self.deploy == "transductive":
                x = self.fc[idx]
                mus.append(x.mean(0))
                sds.append(x.std(0) + 1e-6)
                self.stat_id[idx] = len(mus) - 1
            else:
                self.stat_id[idx] = self.pool_id
        self.MU, self.SD = torch.stack(mus), torch.stack(sds)

    def set_adjacency(self, A):
        self.A = torch.from_numpy(A) if isinstance(A, np.ndarray) else A

    def stats_for(self, idx):
        """(moyenne, écart-type) utilisés pour ces sujets (même site)."""
        i0 = int(np.asarray(idx).ravel()[0])
        k = int(self.stat_id[i0])
        return (None, None) if k < 0 or self.MU is None else (self.MU[k], self.SD[k])

    def get(self, idx):
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        x = self.fc[idx]
        if self.input_norm == "site" and self.MU is not None:
            k = self.stat_id[idx]
            if (k < 0).any():
                raise RuntimeError("Sujet sans statistiques de normalisation (site hors splits)")
            x = (x - self.MU[k]) / self.SD[k]
        if self.audit is not None and self.audit["depth"] == 0:   # lecture hors évaluation : tracée
            self.audit["seen"].update(idx.tolist())
        return (x.to(self.device), self.A[idx].float().to(self.device), self.y[idx].to(self.device))


def batches(idx, bs, rng, min_size=4):
    idx = np.array(idx)
    rng.shuffle(idx)
    chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if len(chunks) > 1 and len(chunks[-1]) < min_size:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks = chunks[:-1]
    return chunks


@torch.no_grad()
def predict_set(model, store, idx):
    """Prédiction sur un ensemble homogène en site (normalisation par les statistiques de l'ensemble)."""
    model.eval()
    x, a, y = store.get(idx)
    _, _, zn, logits = model(x, a)
    p = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return p, y.cpu().numpy(), zn


def score(p, y):
    if not np.all(np.isfinite(p)):   # modèle divergé : compté comme prédiction au hasard (jamais masqué)
        print(f"[warn] {int((~np.isfinite(p)).sum())} prédictions non finies remplacées par 0.5")
        p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
    ba = balanced_accuracy_score(y, (p >= 0.5).astype(int))
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return ba, auc


def class_weights(y_np, device):
    n = len(y_np)
    w = [n / (2 * max(1, (y_np == c).sum())) for c in (0, 1)]
    return torch.tensor(w, dtype=torch.float32, device=device)
