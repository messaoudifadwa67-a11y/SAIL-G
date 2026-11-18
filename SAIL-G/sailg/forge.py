"""Portage fidèle de FORGE (Chen & Yu, CVPR 2026) sans torch_geometric.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sstats
from .store import Store, batches, evaluation_section
from .explain import roi_saliency
from .methods import freeze
from .training import (
    cl_metrics, deploy_metrics, evaluate_all, final_ece, hold_cols, val_score, with_refit)

# =============================================================================
# 05b  FORGE OFFICIEL (Chen & Yu, CVPR 2026) — portage fidèle du code des auteurs
# =============================================================================
# Source : dépôts officiels FORGE (forge.py, replay.py, model.py, data.py) et FCM-VAE (fcmvae.py,
# train.py, main.py), transmis par l'encadreur. Portage SANS torch_geometric (couches GCN denses
# mathématiquement identiques à GCNConv avec poids d'arêtes et boucles propres), mêmes
# hyperparamètres que la classe Cfg des auteurs, même générateur (FCM-VAE : encodeur graph-transformer,
# décodeur de Poisson de bas rang à porte d'adjacence), même mémoire (bandits de Thompson contextuels
# par site et par échantillon, sélection « farthest-first », distillation des logits et des plongements).
# Seules différences, imposées par NOTRE protocole (identiques pour toutes les méthodes) :
#   * évaluation sur nos ensembles TEST et sur les sites holdout (les auteurs rapportent la validation
#     qui sert aussi à l'early stopping) ;
#   * le FCM-VAE de chaque site est entraîné sur le TRAIN de ce site uniquement (80/20 interne pour son
#     propre early stopping), jamais sur la validation ou le test ;
#   * le générateur d'un site n'existe qu'après l'apprentissage de ce site (pas de chargement anticipé).
# Variante FORGE-off (fidèle) : le contexte du bandit par site utilise l'exactitude sur la VALIDATION
# RÉELLE des anciens sites, comme dans le code des auteurs (donc accès à des données réelles anciennes).
# Variante FORGE-off-strict : ce contexte est calculé sur la banque de dev SYNTHÉTIQUE de chaque site
# (aucune donnée réelle ancienne), pour une comparaison à contrainte égale avec SAIL-G.
FORGE_CFG = dict(LR=1e-3, WEIGHT_DECAY=2e-4, EPOCHS_PER_TASK=200, WARMUP_EPOCHS=20, PATIENCE_ON_ACC=80,
                 GRAD_CLIP=1.0, BATCH_SIZE=32, HIDDEN=128, EMBED=128, LAYERS=4, DROPOUT=0.30,
                 ALPHA=0.10, BETA=0.40, GAMMA_G=0.30, REPLAY_MB_SIZE=64,
                 HOSP_CTX_DIM=2, HOSP_LAMBDA=10.0, HOSP_SIGMA=0.10, HOSP_GAMMA_FORGET=0.98,
                 HOSP_SOFTMAX_TEMP=0.30, HOSP_SOFTMAX_FLOOR=0.05, SAMP_LAMBDA=5.0, SAMP_SIGMA=0.15,
                 SAMP_GAMMA_FORGET=0.98, PROTOTYPE_EMA_ALPHA=0.20, MAHAL_JITTER=1e-4,
                 TOT_SYNTH_CAPACITY=256, MIN_PER_HOSPITAL=32, MAX_PER_HOSPITAL=128, PROXY_DEV_PER_H=16,
                 BANDIT_REFRESH_EVERY=80, REWARD_TEMP=0.05, ADJ_THRESHOLD=0.4)
FCMVAE_CFG = dict(latent_dim=116, K=16, enc_d_model=256, enc_heads=4, enc_layers=2, enc_k_pe=16, enc_d_ff=512,
                  enc_dropout=0.1, enc_out_dim=256, batch_size=8, lr=1e-3, weight_decay=0.0, beta_kl=2.0,
                  epochs=100, train_ratio=0.8, temperature=1.0)


# ---------- représentation FORGE d'un sujet : r = tanh(z) ; caractéristiques = lignes de FC
def brainib_adjacency(r):
    """Adjacence des données réelles utilisées par FORGE (BrainIB, Zheng et al. 2024) : binaire, 20 % des
    |r| les plus forts de chaque sujet. FORGE la seuille ensuite à 0,4 (arêtes de poids 1 conservées)."""
    n = r.shape[-1]
    iu = torch.triu_indices(n, n, 1, device=r.device)
    thr = torch.quantile(r.abs()[:, iu[0], iu[1]], 0.8, dim=1).view(-1, 1, 1)
    eye = torch.eye(n, device=r.device, dtype=r.dtype)
    return (r.abs() >= thr).to(r.dtype) * (1 - eye)


def forge_graph_from_r(r, synthetic=False):
    """r : (B, N, N) corrélations. Renvoie (X, W) comme data.py de FORGE : caractéristiques = lignes de
    FC normalisées par graphe ; arêtes = adjacence >= 0,4 avec ses poids. Sujets réels : adjacence
    BrainIB binaire (top 20 % |r|) ; graphes synthétiques du FCM-VAE : FC synthétique seuillée à 0,4."""
    r = 0.5 * (r + r.transpose(-1, -2))
    n = r.shape[-1]
    eye = torch.eye(n, device=r.device, dtype=r.dtype)
    r = r * (1 - eye)
    mu = r.mean(1, keepdim=True)
    sd = r.std(1, keepdim=True)
    sd = torch.where(sd == 0, torch.ones_like(sd), sd)
    X = (r - mu) / sd
    A = r if synthetic else brainib_adjacency(r)
    W = torch.where(A >= FORGE_CFG["ADJ_THRESHOLD"], A, torch.zeros_like(A))
    return X, W


def forge_adjacency_np(fc_z):
    """Adjacence pondérée FORGE (r >= 0,4) pour tous les sujets (Store dédié)."""
    out = np.zeros(fc_z.shape, dtype=np.float32)
    for i in range(0, len(fc_z), 256):
        r = np.tanh(fc_z[i:i + 256].astype(np.float32))
        r = 0.5 * (r + r.transpose(0, 2, 1))
        idx = np.arange(r.shape[-1])
        r[:, idx, idx] = 0
        out[i:i + 256] = np.where(r >= FORGE_CFG["ADJ_THRESHOLD"], r, 0)
    return out


class DenseGCNConv(nn.Module):
    """Équivalent dense de torch_geometric GCNConv(normalize=True, add_self_loops=True) avec poids."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_out))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, w):
        n = w.shape[-1]
        a = w + torch.eye(n, device=w.device, dtype=w.dtype)
        d = a.sum(-1).clamp(min=1e-12).pow(-0.5)
        a = d.unsqueeze(-1) * a * d.unsqueeze(-2)
        return a @ self.lin(x) + self.bias


class ForgeNet(nn.Module):
    """GCNForCL des auteurs : 4 couches GCN + BatchNorm + ReLU + dropout, readout mean+max, MLP.
    Interface compatible avec notre évaluation : forward(z_fc, w) -> (h, None, g, logits)."""

    def __init__(self, n=116, hidden=128, embed=128, layers=4, dropout=0.3):
        super().__init__()
        dims = [n] + [hidden] * (layers - 1) + [embed]
        self.convs = nn.ModuleList([DenseGCNConv(dims[i], dims[i + 1]) for i in range(layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(dims[i + 1]) for i in range(layers)])
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2 * embed, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden // 2, hidden // 4), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden // 4, 2))
        self.latent_mode = "inductive"
        self.pool_dim = 2 * embed

    def _bn(self, bn, x):
        b, n, f = x.shape
        flat = x.reshape(b * n, f)
        if not self.training and self.latent_mode == "transductive" and b * n > 1:
            flat = F.batch_norm(flat, None, None, bn.weight, bn.bias, True, 0.0, bn.eps)
        else:
            flat = bn(flat)
        return flat.reshape(b, n, f)

    def forward_graph(self, X, W):
        h = X
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h = F.relu(self._bn(bn, conv(h, W)))
            if i < len(self.convs) - 1:
                h = F.dropout(h, self.dropout, self.training)
        g = torch.cat([h.mean(1), h.max(1).values], -1)
        return self.head(g), g, h

    def forward(self, z_fc, w=None):
        X, W = forge_graph_from_r(torch.tanh(z_fc))
        logits, g, h = self.forward_graph(X, W)
        return h, None, g, logits


# ---------- FCM-VAE (fcmvae.py des auteurs, à l'identique)
def _sym(a):
    return 0.5 * (a + a.transpose(-1, -2))


def _norm_adj_per_sample(a, eps=1e-6):
    a = _sym(a)
    a_min = a.amin(dim=(1, 2), keepdim=True)
    a_max = a.amax(dim=(1, 2), keepdim=True)
    a_norm = (a - a_min) / (a_max - a_min + eps)
    eye = torch.eye(a.shape[-1], device=a.device).unsqueeze(0).expand_as(a_norm)
    return a_norm * (1.0 - eye) + eye


def _lap_pe(a, k_pe=16, eps=1e-6):
    b, n, _ = a.shape
    deg = a.sum(dim=-1) + eps
    d = torch.diag_embed(torch.pow(deg, -0.5).nan_to_num(0.0, 0.0, 0.0))
    eye = torch.eye(n, device=a.device, dtype=a.dtype).unsqueeze(0).expand(b, n, n)
    lap = _sym(eye - d @ a @ d)
    _, evecs = torch.linalg.eigh(lap)
    k = min(k_pe, n - 1)
    p = evecs[:, :, 1:1 + k]
    col_sum = p.sum(dim=1, keepdim=True)
    sign = torch.sign(torch.where(col_sum.abs() < 1e-9, torch.ones_like(col_sum), col_sum))
    return p * sign


class _MHABias(nn.Module):
    def __init__(self, d_model, n_heads, k_pe, dropout=0.1):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.gamma_adj = nn.Parameter(torch.zeros(n_heads))
        self.gamma_pe = nn.Parameter(torch.zeros(n_heads))
        self.pe_weight = nn.Parameter(torch.empty(n_heads, k_pe, self.d_head))
        nn.init.xavier_uniform_(self.pe_weight)

    def forward(self, x, a_bias, p):
        b, n, _ = x.shape
        h, dh = self.n_heads, self.d_head
        q = self.q(x).view(b, n, h, dh).transpose(1, 2)
        k = self.k(x).view(b, n, h, dh).transpose(1, 2)
        v = self.v(x).view(b, n, h, dh).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / math.sqrt(dh)
        s = s + self.gamma_adj.view(1, h, 1, 1) * a_bias.unsqueeze(1)
        pp = torch.einsum("bnk,hkd->bhnd", p, self.pe_weight[:, :p.shape[-1], :])
        s = s + self.gamma_pe.view(1, h, 1, 1) * (pp @ pp.transpose(-2, -1) / math.sqrt(dh))
        out = self.drop(torch.softmax(s, -1)) @ v
        return self.o(out.transpose(1, 2).contiguous().view(b, n, h * dh))


class _GTLayer(nn.Module):
    def __init__(self, d_model, n_heads, k_pe, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = _MHABias(d_model, n_heads, k_pe, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x, a_bias, p):
        h = x + self.attn(self.ln1(x), a_bias, p)
        return h + self.ffn(self.ln2(h))


class FCMVAE(nn.Module):
    """VAEGraphGate des auteurs (encodeur graph-transformer, décodeur de Poisson de bas rang, porte
    d'adjacence, prédicteur d'étiquette sur le latent, échantillonnage conditionnel à l'étiquette)."""

    def __init__(self, n=116, c=FCMVAE_CFG, gate_eps=1e-2, gate_scale_init=8.0):
        super().__init__()
        self.n, self.latent, self.k_pe = n, c["latent_dim"], c["enc_k_pe"]
        d = c["enc_d_model"]
        self.inp = nn.Linear(n + self.k_pe + 1, d)
        self.layers = nn.ModuleList([_GTLayer(d, c["enc_heads"], self.k_pe, c["enc_d_ff"], c["enc_dropout"])
                                     for _ in range(c["enc_layers"])])
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c["enc_out_dim"]), nn.ELU())
        self.fc21 = nn.Linear(c["enc_out_dim"], self.latent)
        self.fc22 = nn.Linear(c["enc_out_dim"], self.latent)
        self.fcS = nn.Linear(self.latent, n * c["K"])
        self.K = c["K"]
        self.Wk = nn.Parameter(0.05 * torch.randn(c["K"]))
        self.edge_bias = nn.Parameter(torch.zeros(n, n))
        self.fcy1 = nn.Linear(self.latent, 1)
        self.log_sigma_y = nn.Parameter(torch.tensor(math.log(0.25)))
        self.gate_scale = nn.Parameter(torch.tensor(float(gate_scale_init)))
        self.register_buffer("gate_logit_eps", torch.tensor(float(math.log(gate_eps / (1 - gate_eps)))))
        self.register_buffer("cond_adj", torch.stack([torch.eye(n), torch.eye(n)]))
        self.register_buffer("label_probs", torch.full((2,), 0.5))
        self.register_buffer("fisher_mu", torch.tensor(0.0))
        self.register_buffer("fisher_sigma", torch.tensor(1.0))

    def encode(self, fc, a):
        a_norm = _norm_adj_per_sample(a)
        eye = torch.eye(self.n, device=a.device).unsqueeze(0)
        a_bias = torch.clamp(a_norm + eye, 0, 1)
        p = _lap_pe(a_norm, self.k_pe)
        if p.shape[-1] < self.k_pe:
            p = F.pad(p, (0, self.k_pe - p.shape[-1]))
        x = self.inp(torch.cat([fc, p, a_norm.sum(-1, keepdim=True)], -1))
        for layer in self.layers:
            x = layer(x, a_bias, p)
        h = self.readout(x.mean(1))
        return self.fc21(h), self.fc22(h)

    def decode(self, z, a):
        b = z.shape[0]
        s = F.normalize(self.fcS(z).view(b, self.n, self.K), dim=-1)
        lr = _sym(self.edge_bias.unsqueeze(0) + torch.einsum("bnk,k,bmk->bnm", s, self.Wk, s))
        gate = torch.sigmoid(self.gate_scale * _norm_adj_per_sample(torch.clamp(a, min=0)) + self.gate_logit_eps)
        return torch.clamp(_sym(lr + torch.log(torch.clamp(gate, min=1e-8))), -10, 10)

    def loss(self, fc, a, y, beta):
        mu, lv = self.encode(fc, a)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        log_rate = self.decode(z, a)
        zt = torch.atanh(torch.clamp(fc, -1 + 1e-4, 1 - 1e-4))
        target = torch.exp(torch.clamp((zt - self.fisher_mu) / torch.clamp(self.fisher_sigma, min=1e-6), -8, 8))
        rec = F.poisson_nll_loss(log_rate, target, log_input=True, full=False, reduction="none")
        off = ~torch.eye(self.n, dtype=torch.bool, device=fc.device)
        rec = rec[:, off].mean()
        ls = torch.clamp(self.log_sigma_y, math.log(1e-4), math.log(10.0))
        y_hat = self.fcy1(mu).view(-1)
        y_nll = 0.5 * (((y - y_hat) ** 2) / torch.exp(2 * ls) + 2 * ls + math.log(2 * math.pi)).mean()
        kld = 0.5 * (-lv + lv.exp() + mu ** 2 - 1.0).sum(1).mean()
        return rec + y_nll + beta * kld

    @torch.no_grad()
    def sample(self, labels):
        dev = self.fcy1.weight.device
        labels = labels.to(dev).float().view(-1)
        w, b = self.fcy1.weight.view(-1), self.fcy1.bias.view(())
        s2 = torch.exp(2 * torch.clamp(self.log_sigma_y, math.log(1e-4), math.log(10.0)))
        eye = torch.eye(self.latent, device=dev)
        cov = torch.linalg.inv(eye + torch.outer(w, w) / s2)
        mean = (labels - b).unsqueeze(1) * (cov @ (w / s2)).unsqueeze(0)
        L = torch.linalg.cholesky(_sym(cov) + 1e-6 * eye)
        z = mean + torch.randn(len(labels), self.latent, device=dev) @ L.T
        a = self.cond_adj[labels.round().long().clamp(0, 1)]
        zz = self.decode(z, a) * torch.clamp(self.fisher_sigma, min=1e-6) + self.fisher_mu
        fc = _sym(torch.tanh(zz))
        return fc * (1 - torch.eye(self.n, device=dev).unsqueeze(0))


def train_fcmvae(fc_r, adj, y, seed, device, epochs=0):
    """main.py des auteurs : statistiques de Fisher sur le train, 80/20 interne, early stopping sur la
    perte de validation, statistiques conditionnelles, export de len(train) échantillons conditionnels."""
    c = FCMVAE_CFG
    g = torch.Generator().manual_seed(seed)
    n = len(y)
    perm = torch.randperm(n, generator=g).numpy()
    n_tr = min(max(1, int(c["train_ratio"] * n)), n - 1) if n > 1 else 1
    tr, va = perm[:n_tr], perm[n_tr:] if n > 1 else perm
    torch.manual_seed(seed)
    vae = FCMVAE(fc_r.shape[1]).to(device)
    off = ~np.eye(fc_r.shape[1], dtype=bool)
    zz = np.arctanh(np.clip(fc_r[tr], -1 + 1e-4, 1 - 1e-4))[:, off]
    vae.fisher_mu.fill_(float(zz.mean()))
    vae.fisher_sigma.fill_(float(max(zz.std(), 1e-6)))
    X = torch.from_numpy(fc_r).float()
    A = torch.from_numpy(adj).float()
    Y = torch.from_numpy(y.astype(np.float32))
    opt = torch.optim.Adam(vae.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    best, best_state = float("inf"), None
    for ep in range(epochs or c["epochs"]):
        vae.train()
        order = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(order), c["batch_size"]):
            bi = order[i:i + c["batch_size"]]
            loss = vae.loss(X[bi].to(device), A[bi].to(device), Y[bi].to(device), c["beta_kl"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        vae.eval()
        with torch.no_grad():
            vl = float(np.mean([float(vae.loss(X[va[i:i + 64]].to(device), A[va[i:i + 64]].to(device),
                                                Y[va[i:i + 64]].to(device), c["beta_kl"]))
                                for i in range(0, len(va), 64)]))
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in vae.state_dict().items()}
    if best_state is not None:
        vae.load_state_dict(best_state)
    a_tr = torch.clamp(_sym(A[tr]), min=0)
    yt = Y[tr].round().long()
    vae.cond_adj = torch.stack([_sym(a_tr[yt == k].mean(0)) if (yt == k).any() else torch.eye(fc_r.shape[1])
                                for k in (0, 1)]).to(device)
    counts = torch.tensor([(yt == 0).sum(), (yt == 1).sum()], dtype=torch.float32)
    vae.label_probs = (counts / counts.sum().clamp_min(1)).to(device)
    torch.manual_seed(seed)
    labels = vae.label_probs.cpu().multinomial(len(tr), replacement=True).float()
    fc_syn = vae.sample(labels).cpu()
    return fc_syn, labels.long()


# ---------- bandits et mémoire (replay.py des auteurs)
def _mvn(mu, cov, jitter=1e-8):
    I = torch.eye(mu.numel(), dtype=cov.dtype)
    cov = 0.5 * (cov + cov.T)
    for _ in range(6):
        try:
            return mu + torch.linalg.cholesky(cov + jitter * I) @ torch.randn_like(mu)
        except Exception:
            jitter *= 10
    ev, evec = torch.linalg.eigh(cov)
    return mu + evec @ torch.diag(torch.sqrt(ev.clamp(min=1e-10))) @ torch.randn_like(mu)


class _LinTS:
    def __init__(self, d, lam, sigma, gamma):
        self.d, self.lam, self.sigma, self.gamma = d, lam, sigma, gamma
        self.A, self.b = {}, {}

    def ensure(self, k):
        if k not in self.A:
            self.A[k] = torch.eye(self.d, dtype=torch.double) * self.lam
            self.b[k] = torch.zeros(self.d, dtype=torch.double)

    def post(self, k):
        self.ensure(k)
        Ainv = torch.linalg.inv(0.5 * (self.A[k] + self.A[k].T) + 1e-8 * torch.eye(self.d, dtype=torch.double))
        return Ainv @ self.b[k], self.sigma ** 2 * Ainv

    def score(self, k, x):
        mu, cov = self.post(k)
        return float(_mvn(mu, cov) @ x.double().view(-1))

    def update(self, k, X, r):
        self.ensure(k)
        X = X.double().view(-1, self.d)
        r = float(np.clip(r, 0, 1))
        self.A[k] = self.gamma * self.A[k] + (1 - self.gamma) * X.T @ X
        self.b[k] = self.gamma * self.b[k] + (1 - self.gamma) * X.sum(0) * (r / len(X))


def _softmax_weights(scores, temp, floor):
    hs = list(scores)
    s = torch.tensor([scores[h] for h in hs], dtype=torch.double)
    if s.numel() <= 1 or float(s.std(unbiased=False)) < 1e-12:
        w = torch.ones_like(s) / len(hs)
    else:
        w = torch.softmax(((s - s.mean()) / (s.std(unbiased=False) + 1e-8)) / max(1e-6, temp), 0)
    w = w * (1 - floor * len(hs)) + floor
    w = w / w.sum()
    return {h: float(w[i]) for i, h in enumerate(hs)}


def _allocate(weights, tot, lo_per, hi_per, sizes):
    hs = list(weights)
    w = np.array([weights[h] for h in hs])
    w = w / (w.sum() + 1e-8)
    caps = np.floor(w * tot).astype(int)
    hi = [min(hi_per, sizes[h]) for h in hs]
    lo = [min(lo_per, sizes[h]) for h in hs]
    caps = np.array([max(lo[i], min(int(caps[i]), hi[i])) for i in range(len(hs))])
    diff = int(tot - caps.sum())
    for i in (np.argsort(-w) if diff > 0 else np.argsort(w)):
        if diff == 0:
            break
        if diff > 0:
            add = min(max(0, hi[i] - caps[i]), diff)
            caps[i] += add
            diff -= add
        else:
            sub = min(max(0, caps[i] - lo[i]), -diff)
            caps[i] -= sub
            diff += sub
    return {h: int(caps[i]) for i, h in enumerate(hs)}


def _farthest_first(G, k):
    if k <= 0 or len(G) == 0:
        return []
    k = min(k, len(G))
    sel = [0]
    dmin = torch.cdist(G, G[0:1]).squeeze(1)
    while len(sel) < k:
        j = int(torch.argmax(dmin))
        sel.append(j)
        dmin = torch.minimum(dmin, torch.cdist(G, G[j:j + 1]).squeeze(1))
    return sel


class ForgeOfficial:
    """Boucle d'apprentissage continu de forge.py (train_one_hospital_CTXT + _refresh_replay_memory)."""

    def __init__(self, args, strict=False, seed=0, oracle=False):
        self.c, self.args, self.strict, self.seed = FORGE_CFG, args, strict, seed
        # oracle : la « mémoire générative » est remplacée par les sujets RÉELS du train (contrôle de
        # diagnostic, non privé) : isole l'apport du FCM-VAE de celui de la machinerie de replay
        self.oracle = oracle
        self.synth = {}          # site -> (fc_r synthétiques (cpu), étiquettes)
        self.proxy, self.cand = {}, {}
        self.teachers = {}
        self.tcache = {}         # (site, idx) -> (logits_T, g_T)
        self.mem = {}            # site -> liste d'indices synthétiques retenus
        self.wts = {}
        self.best_so_far = {}
        self.last_ce = {}
        self.hts = _LinTS(2, self.c["HOSP_LAMBDA"], self.c["HOSP_SIGMA"], self.c["HOSP_GAMMA_FORGET"])
        self.sts = _LinTS(2, self.c["SAMP_LAMBDA"], self.c["SAMP_SIGMA"], self.c["SAMP_GAMMA_FORGET"])
        self.protos = {}
        self.rng = np.random.RandomState(seed)
        self.stores_real_data = (not strict) or oracle
        self.gen_diag = []

    # ----- génération (FCM-VAE entraîné sur le TRAIN du site)
    def fit_generator(self, site, ctx):
        tr = ctx["splits"][site]["train"]
        r = np.tanh(ctx["data"]["fc"][tr].astype(np.float32))
        idx = np.arange(r.shape[-1])
        r[:, idx, idx] = 0
        adj = brainib_adjacency(torch.from_numpy(r)).numpy().astype(np.float32)   # prior du FCM-VAE
        if self.oracle:
            fc_syn, lab = torch.from_numpy(r.astype(np.float32)), torch.from_numpy(ctx["data"]["y"][tr]).long()
        else:
            fc_syn, lab = train_fcmvae(r, adj, ctx["data"]["y"][tr], 1000 * self.seed + int(site), self.args.device,
                                       epochs=self.args.forge_vae_epochs)
        self.synth[site] = (fc_syn, lab)
        off = ~np.eye(r.shape[-1], dtype=bool)
        fs = fc_syn.numpy()[:, off]
        # diagnostic du générateur : FC synthétique vs réelle (moyenne de r, part des arêtes r >= 0,4)
        self.gen_diag.append((float(fs.mean()), float(r[:, off].mean()), float((fs >= self.c["ADJ_THRESHOLD"]).mean()),
                              float((r[:, off] >= self.c["ADJ_THRESHOLD"]).mean())))
        order = np.arange(len(lab))
        np.random.RandomState(self.seed + 17 + int(site)).shuffle(order)
        k = min(self.c["PROXY_DEV_PER_H"], len(order))
        self.proxy[site] = order[:k]
        self.cand[site] = order[k:] if len(order) > k else order

    def _graph(self, site, idx, dev):
        fc, lab = self.synth[site]
        X, W = forge_graph_from_r(fc[idx].to(dev), synthetic=not self.oracle)
        return X, W, lab[idx].to(dev)

    @torch.no_grad()
    def _logits_g(self, model, site, idx, dev):
        model.eval()
        L, G = [], []
        for i in range(0, len(idx), 256):
            X, W, _ = self._graph(site, idx[i:i + 256], dev)
            lg, g, _ = model.forward_graph(X, W)
            L.append(lg.cpu())
            G.append(g.cpu())
        return torch.cat(L), torch.cat(G)

    @torch.no_grad()
    def _acc_ctx(self, model, site, ctx, dev):
        """Contexte du bandit par site. Fidèle : exactitude sur la validation RÉELLE du site (code des
        auteurs). Strict : exactitude sur la banque de dev synthétique du site."""
        if self.strict:
            lg, _ = self._logits_g(model, site, self.proxy[site], dev)
            return float((lg.argmax(1) == self.synth[site][1][self.proxy[site]]).float().mean())
        model.eval()
        x, a, y = ctx["store"].get(ctx["splits"][site]["val"])
        return float((model(x, a)[3].argmax(1) == y).float().mean())

    @torch.no_grad()
    def _proxy_ce(self, model, site, dev):
        X, W, y = self._graph(site, self.proxy[site], dev)
        model.eval()
        return float(F.cross_entropy(model.forward_graph(X, W)[0], y))

    def refresh(self, model, active, ctx):
        dev = self.args.device
        active = [h for h in active if h in self.teachers and len(self.cand.get(h, [])) > 0]
        self.mem, self.wts = {}, {}
        if not active:
            return
        acc = {h: self._acc_ctx(model, h, ctx, dev) for h in active}
        hctx = {}
        for h in active:
            bs = self.best_so_far.get(h, 0.0) or acc[h]
            hctx[h] = torch.tensor([acc[h], max(0.0, bs - acc[h])], dtype=torch.double)
        scores = {h: self.hts.score(h, hctx[h]) for h in active}
        w = _softmax_weights(scores, self.c["HOSP_SOFTMAX_TEMP"], self.c["HOSP_SOFTMAX_FLOOR"])
        caps = _allocate(w, self.c["TOT_SYNTH_CAPACITY"], self.c["MIN_PER_HOSPITAL"], self.c["MAX_PER_HOSPITAL"],
                         {h: len(self.cand[h]) for h in active})
        self.wts = w
        for h in active:
            cand = self.cand[h]
            lg, G = self._logits_g(model, h, cand, dev)
            yv = self.synth[h][1][cand]
            # prototypes (EMA) par classe dans l'espace des plongements, distance de Mahalanobis
            for cls in (0, 1):
                m = yv == cls
                if m.sum() == 0:
                    continue
                Gc = G[m].double()
                mu = Gc.mean(0)
                cov = (Gc - mu).T @ (Gc - mu) / max(1, len(Gc) - 1) if len(Gc) > 1 else torch.eye(G.shape[1]).double() * 1e-4
                key = (h, cls)
                if key in self.protos:
                    a_ = self.c["PROTOTYPE_EMA_ALPHA"]
                    mu = (1 - a_) * self.protos[key][0] + a_ * mu
                    cov = (1 - a_) * self.protos[key][1] + a_ * cov
                cov = 0.5 * (cov + cov.T) + self.c["MAHAL_JITTER"] * torch.eye(cov.shape[0]).double()
                self.protos[key] = (mu, cov, torch.linalg.pinv(cov))
            p = torch.softmax(lg, 1)
            top2 = torch.topk(p, 2, 1).values
            margin = (top2[:, 0] - top2[:, 1]).clamp(0, 1)
            close = torch.full((len(cand),), 0.5, dtype=torch.double)
            for cls in (0, 1):
                m = yv == cls
                if (h, cls) in self.protos and m.any():
                    mu, _, Sinv = self.protos[(h, cls)]
                    dlt = G[m].double() - mu
                    dm = torch.sqrt((dlt @ Sinv * dlt).sum(1).clamp(min=0) + 1e-12)
                    close[m] = (1 - torch.tanh(dm)).clamp(0, 1)
            phi = torch.stack([margin.double(), close], 1)
            mu_s, cov_s = self.sts.post(h)
            theta = _mvn(mu_s, cov_s)
            sc = phi @ theta
            ranked = torch.argsort(sc, descending=True)[: max(3 * caps[h], caps[h])]
            sel = ranked[_farthest_first(G[ranked].float(), caps[h])] if len(ranked) else ranked
            sel_idx = cand[sel.numpy()]
            # sorties de l'enseignant figé du site (mises en cache)
            miss = [int(i) for i in sel_idx if (h, int(i)) not in self.tcache]
            if miss:
                t = self.teachers[h].to(dev)
                ltT, gT = self._logits_g(t, h, np.array(miss), dev)
                for j, i in enumerate(miss):
                    self.tcache[(h, i)] = (ltT[j], gT[j])
            self.mem[h] = sel_idx
            new_ce = self._proxy_ce(model, h, dev)
            prev = self.last_ce.get(h)
            self.last_ce[h] = new_ce
            reward = 0.5 if prev is None else float(torch.sigmoid(torch.tensor((prev - new_ce) / self.c["REWARD_TEMP"])))
            self.hts.update(h, hctx[h], reward)
            if len(sel):
                self.sts.update(h, phi[sel], reward)
        tot = sum(len(v) for v in self.mem.values())
        if tot > self.c["TOT_SYNTH_CAPACITY"]:
            for h in self.mem:
                keep = int(np.floor(len(self.mem[h]) / tot * self.c["TOT_SYNTH_CAPACITY"]))
                self.mem[h] = self.mem[h][self.rng.choice(len(self.mem[h]), keep, replace=False)]

    def replay_loss(self, model, dev):
        hs = sorted(h for h, v in self.mem.items() if len(v))
        if not hs:
            return None
        w = np.array([max(1e-6, self.wts.get(h, 1.0)) for h in hs])
        alloc = np.random.multinomial(self.c["REPLAY_MB_SIZE"], w / w.sum())
        Xs, Ws, ys, lT, gT = [], [], [], [], []
        for h, k in zip(hs, alloc):
            if k <= 0:
                continue
            pool = self.mem[h]
            pick = pool[np.random.choice(len(pool), k, replace=len(pool) < k)]
            X, W, y = self._graph(h, pick, dev)
            Xs.append(X)
            Ws.append(W)
            ys.append(y)
            lT += [self.tcache[(h, int(i))][0] for i in pick]
            gT += [self.tcache[(h, int(i))][1] for i in pick]
        if not Xs:
            return None
        lg, g, _ = model.forward_graph(torch.cat(Xs), torch.cat(Ws))
        c = self.c
        return (c["ALPHA"] * F.cross_entropy(lg, torch.cat(ys)) + c["BETA"] * F.mse_loss(lg, torch.stack(lT).to(dev))
                + c["GAMMA_G"] * F.mse_loss(g, torch.stack(gT).to(dev)))

    def memory_bytes(self):
        """Ce que FORGE conserve entre les sites : les ensembles synthétiques complets de chaque site
        (candidats + dev) et les sorties d'enseignant mises en cache (le VAE est jeté après export)."""
        b = sum(fc.numel() * 4 + lab.numel() * 8 for fc, lab in self.synth.values())
        return b + len(self.tcache) * (2 + 2 * self.c["EMBED"]) * 4


def _forge_train_site(model, fo, site, previous, ctx, fixed_epochs=None):
    c, dev = FORGE_CFG, ctx["args"].device
    store, splits = ctx["store"], ctx["splits"]
    tr, va = splits[site]["train"], splits[site]["val"]
    opt = torch.optim.Adam(model.parameters(), lr=c["LR"], weight_decay=c["WEIGHT_DECAY"])
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_acc, wait, best_ep = -1.0, 0, 0
    rng = ctx["rng"]
    n_ep = int(fixed_epochs) if fixed_epochs else (ctx["args"].forge_task_epochs or c["EPOCHS_PER_TASK"])
    warm = min(c["WARMUP_EPOCHS"], n_ep)
    for ep in range(1, n_ep + 1):
        model.train()
        for bi in batches(tr, c["BATCH_SIZE"], rng, min_size=2):
            x, a, y = store.get(bi)
            loss = F.cross_entropy(model(x, a)[3], y)
            rl = fo.replay_loss(model, dev) if previous else None
            if rl is not None:
                loss = loss + rl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["GRAD_CLIP"])
            opt.step()
        if fixed_epochs:
            best_ep = ep
        else:
            model.eval()
            with torch.no_grad():
                x, a, y = store.get(va)
                acc = float((model(x, a)[3].argmax(1) == y).float().mean())
            if acc > best_acc:
                best_acc, best_ep, wait = acc, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
        if previous and c["BANDIT_REFRESH_EVERY"] > 0 and ep % c["BANDIT_REFRESH_EVERY"] == 0:
            fo.refresh(model, previous, ctx)
        if not fixed_epochs and ep >= warm and wait >= c["PATIENCE_ON_ACC"]:
            break
    if not fixed_epochs:
        model.load_state_dict(best_state)
    return best_ep


_FORGE_STORES = {}


def _forge_store(ctx):
    """Store dédié à FORGE : entrées = z de Fisher brutes (FORGE fait sa propre normalisation par graphe),
    adjacence pondérée r >= 0,4. Partagé avec l'audit de fuite global."""
    key = id(ctx["data"]["fc"])
    if key not in _FORGE_STORES:
        # l'adjacence du Store n'est pas utilisée par ForgeNet (graphe r >= 0,4 recalculé par sujet)
        st = Store(ctx["data"], ctx["store"].A.numpy(), ctx["store"].device, input_norm="none")
        _FORGE_STORES[key] = st
    st = _FORGE_STORES[key]
    st.deploy = ctx["store"].deploy
    return st


def _forge_core(method_name, order, hold, splits, ctx, args, shift, n_models=1, fixed=None):
    strict = method_name.endswith("strict")
    oracle = method_name.endswith("oracle")
    nomem = method_name.endswith("-FT")       # contrôle : même réseau et même entraînement, sans mémoire
    store = _forge_store(ctx)
    store.set_norm(splits, hold)
    fctx = dict(ctx, store=store, args=args, splits=splits)
    n_rois = ctx["data"]["fc"].shape[1]
    models, fos = [], []
    for k in range(n_models):
        torch.manual_seed(1000 * ctx.get("seed", 0) + k)
        m = ForgeNet(n_rois, FORGE_CFG["HIDDEN"], FORGE_CFG["EMBED"], FORGE_CFG["LAYERS"], FORGE_CFG["DROPOUT"]).to(args.device)
        m.latent_mode = store.deploy
        models.append(m)
        fos.append(ForgeOfficial(args, strict=strict, seed=1000 * ctx.get("seed", 0) + k, oracle=oracle))
    T = len(order)
    R, RA, RC = np.full((T, T), np.nan), np.full((T, T), np.nan), np.full((T, T), np.nan)
    H = np.full((T, max(1, len(hold))), np.nan)
    steps, eps, exp_rho, exp_jac, sal0 = [], [], [], [], None
    b0 = evaluate_all(models, store, splits, order, [])[0]
    for t, s in enumerate(order):
        previous = list(order[:t])
        for model, fo in zip(models, fos):
            if nomem:
                ep = _forge_train_site(model, fo, s, [], fctx, None if fixed is None else fixed[t])
                continue
            if previous:
                fo.refresh(model, previous, fctx)
            ep = _forge_train_site(model, fo, s, previous, fctx, None if fixed is None else fixed[t])
            fo.fit_generator(s, fctx)
            model.eval()
            for j in order[:t + 1]:            # meilleure exactitude passée (contexte du bandit)
                fo.best_so_far[j] = max(fo.best_so_far.get(j, 0.0), fo._acc_ctx(model, j, fctx, args.device))
            fo.teachers[s] = freeze(model).cpu()
            fo.refresh(model, list(order[:t + 1]), fctx)
        eps.append(ep)
        R[t], RA[t], hb, ha, RC[t] = evaluate_all(models, store, splits, order, hold)
        if len(hold):
            H[t] = hb
        sal = evaluation_section(roi_saliency)(models[0], store, splits[order[0]]["test"])
        if sal0 is None:
            sal0 = sal
        else:
            exp_rho.append(sstats.spearmanr(sal0, sal).correlation)
            top0, top = set(np.argsort(sal0)[-10:]), set(np.argsort(sal)[-10:])
            exp_jac.append(len(top0 & top) / len(top0 | top))
        old_drop = float(np.mean(R[t - 1, :t] - R[t, :t])) if t > 0 else np.nan
        steps.append(dict(step=t, site=s, mem_bytes=fos[0].memory_bytes(), delta=shift[s][0], tau=shift[s][1],
                          delta_tilde=shift[s][2], old_drop=old_drop, plasticity=R[t, t]))
    met = cl_metrics(R, b0)
    mc = cl_metrics(RC)
    met.update(hold_cols(hold, hb, ha))
    met.update(deploy_metrics(models, store, splits, order, hold, met, H))
    met.update(AA_ACC=mc["AA"], AAA_ACC=mc["AAA"], FOR_ACC=mc["FOR"],
               VAL_AUC=val_score(models, store, splits, order), AUC=float(np.nanmean(RA[-1])),
               HOLD_BA=float(np.nanmean(H[-1])) if len(hold) else np.nan,
               ECE=final_ece(models, store, splits, order),
               EXP_RHO=float(np.mean(exp_rho)) if exp_rho else np.nan,
               EXP_JAC=float(np.mean(exp_jac)) if exp_jac else np.nan,
               MEM_BYTES=fos[0].memory_bytes(), STORES_REAL=int(fos[0].stores_real_data and not nomem),
               DCR_RATIO=np.nan, GEN_MMD=np.nan, GEN_DCR=np.nan, GEN_TSTR=np.nan, GEN_TRTR=np.nan,
               GEN_KS=np.nan, GEN_DEG_R=np.nan, GEN_CLUST_REL=np.nan, N_MODELS=n_models)
    gd = np.array(fos[0].gen_diag) if fos[0].gen_diag else np.full((1, 4), np.nan)
    met.update(FORGE_SYN_R=float(gd[:, 0].mean()), FORGE_REAL_R=float(gd[:, 1].mean()),
               FORGE_SYN_EDGES=float(gd[:, 2].mean()), FORGE_REAL_EDGES=float(gd[:, 3].mean()))
    return met, R, H, steps, eps


def run_forge_official(method_name, order, hold, splits, ctx, args, shift):
    core = lambda o, h, sp, c, a, sh, n_models, fixed: _forge_core(method_name, o, h, sp, c, a, sh, n_models, fixed)
    return with_refit(core, order, hold, splits, ctx, args, shift)
