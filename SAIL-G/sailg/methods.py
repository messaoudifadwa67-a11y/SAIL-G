"""Méthodes continues : FT, EWC, LwF, TWP, ER, ER-mem, DER++, FORGE-lite, SAIL, SAIL-G (+ ablations).

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sstats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from .graphs import build_adjacency
from .model import GATLayer
from .store import batches, evaluation_section, predict_set
from .explain import roi_saliency, sample_protos

# =============================================================================
# 05  MÉTHODES
# =============================================================================
class Method:
    name = "FT"
    stores_real_data = False

    def __init__(self, args, n_rois):
        self.args = args
        self.n_rois = n_rois
        self.teacher = None
        self.t = 0

    def before_site(self, t, site, ctx):
        self.t = t

    def extra_loss(self, model, out, x, a, y, ctx):
        return torch.zeros((), device=x.device)

    def after_site(self, t, site, model, ctx):
        self.teacher = freeze(model)

    def memory_bytes(self):
        return 0


def freeze(model):
    m = copy.deepcopy(model)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class EWC(Method):
    name = "EWC"

    def __init__(self, args, n_rois):
        super().__init__(args, n_rois)
        self.fisher, self.star = None, None

    def after_site(self, t, site, model, ctx):
        store, idx, cw = ctx["store"], ctx["splits"][site]["train"], ctx["cw"]
        model.eval()
        fis = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
        chunks = batches(idx, 8, np.random.default_rng(0))
        for ch in chunks:
            x, a, y = store.get(ch)
            model.zero_grad()
            F.cross_entropy(model(x, a)[3], y, weight=cw).backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fis[n] += p.grad.detach() ** 2 / len(chunks)
        model.zero_grad(set_to_none=True)
        self.fisher = fis if self.fisher is None else {n: self.fisher[n] + fis[n] for n in fis}
        self.star = {n: p.detach().clone() for n, p in model.named_parameters()}
        super().after_site(t, site, model, ctx)

    def extra_loss(self, model, out, x, a, y, ctx):
        if self.fisher is None:
            return torch.zeros((), device=x.device)
        pen = sum((self.fisher[n] * (p - self.star[n]) ** 2).sum()
                  for n, p in model.named_parameters() if n in self.fisher)
        return self.args.ewc_lambda / 2 * pen

    def memory_bytes(self):
        return 0 if self.fisher is None else 2 * 4 * sum(v.numel() for v in self.fisher.values())


class TWP(Method):
    """Topology-aware Weight Preserving (Liu, Yang & Wang, AAAI 2021), adapté à la classification de
    graphes : l'importance d'un paramètre combine le gradient de la perte et celui d'un terme
    topologique (énergie des embeddings agrégés par le voisinage ; avec --conv gat, l'énergie des
    coefficients d'attention, comme dans l'article original). Pénalité quadratique pondérée."""
    name = "TWP"

    def __init__(self, args, n_rois):
        super().__init__(args, n_rois)
        self.omega, self.star = None, None

    def _topo_term(self, model, h):
        atts = [b.last_att for b in model.enc.blocks if isinstance(b, GATLayer) and b.last_att is not None]
        if atts:
            return sum((at ** 2).sum((1, 2)).mean() for at in atts)
        return (h ** 2).sum(-1).mean()

    def after_site(self, t, site, model, ctx):
        store, idx, cw = ctx["store"], ctx["splits"][site]["train"], ctx["cw"]
        model.eval()
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        om = {n: torch.zeros_like(p) for n, p in params}
        gats = [b for b in model.enc.blocks if isinstance(b, GATLayer)]
        for b in gats:
            b.keep_att = True
        chunks = batches(idx, 8, np.random.default_rng(0))
        for ch in chunks:
            x, a, y = store.get(ch)
            h, _, _, logits = model(x, a)
            g1 = torch.autograd.grad(F.cross_entropy(logits, y, weight=cw), [p for _, p in params],
                                     retain_graph=True, allow_unused=True)
            g2 = torch.autograd.grad(self._topo_term(model, h), [p for _, p in params], allow_unused=True)
            for (n, _), a1, a2 in zip(params, g1, g2):
                if a1 is not None:
                    om[n] += a1.abs() / len(chunks)
                if a2 is not None:
                    om[n] += self.args.twp_beta * a2.abs() / len(chunks)
        for b in gats:
            b.keep_att, b.last_att = False, None
        self.omega = om if self.omega is None else {n: self.omega[n] + om[n] for n in om}
        self.star = {n: p.detach().clone() for n, p in model.named_parameters()}
        super().after_site(t, site, model, ctx)

    def extra_loss(self, model, out, x, a, y, ctx):
        if self.omega is None:
            return torch.zeros((), device=x.device)
        return self.args.twp_lambda * sum((self.omega[n] * (p - self.star[n]) ** 2).sum()
                                          for n, p in model.named_parameters() if n in self.omega)

    def memory_bytes(self):
        return 0 if self.omega is None else 2 * 4 * sum(v.numel() for v in self.omega.values())


class LwF(Method):
    name = "LWF"

    def extra_loss(self, model, out, x, a, y, ctx):
        if self.teacher is None:
            return torch.zeros((), device=x.device)
        T = self.args.lwf_T
        with torch.no_grad():
            tl = self.teacher(x, a)[3]
        return self.args.lwf_lambda * T * T * F.kl_div(
            F.log_softmax(out[3] / T, -1), F.softmax(tl / T, -1), reduction="batchmean")


class ER(Method):
    """Replay de sujets réels (baseline NON privée : les connectomes sont conservés)."""
    name = "ER"
    stores_real_data = True

    def __init__(self, args, n_rois):
        super().__init__(args, n_rois)
        self.buf = {}       # site -> indices globaux
        self.logits = {}    # indice -> logits enregistrés (DER++)
        self.buffer = args.buffer

    def after_site(self, t, site, model, ctx):
        rng, splits = ctx["rng"], ctx["splits"]
        yall = ctx["data"]["y"]
        # v6.1 : le tampon est rempli EXACTEMENT jusqu'à sa capacité (la v6.0 perdait les restes des
        # divisions entières : ER-mem n'utilisait que 84 % du budget de SAIL-G)
        sites = list(self.buf) + [site]
        n = len(sites)
        quota = {q: self.buffer // n + (i < self.buffer % n) for i, q in enumerate(sites)}

        def take(pool, k):        # k sujets, stratifiés par classe ; une classe trop petite est complétée
            pool = np.asarray(pool)
            p0, p1 = pool[yall[pool] == 0], pool[yall[pool] == 1]
            k0 = min(len(p0), k // 2)
            k1 = min(len(p1), k - k0)
            k0 = min(len(p0), k - k1)
            return np.concatenate([rng.choice(p0, k0, replace=False), rng.choice(p1, k1, replace=False)]).astype(int)

        for q in list(self.buf):
            if len(self.buf[q]) > quota[q]:
                self.buf[q] = take(self.buf[q], quota[q])
        tr = splits[site]["train"]
        # le site courant reçoit TOUTE la capacité restante (un ancien site déjà réduit ne peut pas
        # regagner des sujets supprimés) : le tampon est toujours plein à sa capacité
        rest = self.buffer - sum(len(self.buf[q]) for q in self.buf if q != site)
        self.buf[site] = take(tr, max(0, min(rest, len(tr))))
        if isinstance(self, DERPP):
            model.eval()
            with torch.no_grad():
                x, a, _ = ctx["store"].get(tr)
                lg = model(x, a)[3].cpu()
            pos = {g: i for i, g in enumerate(tr)}
            for g in self.buf[site]:
                self.logits[int(g)] = lg[pos[g]]
        super().after_site(t, site, model, ctx)

    def replay_batch(self, ctx):
        sites = [s for s in self.buf if len(self.buf[s]) >= 4]
        if not sites:
            return None
        s = sites[ctx["rng"].integers(len(sites))]
        n = min(self.args.bs, len(self.buf[s]))
        return ctx["rng"].choice(self.buf[s], n, replace=False)

    def extra_loss(self, model, out, x, a, y, ctx):
        idx = self.replay_batch(ctx)
        if idx is None:
            return torch.zeros((), device=x.device)
        xr, ar, yr = ctx["store"].get(idx)
        return F.cross_entropy(model(xr, ar)[3], yr)

    def memory_bytes(self):
        return sum(len(v) for v in self.buf.values()) * self.n_rois * self.n_rois * 4


def sailg_floats_per_site(n_rois, rank):
    """Nombre de flottants conservés par SAIL-G pour un site (2 classes : moyenne, k facteurs,
    variances résiduelles, diagonale ; plus moyenne et écart-type d'harmonisation du site)."""
    E = n_rois * (n_rois - 1) // 2
    return 2 * (E * (rank + 2) + n_rois) + 2 * n_rois * n_rois


class ERMem(ER):
    """ER à MÉMOIRE ÉGALE à SAIL-G : tampon de sujets réels dont la taille (en octets) égale celle des
    générateurs SAIL-G pour la même séquence. Comparaison à budget identique (baseline non privée)."""
    name = "ER-mem"

    def __init__(self, args, n_rois):
        super().__init__(args, n_rois)
        self.per_site = sailg_floats_per_site(n_rois, args.gen_rank) / (n_rois * n_rois)   # sujets / site
        self.buffer = 0

    def after_site(self, t, site, model, ctx):
        # v6.2 : budget égal à CELUI DE SAIL-G À CHAQUE ÉTAPE (SAIL-G ajoute un générateur par site appris) ;
        # la v6.1 fixait d'emblée la capacité finale, ce qui avantageait ER-mem en début de séquence
        self.buffer = max(4, int(round((t + 1) * self.per_site)))   # t + 1 = nombre de sites appris
        super().after_site(t, site, model, ctx)


class DERPP(ER):
    name = "DERPP"

    def extra_loss(self, model, out, x, a, y, ctx):
        idx = self.replay_batch(ctx)
        if idx is None:
            return torch.zeros((), device=x.device)
        xr, ar, yr = ctx["store"].get(idx)
        lr_ = model(xr, ar)[3]
        stored = torch.stack([self.logits[int(i)] for i in idx]).to(x.device)
        return self.args.der_alpha * F.mse_loss(lr_, stored) + self.args.der_beta * F.cross_entropy(lr_, yr)


class FCVAE(nn.Module):
    """VAE conditionnel (classe) sur le triangle supérieur des matrices FC, décodeur bas rang
    M = U diag(alpha) U^T + biais par arête (structure inspirée du FCM-VAE de FORGE, encodeur MLP)."""

    def __init__(self, n_rois, latent=32, rank=8, hidden=256):
        super().__init__()
        self.register_buffer("iu", torch.triu_indices(n_rois, n_rois, 1))
        E = self.iu.shape[1]
        self.R, self.rank, self.latent = n_rois, rank, latent
        self.enc = nn.Sequential(nn.Linear(E + 2, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent + 2, hidden), nn.ReLU(), nn.Linear(hidden, n_rois * rank))
        self.alpha = nn.Parameter(torch.full((rank,), 0.1))
        self.bias = nn.Parameter(torch.zeros(E))

    def decode(self, z, y1):
        U = self.dec(torch.cat([z, y1], -1)).view(-1, self.R, self.rank)
        M = (U * self.alpha) @ U.transpose(1, 2)
        return M[:, self.iu[0], self.iu[1]] + self.bias

    def forward(self, v, y1):
        mu, logvar = self.enc(torch.cat([v, y1], -1)).chunk(2, -1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y1), mu, logvar

    def to_full(self, v):
        M = v.new_zeros(v.shape[0], self.R, self.R)
        M[:, self.iu[0], self.iu[1]] = v
        return (M + M.transpose(1, 2)).clamp(-5, 5)


class FORGELite(Method):
    """Réimplémentation allégée de FORGE (Chen & Yu, CVPR 2026) sous NOTRE protocole :
    - un VAE conditionnel est entraîné sur le train du site courant ; ses graphes synthétiques
      remplissent le buffer (aucun sujet réel stocké) ;
    - sélection des échantillons : faible marge (incertitude) puis diversité « farthest-first »
      dans l'espace latent, comme le niveau « échantillon » de FORGE ;
    - quotas par site ÉGAUX : le niveau « site » de FORGE (bandit dont le contexte utilise
      l'exactitude sur l'ensemble test) est volontairement remplacé pour éviter toute fuite ;
    - perte : l1 CE(replay) + l2 ||logits - logits enseignant||² + l3 ||readout - readout enseignant||².
    Pour la ligne « FORGE » d'un article, utiliser aussi le code officiel (github.com/4me808/FORGE)
    adapté à ce protocole ; cette version sert de référence reproductible dans le même pipeline."""
    name = "FORGE-lite"

    def __init__(self, args, n_rois):
        super().__init__(args, n_rois)
        self.buf = {}  # site -> dict(fc, A, y, u, r) sur CPU, trié par priorité de sélection

    def _train_vae(self, fc_np, y_np, device):
        vae = FCVAE(self.n_rois, self.args.vae_latent, self.args.vae_rank).to(device)
        iu = vae.iu.cpu().numpy()
        v = torch.from_numpy(fc_np[:, iu[0], iu[1]]).float().to(device)
        y1 = F.one_hot(torch.from_numpy(y_np).long(), 2).float().to(device)
        vae.bias.data = v.mean(0)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        last_ok = copy.deepcopy(vae.state_dict())
        for _ in range(self.args.vae_epochs):
            rec, mu, logvar = vae(v, y1)
            logvar = logvar.clamp(-10, 10)                     # évite exp() -> inf
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1).mean()
            loss = F.mse_loss(rec, v) + 1e-4 * kl
            if not torch.isfinite(loss):                       # divergence : on garde le dernier état sain
                print("[FORGE-lite] VAE : perte non finie, arrêt anticipé et retour au dernier état sain")
                vae.load_state_dict(last_ok)
                break
            last_ok = copy.deepcopy(vae.state_dict())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 10.0)
            opt.step()
        vae.eval()
        return vae

    @torch.no_grad()
    def _generate(self, vae, n_per_class, device):
        fcs, ys = [], []
        for c in (0, 1):
            z = torch.randn(n_per_class, vae.latent, device=device)
            y1 = F.one_hot(torch.full((n_per_class,), c, device=device).long(), 2).float()
            fcs.append(vae.to_full(torch.nan_to_num(vae.decode(z, y1), nan=0.0, posinf=5.0, neginf=-5.0)))
            ys.append(torch.full((n_per_class,), c, dtype=torch.long))
        return torch.cat(fcs).cpu(), torch.cat(ys)

    @staticmethod
    def _farthest_first(emb, start, k):
        chosen = [start]
        d = ((emb - emb[start]) ** 2).sum(-1)
        while len(chosen) < min(k, len(emb)):
            j = int(np.argmax(d))
            chosen.append(j)
            d = np.minimum(d, ((emb - emb[j]) ** 2).sum(-1))
        return chosen

    def after_site(self, t, site, model, ctx):
        dev = self.args.device
        tr = ctx["splits"][site]["train"]
        quota = max(4, self.args.buffer // (len(self.buf) + 1))
        for s in self.buf:                       # les éléments sont triés par priorité : on tronque
            self.buf[s] = {k: v[:quota] for k, v in self.buf[s].items()}
        # le VAE apprend dans l'espace d'entrée du modèle (FC normalisées par site si --input_norm site)
        x_tr = ctx["store"].get(tr)[0].cpu().numpy()
        vae = self._train_vae(x_tr, ctx["data"]["y"][tr], dev)
        fc_c, y_c = self._generate(vae, quota, dev)                  # 2 x quota candidats
        mu, sd = ctx["store"].stats_for(tr)                          # adjacence construite sur les FC
        raw = fc_c if mu is None else fc_c * sd + mu                 # « brutes », comme pour les sujets réels
        A_c = torch.from_numpy(build_adjacency(raw.numpy(), self.args))
        model.eval()
        with torch.no_grad():
            _, _, zn, lg = model(fc_c.to(dev), A_c.float().to(dev))
        p = torch.softmax(lg, -1).cpu().numpy()
        margin = np.abs(p[:, 1] - p[:, 0])
        emb = zn.cpu().numpy()
        per_class = []
        for c in (0, 1):                                              # équilibre des classes
            ids = np.where(y_c.numpy() == c)[0]
            start = int(np.argmin(margin[ids]))
            per_class.append([ids[j] for j in self._farthest_first(emb[ids], start, quota // 2)])
        # ordre de priorité alterné (c0, c1, c0, c1, ...) : la troncature ultérieure du buffer
        # garde les deux classes équilibrées au lieu de supprimer une classe entière
        sel = np.array([i for pair in zip(*per_class) for i in pair]
                       + per_class[0][len(per_class[1]):] + per_class[1][len(per_class[0]):])
        self.buf[site] = dict(fc=fc_c[sel], A=A_c[sel], y=y_c[sel], u=lg[sel].cpu(), r=zn[sel].cpu())
        super().after_site(t, site, model, ctx)

    def extra_loss(self, model, out, x, a, y, ctx):
        sites = [s for s in self.buf if len(self.buf[s]["y"]) >= 4]
        if not sites:
            return torch.zeros((), device=x.device)
        b = self.buf[sites[ctx["rng"].integers(len(sites))]]
        idx = torch.from_numpy(ctx["rng"].choice(len(b["y"]), min(self.args.bs, len(b["y"])), replace=False))
        dev = x.device
        _, _, zn, lg = model(b["fc"][idx].to(dev), b["A"][idx].float().to(dev))
        c = self.args.forge_scale
        return c * (self.args.forge_l1 * F.cross_entropy(lg, b["y"][idx].to(dev))
                    + self.args.forge_l2 * F.mse_loss(lg, b["u"][idx].to(dev))
                    + self.args.forge_l3 * F.mse_loss(zn, b["r"][idx].to(dev)))

    def memory_bytes(self):
        return sum(len(v["y"]) for v in self.buf.values()) * self.n_rois * self.n_rois * 4


class SAIL(Method):
    """Méthode proposée.
    - Prototypes latents gaussiens par (site, classe) dans l'espace latent normalisé par site ;
      aucun sujet n'est conservé (moyenne + facteur de Cholesky de la covariance rétrécie).
    - Compensation de dérive des prototypes (SDC) estimée sur les données du site courant.
    - Distillation de nœuds pondérée par l'invariance inter-sites de la saillance par ROI.
    - Poids du replay / de l'ancrage / de la distillation globale modulés par le décalage mesuré."""
    name = "SAIL"

    def __init__(self, args, n_rois, use_shift=True, use_inv=True, use_sdc=True, use_replay=True):
        super().__init__(args, n_rois)
        self.use_shift, self.use_inv, self.use_sdc, self.use_replay = use_shift, use_inv, use_sdc, use_replay
        self.protos = {}           # (site, classe) -> {mu, L}
        self.saliencies = {}       # site -> vecteur R
        self.a = torch.ones(n_rois)
        self.dt = 0.0
        self.weights = {}

    def before_site(self, t, site, ctx):
        super().before_site(t, site, ctx)
        dt = ctx["shift"][site][2] if self.use_shift else 0.5   # 0.5 = poids fixes « moyens »
        k = self.args.kappa
        self.dt = dt
        c = self.args.sail_scale
        self.weights = dict(rep=c * self.args.lam_rep * (1 + k * dt) if self.use_replay else 0.0,
                            inv=c * self.args.lam_inv * (1 + k * dt),
                            feat=c * self.args.lam_feat * (1 - 0.5 * dt),
                            lwf=c * self.args.lam_lwf)

    def extra_loss(self, model, out, x, a, y, ctx):
        if self.teacher is None:
            return torch.zeros((), device=x.device)
        h, _, zn, logits = out
        w = self.weights
        with torch.no_grad():
            th, _, tzn, tl = self.teacher(x, a)
        aw = self.a.to(x.device).view(1, -1, 1)
        loss = w["inv"] * ((aw * (h - th) ** 2).mean(-1).sum(-1) / aw.sum()).mean()
        loss = loss + w["feat"] * F.mse_loss(zn, tzn)
        T = self.args.lwf_T
        loss = loss + w["lwf"] * T * T * F.kl_div(F.log_softmax(logits / T, -1),
                                                   F.softmax(tl / T, -1), reduction="batchmean")
        if w["rep"] > 0 and self.protos:
            zs, ys = sample_protos(self.protos, self.args.bs, ctx["rng"])
            zs = torch.from_numpy(zs).to(x.device)
            ys = torch.from_numpy(ys).long().to(x.device)
            loss = loss + w["rep"] * F.cross_entropy(model.head(zs), ys)
        return loss

    @torch.no_grad()
    def _compensate(self, model, ctx, site):
        """SDC : déplace les moyennes des prototypes selon la dérive locale du latent
        (ancien encodeur -> nouvel encodeur) mesurée sur les données d'entraînement du site courant."""
        if not self.protos or self.teacher is None or not self.use_sdc:
            return
        idx = ctx["splits"][site]["train"]
        _, _, z_old = predict_set(self.teacher, ctx["store"], idx)
        _, _, z_new = predict_set(model, ctx["store"], idx)
        z_old, delta = z_old.cpu().numpy(), (z_new - z_old).cpu().numpy()
        mus = np.stack([v["mu"] for v in self.protos.values()])
        d2 = ((z_old[:, None, :] - mus[None, :, :]) ** 2).sum(-1)
        sig2 = np.median(d2) + 1e-8
        for j, k in enumerate(self.protos):
            wgt = np.exp(-d2[:, j] / (2 * sig2))
            self.protos[k]["mu"] = self.protos[k]["mu"] + (wgt[:, None] * delta).sum(0) / (wgt.sum() + 1e-8)

    @torch.no_grad()
    def _add_protos(self, model, ctx, site):
        idx = ctx["splits"][site]["train"]
        _, y, zn = predict_set(model, ctx["store"], idx)
        zn = zn.cpu().numpy()
        for c in (0, 1):
            zc = zn[y == c]
            if len(zc) < self.args.proto_kmin:
                continue
            mu = zc.mean(0)
            S = np.cov(zc, rowvar=False)
            a = self.args.proto_shrink
            S = (1 - a) * S + a * np.diag(np.diag(S)) + 1e-4 * np.eye(len(mu))
            self.protos[(site, c)] = dict(mu=mu.astype(np.float32), L=np.linalg.cholesky(S).astype(np.float32))

    def after_site(self, t, site, model, ctx):
        self._compensate(model, ctx, site)
        if self.use_replay:
            self._add_protos(model, ctx, site)
        self.saliencies[site] = roi_saliency(model, ctx["store"], ctx["splits"][site]["val"])
        if self.use_inv:
            S = np.stack(list(self.saliencies.values()))
            inv = S[0] if len(S) == 1 else S.mean(0) / (S.std(0) + S.mean())
            inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-12)
            self.a = torch.from_numpy((0.2 + 0.8 * inv).astype(np.float32))
        super().after_site(t, site, model, ctx)

    def memory_bytes(self):
        d = self.args.hidden
        return len(self.protos) * (d + d * d) * 4 + len(self.saliencies) * self.n_rois * 4


class SAILG(SAIL):
    """SAIL-G : SAIL + mémoire générative SANS ENTRAÎNEMENT dans l'espace d'entrée.
    - Par (site, classe) : gaussienne de bas rang sur le triangle supérieur des connectivités harmonisées,
      x = mu + U z + sigma * eps (U : k facteurs principaux, SVD du train ; sigma : variance résiduelle).
      Seuls des agrégats sont conservés (moyenne, facteurs, variances), sur au moins gen_nmin sujets.
    - Les graphes synthétiques traversent TOUT le réseau (CE + distillation des logits et du readout de
      l'enseignant), comme le replay de FORGE, mais sans générateur à entraîner ; la mémoire étant dans
      l'espace d'entrée, elle ne dérive pas avec l'encodeur.
    - Allocation du replay sans fuite (Thompson) : chaque pas rejoue UN ancien site (lot homogène, comme la
      normalisation latente l'exige), tiré selon une estimation bayésienne de son oubli = perte du modèle
      courant sur SES PROPRES graphes synthétiques ; aucune donnée réelle des anciens sites n'est lue.
    - Poids du replay génératif modulé par le décalage mesuré du site entrant (comme les autres poids SAIL)."""
    name = "SAIL-G"

    def __init__(self, args, n_rois, alloc="thompson", use_shift=False, with_sail=False, replay_mode="full"):
        super().__init__(args, n_rois, use_shift=use_shift)
        self.alloc = alloc
        # ablations du mécanisme (v6.3) : "full" = CE + distillation sur les synthétiques ;
        # "ce_only" = replay synthétique sans distillation ; "kd_only" = distillation sur les synthétiques
        # sans leurs étiquettes ; "current_kd" = AUCUNE mémoire, distillation de l'enseignant sur les
        # données du site COURANT seulement (logits + latent, comme le terme du replay)
        self.replay_mode = replay_mode
        # v6 : SAIL-G = noyau génératif seul (replay d'entrée + distillation de l'enseignant sur les
        # synthétiques) ; les mécanismes SAIL (prototypes latents, SDC, invariance, LwF) ne sont
        # activés que dans la variante SAIL-G+proto (= v5)
        self.with_sail = with_sail
        self.gens, self.den, self.pool = {}, {}, {}
        self.loss_m, self.loss_n = {}, {}
        self.iu = np.triu_indices(n_rois, 1)
        self.gen_audit = []
        self.gen_quality = []

    # ---------- générateur
    def _sample(self, site, n, rng, with_adj=True):
        g = self.gens[site]
        cls = sorted(g)
        per = max(1, n // len(cls))
        R, (i0, i1) = self.n_rois, self.iu
        xs, ys = [], []
        for c in cls:
            G = g[c]
            z = rng.standard_normal((per, G["U"].shape[1])).astype(np.float32)
            e = rng.standard_normal((per, len(i0))).astype(np.float32)
            v = G["mu"] + z @ G["U"].T + e * G["sig"]
            M = np.zeros((per, R, R), dtype=np.float32)
            M[:, i0, i1] = v
            M = M + M.transpose(0, 2, 1)
            M[:, np.arange(R), np.arange(R)] = G["dmu"]
            xs.append(np.clip(M, -5, 5))
            ys.append(np.full(per, c))
        X, y = np.concatenate(xs), np.concatenate(ys)
        A = None
        if with_adj:   # graphe construit sur les valeurs dénormalisées, comme pour les sujets réels
            mu_s, sd_s = self.den[site]
            raw = X if mu_s is None else X * sd_s + mu_s
            A = torch.from_numpy(build_adjacency(raw, self.args))
        return torch.from_numpy(X), A, torch.from_numpy(y).long()

    def _fit(self, site, ctx):
        tr = ctx["splits"][site]["train"]
        x, _, y = ctx["store"].get(tr)
        x, y = x.cpu().numpy(), y.cpu().numpy()
        V = x[:, self.iu[0], self.iu[1]]
        D = x[:, np.arange(self.n_rois), np.arange(self.n_rois)]
        gens = {}
        for c in (0, 1):
            Vc = V[y == c]
            n = len(Vc)
            if n < self.args.gen_nmin:
                continue
            mu = Vc.mean(0)
            Xc = Vc - mu
            k = max(1, min(self.args.gen_rank, n - 1))
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            U = (Vt[:k].T * (S[:k] / np.sqrt(n - 1))).astype(np.float32)
            resid = Xc.var(0, ddof=1) - (U ** 2).sum(1)
            gens[c] = dict(mu=mu.astype(np.float32), U=U, sig=np.sqrt(np.clip(resid, 1e-4, None)).astype(np.float32),
                           dmu=D[y == c].mean(0).astype(np.float32), n=n)
        if gens:
            self.gens[site] = gens
            mu_s, sd_s = ctx["store"].stats_for(tr)
            self.den[site] = (None, None) if mu_s is None else (mu_s.numpy(), sd_s.numpy())
            self._audit(site, V, y, ctx)

    @evaluation_section
    def _audit(self, site, V, y, ctx):
        """Fidélité (MMD RBF par classe) et confidentialité (DCR) du générateur, sur ce site.
        Le test n'intervient que comme référence de l'audit DCR (évaluation, jamais l'entraînement)."""
        rng = np.random.default_rng(0)
        X, _, ys = self._sample(site, 200, rng, with_adj=False)
        Ssyn, ys = X.numpy()[:, self.iu[0], self.iu[1]], ys.numpy()

        def sqd(a, b):   # distances euclidiennes au carré, sans tableau 3D
            a, b = a.astype(np.float64), b.astype(np.float64)
            return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T, 0.0)

        def mmd(a, b):
            a, b = a[:200], b[:200]
            Z = np.concatenate([a, b])
            d2 = sqd(Z, Z)
            K = np.exp(-d2 / (np.median(d2[d2 > 0]) + 1e-12))
            na = len(a)
            return float(K[:na, :na].mean() + K[na:, na:].mean() - 2 * K[:na, na:].mean())

        mm = [mmd(Ssyn[ys == c], V[y == c]) for c in self.gens[site] if (y == c).sum() > 1]
        # utilité du générateur : TSTR (entraîné sur synthétiques, testé sur la validation réelle du site)
        # vs TRTR (entraîné sur le train réel) ; régression logistique identique
        tstr = trtr = np.nan
        va = ctx["splits"][site]["val"]
        overlap = len(np.intersect1d(va, ctx["splits"][site]["train"])) > 0   # passe --refit : val ⊂ train
        if len(self.gens[site]) == 2 and not overlap:
            xv, _, yv = ctx["store"].get(va)
            Vv, yv = xv.cpu().numpy()[:, self.iu[0], self.iu[1]], yv.cpu().numpy()
            if len(np.unique(yv)) == 2:
                Xs4, _, ys4 = self._sample(site, 400, np.random.default_rng(1), with_adj=False)
                Xs4, ys4 = Xs4.numpy()[:, self.iu[0], self.iu[1]], ys4.numpy()
                for nm, (Xa, ya) in dict(tstr=(Xs4, ys4), trtr=(V, y)).items():
                    clf = LogisticRegression(C=1e-3, max_iter=2000).fit(Xa, ya)
                    auc = roc_auc_score(yv, clf.decision_function(Vv))
                    if nm == "tstr":
                        tstr = auc
                    else:
                        trtr = auc
        te = ctx["store"].get(ctx["splits"][site]["test"])[0].cpu().numpy()[:, self.iu[0], self.iu[1]]

        def nn(q):
            return np.sqrt(sqd(q, V).min(1))

        dcr = float(np.median(nn(Ssyn)) / (np.median(nn(te)) + 1e-12))
        # qualité statistique et topologique (synthétiques vs train réel du site, mêmes graphes top-k)
        ks = float(np.mean([sstats.ks_2samp(Ssyn[ys == c].ravel()[::7], V[y == c].ravel()[::7]).statistic
                            for c in self.gens[site] if (y == c).sum() > 1]))
        Xr = ctx["data"]["fc"][ctx["splits"][site]["train"]]
        mu_s, sd_s = self.den[site]
        Xs = X.numpy() if mu_s is None else X.numpy() * sd_s + mu_s
        Ar, As = build_adjacency(Xr, self.args).astype(np.float64), build_adjacency(Xs, self.args).astype(np.float64)
        deg_r = sstats.pearsonr(Ar.sum(-1).mean(0), As.sum(-1).mean(0))[0]

        def clust(Am):   # coefficient de regroupement moyen (graphes binaires non orientés)
            k = Am.sum(-1)
            tri = np.einsum("bij,bjk,bki->bi", Am, Am, Am)
            return float(np.mean(tri / np.maximum(k * (k - 1), 1)))

        cr, cs = clust(Ar), clust(As)
        self.gen_quality.append((ks, float(deg_r), float((cs - cr) / (cr + 1e-12))))
        self.gen_audit.append((float(np.mean(mm)) if mm else np.nan, dcr, tstr, trtr))

    # ---------- cycle de vie
    def before_site(self, t, site, ctx):
        super().before_site(t, site, ctx)
        c, k = self.args.sail_scale, self.args.kappa
        if not self.with_sail:     # noyau seul : aucun terme SAIL
            self.weights.update(rep=0.0, inv=0.0, feat=0.0, lwf=0.0)
        # sans modulation par le décalage : dt = 0,5 (poids fixes « moyens », comme SAIL-noShift)
        self.weights["gen"] = c * self.args.lam_gen * (1 + k * self.dt)
        rng = ctx["rng"]
        self.pool = {s: self._sample(s, self.args.gen_pool, rng) for s in self.gens}
        dev = self.args.device
        if self.teacher is not None:
            with torch.no_grad():
                for s, (X, A, y) in self.pool.items():   # oubli initial estimé sur les synthétiques
                    lg = self.teacher(X[:64].to(dev), A[:64].float().to(dev))[3]
                    self.loss_m[s] = float(F.cross_entropy(lg, y[:64].to(dev)))
                    self.loss_n[s] = 1

    def extra_loss(self, model, out, x, a, y, ctx):
        loss = super().extra_loss(model, out, x, a, y, ctx) if self.with_sail else torch.zeros((), device=x.device)
        if self.replay_mode == "current_kd":
            if self.teacher is None:
                return loss
            with torch.no_grad():
                _, _, tzn_c, tl_c = self.teacher(x, a)
            return loss + self.weights["gen"] * (F.mse_loss(out[3], tl_c) + F.mse_loss(out[2], tzn_c))
        if self.teacher is None or not self.pool or self.weights.get("gen", 0) <= 0:
            return loss
        rng = ctx["rng"]
        sites = list(self.pool)
        if self.alloc == "uniform" or len(sites) == 1:
            s = sites[rng.integers(len(sites))]
        else:
            th = np.array([rng.normal(self.loss_m[q], self.args.alloc_sd / np.sqrt(self.loss_n[q])) for q in sites])
            pr = np.exp((th - th.max()) / self.args.alloc_temp)
            s = sites[rng.choice(len(sites), p=pr / pr.sum())]
        X, A, Y = self.pool[s]
        idx = torch.from_numpy(rng.choice(len(Y), min(self.args.bs, len(Y)), replace=False))
        dev = x.device
        Xb, Ab, Yb = X[idx].to(dev), A[idx].float().to(dev), Y[idx].to(dev)
        _, _, zn, lg = model(Xb, Ab)
        with torch.no_grad():
            _, _, tzn, tl = self.teacher(Xb, Ab)
        ce = F.cross_entropy(lg, Yb)
        self.loss_m[s] = 0.9 * self.loss_m[s] + 0.1 * float(ce.detach())
        self.loss_n[s] += 1
        kd = F.mse_loss(lg, tl) + F.mse_loss(zn, tzn)
        term = ce if self.replay_mode == "ce_only" else kd if self.replay_mode == "kd_only" else ce + kd
        return loss + self.weights["gen"] * term

    def after_site(self, t, site, model, ctx):
        if self.replay_mode != "current_kd":     # sans mémoire : aucun générateur conservé
            self._fit(site, ctx)
        if self.with_sail:
            super().after_site(t, site, model, ctx)
        else:
            Method.after_site(self, t, site, model, ctx)

    def memory_bytes(self):
        b = super().memory_bytes() if self.with_sail else 0
        for g in self.gens.values():
            for G in g.values():
                b += (G["mu"].size + G["U"].size + G["sig"].size + G["dmu"].size) * 4
        return b + sum(2 * mu.size * 4 for mu, _ in self.den.values() if mu is not None)


def make_method(name, args, n_rois):
    return {
        "FT": lambda: Method(args, n_rois),
        "EWC": lambda: EWC(args, n_rois),
        "LWF": lambda: LwF(args, n_rois),
        "ER": lambda: ER(args, n_rois),
        "ER-mem": lambda: ERMem(args, n_rois),
        "DERPP": lambda: DERPP(args, n_rois),
        "TWP": lambda: TWP(args, n_rois),
        "FORGE-lite": lambda: FORGELite(args, n_rois),
        "SAIL": lambda: SAIL(args, n_rois),
        "SAIL-noShift": lambda: SAIL(args, n_rois, use_shift=False),
        "SAIL-noInv": lambda: SAIL(args, n_rois, use_inv=False),
        "SAIL-noSDC": lambda: SAIL(args, n_rois, use_sdc=False),
        "SAIL-noReplay": lambda: SAIL(args, n_rois, use_replay=False),
        "SAIL-noSiteNorm": lambda: SAIL(args, n_rois),
        "SAIL-G": lambda: SAILG(args, n_rois),
        "SAIL-G-uniform": lambda: SAILG(args, n_rois, alloc="uniform"),
        "SAIL-G+shift": lambda: SAILG(args, n_rois, use_shift=True),
        "SAIL-G+proto": lambda: SAILG(args, n_rois, use_shift=True, with_sail=True),   # = SAIL-G v5
        "SAIL-G-noKD": lambda: SAILG(args, n_rois, replay_mode="ce_only"),
        "SAIL-G-noCE": lambda: SAILG(args, n_rois, replay_mode="kd_only"),
        "SAIL-G-KDcur": lambda: SAILG(args, n_rois, replay_mode="current_kd"),
    }[name]()
