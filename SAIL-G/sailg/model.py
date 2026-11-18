"""Encodeurs de graphes (GCN, GIN, GAT, …), lecture par région et tête de classification.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 04  MODÈLE
# =============================================================================
def norm_adj(a):
    a = a + torch.eye(a.shape[-1], device=a.device).unsqueeze(0)
    d = a.sum(-1).clamp(min=1.0).pow(-0.5)
    return d.unsqueeze(-1) * a * d.unsqueeze(-2)


class GCNLayer(nn.Module):
    def __init__(self, d, **_):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h, a):
        return norm_adj(a) @ self.lin(h)


class GINLayer(nn.Module):
    def __init__(self, d, **_):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h, a):
        return self.mlp((1 + self.eps) * h + a @ h)


class GATLayer(nn.Module):
    """Attention multi-tête restreinte aux arêtes du graphe (+ boucles), version dense."""

    def __init__(self, d, heads=4, **_):
        super().__init__()
        assert d % heads == 0, "--hidden doit être divisible par --heads"
        self.h, self.dk = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dk) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dk) * 0.1)
        self.last_att = None
        self.keep_att = False  # activé uniquement par TWP pendant le calcul d'importance

    def forward(self, h, a):
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.h, self.dk)
        e = F.leaky_relu((Wh * self.a_src).sum(-1).unsqueeze(2) + (Wh * self.a_dst).sum(-1).unsqueeze(1), 0.2)
        mask = (a + torch.eye(N, device=a.device)).unsqueeze(-1) > 0          # B,N,N,1
        att = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=2)        # B,N(i),N(j),H
        self.last_att = att if self.keep_att else None
        return torch.einsum("bijh,bjhd->bihd", att, Wh).reshape(B, N, -1)


class BNTLayer(nn.Module):
    """Brain Network Transformer simplifié (Kan et al., NeurIPS 2022) : auto-attention sur tous les
    nœuds d'ordre fixe, profils de connectivité en entrée ; l'adjacence n'est pas utilisée."""

    def __init__(self, d, heads=4, dropout=0.1, **_):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                                batch_first=True, norm_first=True)

    def forward(self, h, a):
        return self.layer(h) - h  # le résiduel est ajouté par l'encodeur


class S6(nn.Module):
    """SSM sélectif (bloc Mamba) en PyTorch pur, sans dépendance mamba_ssm.
    h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t x_t ;  y_t = C_t h_t + D x_t ; sortie modulée par une porte SiLU."""

    def __init__(self, d, n_state=16):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, 3, padding=2, groups=d)
        self.dt = nn.Linear(d, d)
        self.Bp = nn.Linear(d, n_state)
        self.Cp = nn.Linear(d, n_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_state + 1).float()).repeat(d, 1))
        self.D = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, L, d = x.shape
        u, gate = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        dt = F.softplus(self.dt(u))
        Bm, Cm = self.Bp(u), self.Cp(u)
        A = -torch.exp(self.A_log)
        s = x.new_zeros(B, d, A.shape[1])
        ys = []
        for t in range(L):
            s = torch.exp(dt[:, t].unsqueeze(-1) * A) * s + dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
            ys.append((s * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return self.out(y * F.silu(gate))


class MambaLayer(nn.Module):
    """Graph-Mamba bidirectionnel : message local GCN + SSM sélectif dans les deux sens sur la séquence
    des nœuds triés par degré croissant (stratégie de Graph-Mamba), puis remis dans l'ordre des ROI."""

    def __init__(self, d, ssm_state=16, **_):
        super().__init__()
        self.local = nn.Linear(d, d)
        self.fwd = S6(d, ssm_state)
        self.bwd = S6(d, ssm_state)

    def forward(self, h, a):
        loc = norm_adj(a) @ self.local(h)
        order = torch.argsort(a.sum(-1), dim=1)                      # B,N
        idx = order.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        hs = torch.gather(h, 1, idx)
        g = self.fwd(hs) + self.bwd(hs.flip(1)).flip(1)
        out = torch.zeros_like(g).scatter(1, idx, g)                  # retour à l'ordre des ROI
        return loc + out


class MLPLayer(nn.Module):
    """Couche nœud-par-nœud SANS passage de messages (référence « sans graphe ») : chaque ROI est
    transformée à partir de son seul profil de connectivité ; avec le readout par ROI, le modèle
    équivaut à un MLP structuré sur les connexions (proche de BrainNetCNN E2N/N2G)."""
    def __init__(self, d, dropout=0.0, **_):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(self, h, a):
        return self.mlp(h)


LAYERS = {"gcn": GCNLayer, "gin": GINLayer, "gat": GATLayer, "bnt": BNTLayer, "mamba": MambaLayer,
          "mlp": MLPLayer, "linear": MLPLayer}   # « linear » n'instancie aucune couche (voir Encoder)


class Encoder(nn.Module):
    """Projection des profils de connectivité -> L couches (backbone au choix) avec résiduel +
    LayerNorm -> readout par attention + moyenne -> latent z. Renvoie aussi les embeddings de nœuds h."""

    def __init__(self, n_rois, d, layers, conv, dropout, heads=4, ssm_state=16, readout="roi", roi_dim=8):
        super().__init__()
        self.conv = conv
        self.readout = readout
        self.inp = nn.Linear(n_rois, d)
        # atlas fixe : la ROI i est la même chez tous les sujets -> identité de nœud apprise
        self.roi_emb = nn.Parameter(torch.zeros(n_rois, d)) if readout == "roi" else None
        n_blocks = 0 if conv == "linear" else layers           # « linear » : aucune couche cachée
        self.blocks = nn.ModuleList([LAYERS[conv](d, heads=heads, dropout=dropout, ssm_state=ssm_state)
                                     for _ in range(n_blocks)])
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.drop = nn.Dropout(dropout)
        if readout == "roi":
            # readout sensible à l'identité des ROI (cf. BrainNetCNN / OCRead de BNT) :
            # compression par nœud puis aplatissement ordonné selon l'atlas
            self.squeeze = nn.Linear(d, roi_dim)
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_rois * roi_dim, d))
        else:
            self.att = nn.Linear(d, 1)
            self.out = nn.Linear(2 * d, d)

    def forward(self, x, a):
        h = self.inp(x)
        if self.roi_emb is not None:
            h = h + self.roi_emb
        if self.conv != "linear":
            h = F.relu(h)
        for blk, ln in zip(self.blocks, self.lns):
            m = blk(h, a)
            h = ln(h + self.drop(F.relu(m) if self.conv != "bnt" else m))
        if self.readout == "roi":
            return h, self.out(self.squeeze(h).flatten(1))
        w = torch.softmax(self.att(h).squeeze(-1), dim=-1)
        g = torch.cat([(w.unsqueeze(-1) * h).sum(1), h.mean(1)], dim=-1)
        return h, self.out(g)


class Net(nn.Module):
    """Encodeur GNN -> normalisation latente par groupe de site -> tête de classification.
    norm='site' : chaque passe est faite sur un groupe homogène en site ; on standardise le latent
    avec les statistiques de ce groupe (entraînement : lot ; évaluation : ensemble non étiqueté du site)."""

    def __init__(self, n_rois, d, layers, conv, dropout, norm="site", heads=4, ssm_state=16, readout="roi"):
        super().__init__()
        self.enc = Encoder(n_rois, d, layers, conv, dropout, heads=heads, ssm_state=ssm_state, readout=readout)
        self.norm = norm
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        # déploiement inductif : moyennes glissantes du latent (comme BatchNorm), figées à l'évaluation
        self.register_buffer("run_mu", torch.zeros(d))
        self.register_buffer("run_var", torch.ones(d))
        self.latent_mode = "inductive"
        self.momentum = 0.1
        if conv == "linear":   # modèle entièrement linéaire (bas rang) sur les connexions
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 2))
        else:
            self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 2))

    def normalize(self, z):
        """Entraînement : statistiques du lot (homogène en site) et mise à jour des moyennes glissantes.
        Évaluation inductive : moyennes glissantes figées (la prédiction d'un sujet ne dépend d'aucun
        autre sujet). Évaluation transductive : statistiques de l'ensemble non étiqueté évalué."""
        if self.norm == "none":
            return z
        use_batch = (self.training or self.latent_mode == "transductive") and z.shape[0] >= 2
        if use_batch:
            mu = z.mean(0, keepdim=True)
            var = z.var(0, unbiased=False, keepdim=True)
            if self.training:
                with torch.no_grad():
                    m = self.momentum
                    self.run_mu.mul_(1 - m).add_(m * mu.detach().squeeze(0))
                    self.run_var.mul_(1 - m).add_(m * var.detach().squeeze(0))
        else:
            mu, var = self.run_mu.unsqueeze(0), self.run_var.unsqueeze(0)
        return (z - mu) / torch.sqrt(var + 1e-5) * self.gamma + self.beta

    def forward(self, x, a):
        h, z = self.enc(x, a)
        zn = self.normalize(z)
        return h, z, zn, self.head(zn)
