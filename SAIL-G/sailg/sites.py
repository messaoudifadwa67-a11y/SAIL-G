"""Sélection des sites, ordres de sites et partitions stratifiées.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import numpy as np
from sklearn.model_selection import train_test_split

# =============================================================================
# 03  SITES, ORDRES, SPLITS
# =============================================================================
def parse_list(s):
    if s in ("auto", "none", ""):
        return s
    return [int(x) for x in s.split(",") if x.strip()]


def select_sites(data, args):
    site, y = data["site"], data["y"]
    stats = {}
    for s in np.unique(site):
        m = site == s
        stats[int(s)] = (int(m.sum()), int(y[m].sum()), int((1 - y[m]).sum()))
    eligible = [s for s, (n, a, b) in stats.items()
                if n >= args.min_site_n and a >= args.min_class_n and b >= args.min_class_n]
    seq, hold = parse_list(args.seq_sites), parse_list(args.holdout_sites)
    if isinstance(seq, list) and all(s in eligible for s in seq):
        seq_sites = seq
    else:
        if isinstance(seq, list):
            print(f"[sites] liste {seq} indisponible/inéligible -> sélection automatique")
        seq_sites = None
    if isinstance(hold, list) and all(s in stats for s in hold):
        hold_sites = [s for s in hold if s not in (seq_sites or [])]
    elif hold == "none":
        hold_sites = []
    else:
        hold_sites = None
    if seq_sites is None:
        ranked = sorted(eligible, key=lambda s: -stats[s][0])
        if hold_sites is None:
            hold_sites = ranked[-2:] if len(ranked) >= 5 else []
        seq_sites = [s for s in ranked if s not in hold_sites][: args.max_seq_sites]
    if hold_sites is None:
        hold_sites = []
    print(f"[sites] séquence : {seq_sites} | holdout : {hold_sites}")
    for s in seq_sites + hold_sites:
        n, a, b = stats[s]
        pos, neg = (tuple(args.task_labels.split(",")[:2]) if getattr(args, "task_labels", "") else
                    {"restmdd": ("MDD", "HC"), "abide": ("ASD", "TD")}.get(args.dataset, ("patients", "témoins")))
        print(f"         site {s:>3}: n={n:4d}  {pos}={a:4d}  {neg}={b:4d}")
    return seq_sites, hold_sites, stats


def site_orders(seq_sites, n_orders, seed=2026):
    rng = np.random.default_rng(seed)
    orders = [list(seq_sites)]
    tries = 0
    while len(orders) < n_orders and tries < 1000:
        o = list(rng.permutation(seq_sites))
        o = [int(x) for x in o]
        if o not in orders:
            orders.append(o)
        tries += 1
    return orders


def make_splits(data, sites, seed, val_frac, test_frac):
    """Splits stratifiés par site : indices globaux train/val/test (test réservé à l'évaluation)."""
    out = {}
    for s in sites:
        idx = np.where(data["site"] == s)[0]
        y = data["y"][idx]
        tr, te = train_test_split(idx, test_size=test_frac, stratify=y, random_state=seed)
        ytr = data["y"][tr]
        tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), stratify=ytr, random_state=seed)
        out[s] = dict(train=np.sort(tr), val=np.sort(va), test=np.sort(te), all=np.sort(idx))
    return out
