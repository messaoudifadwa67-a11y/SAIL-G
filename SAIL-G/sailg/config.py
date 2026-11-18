"""Configuration : arguments en ligne de commande, constantes, graines.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import argparse
import os
import random
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 00  CONFIGURATION
# =============================================================================
# -----------------------------------------------------------------------------
# Utilisation en collant ce fichier dans une cellule Colab : ce sont ces arguments
# qui sont utilisés (la ligne de commande n'existe pas dans un notebook).
#   1) Exécution de contrôle (par défaut) : une méthode, une graine, un ordre.
#   2) Ensuite, pour l'exécution complète, remplacer par la ligne « Exécution complète » ci-dessous
# Avec « !python sail_cgl_restmdd.py ... », NOTEBOOK_ARGS est ignoré.
# -----------------------------------------------------------------------------
NOTEBOOK_ARGS = ["--methods", "FT", "--seeds", "0", "--n_orders", "1"]
# Exécution complète : ["--tune", "--out", "/content/drive/MyDrive/SAIL_runs_v2",
#   "--cache", "/content/drive/MyDrive/SAIL_runs/fc_cache_restmdd_0_116.npz",
#   "--methods", "FT,JOINT,LOGREG,EWC,LWF,TWP,ER,DERPP,FORGE-lite,SAIL"]
# Ablations (après l'exécution principale, mêmes hyperparamètres) :
#   ["--methods", "SAIL-noShift,SAIL-noInv,SAIL-noSDC,SAIL-noReplay,SAIL-noSiteNorm"]

CODE_VERSION = "6.3"
# méthodes dont le code a changé : leurs exécutions antérieures à cette version sont refaites
METHOD_MIN_VERSION = {"FORGE-lite": "2.1"}
ALL_METHODS = ["FT", "JOINT", "LOGREG", "EWC", "LWF", "TWP", "ER", "DERPP", "FORGE-lite", "SAIL",
               "SAIL-G", "SAIL-G-uniform", "SAIL-G+shift", "SAIL-G+proto", "ER-mem", "FORGE-off", "FORGE-off-strict", "FORGE-off-oracle", "FORGE-off-FT",
               "SAIL-G-noKD", "SAIL-G-noCE", "SAIL-G-KDcur",
               "SAIL-noShift", "SAIL-noInv", "SAIL-noSDC", "SAIL-noReplay", "SAIL-noSiteNorm"]
BACKBONES = ["gcn", "gin", "gat", "bnt", "mamba", "mlp", "linear"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description="SAIL-CGL pipeline on REST-meta-MDD")
    # données
    p.add_argument("--dataset", choices=["restmdd", "abide", "manifest", "fcnpz"], default="restmdd",
                   help="restmdd : ROISignals_S<site>-<1|2>-<n>.mat ; abide : *_rois_<atlas>.1D + CSV phénotypique "
                        "ABIDE ; manifest : CSV (path, site, label) pour toute autre cohorte")
    p.add_argument("--manifest", default="", help="CSV avec colonnes path, site, label (1 = patient, 0 = témoin)")
    p.add_argument("--fc_npz", default="", help="fcnpz : matrices FC déjà calculées (npz : fc [N,R,R] Fisher z, y, site, "
                   "ids) + manifest.json à côté (empreinte SHA-256 vérifiée) ; ex. SRPBS")
    p.add_argument("--task_labels", default="", help="noms des classes pour l'affichage, ex. MDD,HC")
    p.add_argument("--data_dir", default="/content/drive/MyDrive/REST-META-MDD")
    p.add_argument("--pheno", default="auto",
                   help="fichier phénotypique .xlsx/.csv ; 'auto' = cherche *Phenotypic* dans data_dir ; '' = aucun")
    p.add_argument("--out", default="", help="dossier de sortie (défaut : MyDrive/SAIL_runs sous Colab, sinon sail_runs)")
    p.add_argument("--cache", default="", help="cache .npz des FC (défaut : <out>/fc_cache.npz)")
    p.add_argument("--allow_legacy_cache", action="store_true",
                   help="accepte un cache SANS manifeste (antérieur à v6) après contrôle par recalcul d'un "
                        "échantillon ; par défaut un tel cache est refusé et doit être reconstruit")
    p.add_argument("--cache_spot", type=int, default=25,
                   help="nombre de sujets du cache recalculés depuis les fichiers bruts à chaque chargement")
    p.add_argument("--selftest", action="store_true", help="tests unitaires du protocole avant toute exécution")
    p.add_argument("--atlas_check", choices=["strict", "warn", "off"], default="strict",
                   help="contrôle, à partir des données, que les colonnes ROI ont la structure gauche/droite d'AAL-116")
    p.add_argument("--methods_after_selftest", action="store_true",
                   help="avec --selftest : poursuivre l'exécution si tous les tests réussissent")
    p.add_argument("--roi_start", type=int, default=0, help="première colonne ROI (AAL-116 = 0..115 dans ROISignals)")
    p.add_argument("--roi_end", type=int, default=116)
    p.add_argument("--min_tp", type=int, default=100, help="nombre minimal de points temporels")
    p.add_argument("--max_bad_roi", type=float, default=0.05, help="fraction max. de ROI à variance nulle")
    p.add_argument("--exclude_sites", default="", help="ex. '4' pour exclure un site")
    p.add_argument("--synthetic", action="store_true", help="génère et utilise des données synthétiques")
    # sites et protocole
    p.add_argument("--seq_sites", default="20,25,8,15,1", help="ordre de référence des sites séquentiels, ou 'auto'")
    p.add_argument("--holdout_sites", default="21,22,16,18", help="sites jamais vus, ou 'auto' / 'none'")
    p.add_argument("--min_site_n", type=int, default=40)
    p.add_argument("--min_class_n", type=int, default=10)
    p.add_argument("--max_seq_sites", type=int, default=10)
    p.add_argument("--n_orders", type=int, default=5)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--test_frac", type=float, default=0.2)
    # graphe / modèle
    p.add_argument("--protocol", choices=["main", "forge"], default="main",
                   help="main : protocole principal ; forge : réplication du protocole de FORGE (5 plus grands "
                        "sites, 70/30 dont 10 %% du train pour l'early stopping, seuil 0.4, GCN, 20 ordres)")
    p.add_argument("--deploy", choices=["inductive", "transductive"], default="inductive",
                   help="inductive (défaut) : chaque sujet est prédit seul (statistiques latentes figées apprises "
                        "à l'entraînement ; site jamais vu normalisé avec les statistiques groupées des sites "
                        "appris) ; transductive : statistiques calculées sur l'ensemble non étiqueté évalué")
    p.add_argument("--conn", choices=["pearson", "tangent"], default="pearson",
                   help="pearson : corrélation (Fisher z) ; tangent : espace tangent (référence = moyenne "
                        "log-euclidienne du train de chaque site ; holdout : ses propres données non étiquetées)")
    p.add_argument("--tangent_shrink", type=float, default=0.1, help="rétrécissement vers l'identité (SPD)")
    p.add_argument("--adj", choices=["topk", "threshold"], default="topk",
                   help="topk : fraction --density des |z| les plus forts ; threshold : |r| > --tau (FORGE)")
    p.add_argument("--tau", type=float, default=0.4)
    p.add_argument("--density", type=float, default=0.10, help="densité des arêtes top-|z| par sujet")
    p.add_argument("--input_norm", choices=["site", "none"], default="site",
                   help="standardisation de chaque connexion par site (stats du train du site ; holdout : "
                        "ses propres données non étiquetées)")
    p.add_argument("--conv", choices=BACKBONES, default="gcn",
                   help="gcn | gin | gat (attention sur les arêtes) | bnt (Brain Network Transformer simplifié) | "
                        "mamba (Graph-Mamba bidirectionnel : GCN local + SSM sélectif sur les nœuds triés par degré)")
    p.add_argument("--heads", type=int, default=4, help="têtes d'attention (gat, bnt)")
    p.add_argument("--ssm_state", type=int, default=16, help="dimension d'état du SSM (mamba)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--readout", choices=["roi", "pool"], default="roi",
                   help="roi : readout ordonné selon l'atlas (défaut) ; pool : attention + moyenne (ancien)")
    # entraînement
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min_epochs", type=int, default=10, help="époques avant d'activer l'early stopping")
    p.add_argument("--es_metric", choices=["auc", "ba"], default="auc")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--methods", default=",".join(ALL_METHODS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quick", action="store_true", help="exécution courte pour tester le code")
    p.add_argument("--refit", action="store_true",
                   help="après sélection (early stopping sur la validation), réentraîne sur train+validation "
                        "avec le nombre d'époques retenu par site ; le test n'est jamais touché")
    p.add_argument("--norefit", action="store_true",
                   help="annule --refit (protocole des auteurs de FORGE : un modèle, early stopping sur la validation)")
    p.add_argument("--ens", type=int, default=1, help="ensemble de K initialisations (probabilités moyennées)")
    # baselines
    p.add_argument("--buffer", type=int, default=256, help="budget mémoire (sujets) pour ER/DERPP")
    p.add_argument("--ewc_lambda", type=float, default=100.0)
    p.add_argument("--lwf_lambda", type=float, default=1.0)
    p.add_argument("--lwf_T", type=float, default=2.0)
    p.add_argument("--der_alpha", type=float, default=0.5)
    p.add_argument("--der_beta", type=float, default=0.5)
    p.add_argument("--twp_lambda", type=float, default=100.0)
    p.add_argument("--twp_beta", type=float, default=0.1, help="poids du terme topologique dans l'importance TWP")
    # FORGE-lite (réimplémentation ; valeurs de lambda prises dans les grilles de Chen & Yu, CVPR 2026)
    p.add_argument("--forge_l1", type=float, default=0.25, help="CE sur les graphes générés rejoués")
    p.add_argument("--forge_l2", type=float, default=0.30, help="distillation des logits")
    p.add_argument("--forge_l3", type=float, default=0.15, help="distillation du readout")
    p.add_argument("--forge_scale", type=float, default=1.0)
    p.add_argument("--vae_epochs", type=int, default=300)
    p.add_argument("--vae_latent", type=int, default=32)
    p.add_argument("--vae_rank", type=int, default=8)
    # SAIL
    p.add_argument("--lam_rep", type=float, default=1.0)
    p.add_argument("--lam_inv", type=float, default=1.0)
    p.add_argument("--lam_feat", type=float, default=1.0)
    p.add_argument("--lam_lwf", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=1.0, help="sensibilité des poids au décalage")
    p.add_argument("--proto_shrink", type=float, default=0.5)
    p.add_argument("--proto_kmin", type=int, default=5, help="sujets min. par (site, classe) pour un prototype")
    p.add_argument("--shift_dim", type=int, default=32)
    p.add_argument("--sail_scale", type=float, default=1.0, help="facteur commun des poids de rétention SAIL")
    # SAIL-G : mémoire générative sans entraînement (gaussiennes de bas rang dans l'espace d'entrée)
    p.add_argument("--gen_rank", type=int, default=8, help="rang k des gaussiennes par (site, classe)")
    p.add_argument("--gen_nmin", type=int, default=10, help="sujets minimum par (site, classe) pour un générateur")
    p.add_argument("--gen_pool", type=int, default=256, help="graphes synthétiques régénérés par ancien site")
    p.add_argument("--lam_gen", type=float, default=1.0, help="poids du replay génératif")
    p.add_argument("--alloc_temp", type=float, default=0.25, help="température de l'allocation (Thompson)")
    p.add_argument("--alloc_sd", type=float, default=0.3, help="incertitude a priori de la perte par site")
    # sélection d'hyperparamètres sans fuite (validation uniquement, graine dédiée)
    p.add_argument("--tune", action="store_true", help="grille d'hyperparamètres avant les exécutions finales")
    p.add_argument("--override_conv", default="", choices=[""] + BACKBONES,
                   help="analyse secondaire : remplace l'encodeur retenu (mêmes autres hyperparamètres)")
    p.add_argument("--tune_convs", default="gcn,gin,gat",
                   help="encodeurs mis en concurrence lors de --tune (choix sur la validation de JOINT)")
    p.add_argument("--tune_conns", default="pearson",
                   help="représentations de connectivité mises en concurrence lors de --tune")
    p.add_argument("--tune_seeds", default="99,98,97,96,95",
                   help="graines de split dédiées à la sélection (critère moyenné sur ces graines)")
    p.add_argument("--forge_task_epochs", type=int, default=0,
                   help="FORGE officiel : époques max par site (0 = valeur des auteurs, 200) ; pour les tests")
    p.add_argument("--forge_vae_epochs", type=int, default=0,
                   help="FORGE officiel : époques du FCM-VAE (0 = valeur des auteurs, 100) ; pour les tests")
    p.add_argument("--retune", default="",
                   help="méthodes à re-sélectionner avec leur grille élargie (ex. DERPP,EWC), encodeur et autres "
                        "méthodes inchangés ; leurs exécutions précédentes sont archivées puis refaites")
    p.add_argument("--bb_grid", default="",
                   help='grille d\'encodeur élargie (JSON), ex. {"wd":[5e-4,1e-2],"dropout":[0.3,0.5],"density":[0.1,0.2]} ; '
                        "clés absentes = BACKBONE_GRID par défaut ; sélection sur la validation uniquement")
    p.add_argument("--no_tune_backbone", action="store_true",
                   help="ne pas sélectionner weight decay / dropout / taille du GNN avec --tune")
    p.add_argument("--params", default="", help="JSON des hyperparamètres retenus (défaut : <out>/tuned_params.json)")
    # parse_known_args : ignore les arguments ajoutés par Jupyter/Colab (ex. « -f kernel.json »)
    a, unknown = p.parse_known_args(argv)
    unknown = [u for u in unknown if not (u == "-f" or u.endswith(".json"))]
    if unknown:
        raise SystemExit(f"Arguments non reconnus : {unknown}")
    if a.quick:
        a.epochs, a.patience, a.min_epochs, a.n_orders, a.seeds = 25, 5, 5, 2, "0,1"
    if a.protocol == "forge":   # réplication du cadre de Chen & Yu (CVPR 2026), early stopping ajouté
        a.seq_sites, a.max_seq_sites, a.holdout_sites = "auto", 5, "none"
        a.test_frac, a.val_frac = 0.30, 0.07
        a.adj, a.tau, a.conv, a.conn, a.buffer = "threshold", 0.4, "gcn", "pearson", 256
        if a.n_orders == 5:
            a.n_orders = 20
    if not a.out:
        a.out = "/content/drive/MyDrive/SAIL_runs" if a.data_dir.startswith("/content/drive") else "sail_runs"
    a.cache = a.cache or os.path.join(a.out, f"fc_cache_{a.dataset}_{a.roi_start}_{a.roi_end}.npz")
    if a.dataset != "restmdd":  # les listes de sites par défaut sont propres à REST-meta-MDD
        if a.seq_sites == "20,25,8,15,1":
            a.seq_sites = "auto"
        if a.holdout_sites == "21,22,16,18":
            a.holdout_sites = "auto"
    a.params = a.params or os.path.join(a.out, "tuned_params.json")
    a.methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    for m in a.methods:
        if m not in ALL_METHODS:
            raise ValueError(f"Méthode inconnue : {m}. Choix : {ALL_METHODS}")
    a.seeds = [int(s) for s in a.seeds.split(",")]
    a.tune_seeds = [int(s) for s in str(a.tune_seeds).split(",") if s.strip()]
    if a.norefit:
        a.refit = False
    a.tune_convs = [c.strip() for c in str(a.tune_convs).split(",") if c.strip()]
    a.tune_conns = [c.strip() for c in str(a.tune_conns).split(",") if c.strip()]
    a.ens = max(1, int(a.ens))
    bad = [c for c in a.tune_convs if c not in BACKBONES]
    if bad:
        raise SystemExit(f"--tune_convs : encodeurs inconnus {bad} (choix : {BACKBONES})")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
