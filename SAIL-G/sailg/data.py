"""Chargement des données (REST-meta-MDD, ABIDE, connectivité précalculée), contrôle qualité, cache vérifié.

Partie du pipeline SAIL-CGL v6.3 (code identique au fichier unique utilisé pour l'article)."""
import glob
import hashlib
import inspect
import json
import os
import re
import time
import numpy as np
import pandas as pd
from scipy import io as sio
from .config import CODE_VERSION

# =============================================================================
# 01  CHARGEMENT REST-meta-MDD
# =============================================================================
ID_RE = re.compile(r"(S(\d+)-([12])-(\d+))")  # S<site>-<1=MDD|2=HC>-<numéro>


def load_mat_array(path):
    """Retourne la matrice ROISignals (ou le plus grand tableau 2D) d'un .mat (v5 ou v7.3)."""
    try:
        m = sio.loadmat(path)
        keys = [k for k in m if not k.startswith("__")]
        if "ROISignals" in m:
            return np.asarray(m["ROISignals"], dtype=np.float64)
        cands = [k for k in keys if isinstance(m[k], np.ndarray) and m[k].ndim == 2]
        key = max(cands, key=lambda k: m[k].size)
        return np.asarray(m[key], dtype=np.float64)
    except NotImplementedError:  # MATLAB v7.3 -> HDF5
        import h5py
        with h5py.File(path, "r") as f:
            key = "ROISignals" if "ROISignals" in f else max(
                [k for k in f.keys() if len(f[k].shape) == 2], key=lambda k: np.prod(f[k].shape))
            return np.asarray(f[key], dtype=np.float64).T


def extract_rois(arr, start, end):
    """Retourne les séries temps x ROI (gère les deux orientations possibles)."""
    if arr.shape[1] >= end:
        return arr[:, start:end]
    if arr.shape[0] >= end:
        return arr.T[:, start:end]
    raise ValueError(f"Tableau {arr.shape} trop petit pour les colonnes {start}:{end}")


def fc_from_timeseries(ts):
    """Pearson -> Fisher z ; ROI à variance nulle mises à 0. Retourne (z, fraction de ROI mauvaises)."""
    ts = ts - ts.mean(0, keepdims=True)
    sd = ts.std(0)
    bad = sd < 1e-8
    ts = ts / np.where(bad, 1.0, sd)
    r = (ts.T @ ts) / ts.shape[0]
    r[bad, :] = 0.0
    r[:, bad] = 0.0
    np.fill_diagonal(r, 0.0)
    z = np.arctanh(np.clip(r, -0.999, 0.999))
    return z.astype(np.float32), float(bad.mean())


def make_synthetic(out_dir, n_sites=8, n_rois=140, n_tp=180, seed=123):
    """Crée des fichiers ROISignals_S<site>-<1|2>-<num>.mat imitant REST-meta-MDD
    (effet maladie sur un bloc de ROI + effet scanner propre à chaque site)."""
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    k = 12
    W0 = rng.normal(0, 1, (n_rois, k))
    shared_block = np.arange(0, 6)                                     # effet maladie commun à tous les sites
    sizes = rng.integers(45, 130, n_sites)
    for s in range(1, n_sites + 1):
        site_mix = rng.normal(0, 0.8 + 0.2 * s, (n_rois, 3))         # facteurs « scanner » propres au site
        site_noise = 0.8 + 0.4 * rng.random()
        site_block = 10 + 6 * (s % 4) + np.arange(6)                  # effet maladie propre au site (hétérogénéité)
        n = int(sizes[s - 1])
        for j in range(n):
            label = 1 if rng.random() < 0.55 else 2
            W = W0 + rng.normal(0, 0.5, W0.shape)
            if label == 1:
                W[shared_block, 0] += 0.9                             # hyper-connectivité partagée (faible)
                W[site_block, 1] += 0.9                               # hyper-connectivité spécifique au site
            Fz = rng.normal(0, 1, (n_tp, k))
            Fs = rng.normal(0, 1, (n_tp, 3))
            ts = Fz @ W.T + Fs @ site_mix.T + rng.normal(0, site_noise, (n_tp, n_rois))
            sid = f"S{s}-{label}-{j + 1:04d}"
            sio.savemat(os.path.join(out_dir, f"ROISignals_{sid}.mat"), {"ROISignals": ts})
    return out_dir


def load_signals(path):
    """.mat (ROISignals / plus grand tableau 2D) ou texte (.1D, .txt, .csv, .tsv) -> tableau 2D."""
    if path.endswith(".mat"):
        return load_mat_array(path)
    try:
        return np.loadtxt(path, comments="#", delimiter="," if path.endswith(".csv") else None, ndmin=2)
    except ValueError:  # ligne d'en-tête sans '#'
        return np.loadtxt(path, skiprows=1, delimiter="," if path.endswith(".csv") else None, ndmin=2)


def _site_codes(names, out_dir):
    """Noms de sites (texte) -> entiers 1..K, sauvegardés dans site_map.json."""
    uniq = sorted({str(n) for n in names})
    codes = {n: i + 1 for i, n in enumerate(uniq)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "site_map.json"), "w") as f:
        json.dump(codes, f, indent=2, ensure_ascii=False)
    return codes


def list_subjects(args):
    """Liste uniforme des sujets : dicts {sid, site (int), y (1 = patient, 0 = témoin), path}."""
    recs = []
    if args.dataset == "restmdd":
        for f in sorted(glob.glob(os.path.join(args.data_dir, "**", "*.mat"), recursive=True)):
            m = ID_RE.search(os.path.basename(f))
            if m:
                recs.append(dict(sid=m.group(1), site=int(m.group(2)), y=1 if m.group(3) == "1" else 0, path=f))
    elif args.dataset == "abide":
        # ABIDE Preprocessed (PCP) : <FILE_ID>_rois_<atlas>.1D + CSV phénotypique (FILE_ID, SITE_ID, DX_GROUP)
        files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*_rois_*.1D"), recursive=True))
        ph_path = args.pheno if args.pheno not in ("auto", "") else next(
            iter(sorted(glob.glob(os.path.join(args.data_dir, "**", "*henotypic*.csv"), recursive=True))), "")
        if not ph_path:
            raise FileNotFoundError("ABIDE : CSV phénotypique introuvable (--pheno)")
        ph = pd.read_csv(ph_path)
        ph["FILE_ID"] = ph["FILE_ID"].astype(str)
        ph = ph[ph["FILE_ID"] != "no_filename"].drop_duplicates("FILE_ID").set_index("FILE_ID", drop=False)
        codes = _site_codes(ph["SITE_ID"], args.out)
        for f in files:
            fid = os.path.basename(f).split("_rois_")[0]
            if fid in ph.index:
                r = ph.loc[fid]
                recs.append(dict(sid=fid, site=codes[str(r["SITE_ID"])], y=1 if int(r["DX_GROUP"]) == 1 else 0, path=f))
    else:  # manifest
        mf = pd.read_csv(args.manifest)
        missing = {"path", "site", "label"} - set(mf.columns)
        if missing:
            raise ValueError(f"Manifeste : colonnes manquantes {missing}")
        codes = _site_codes(mf["site"], args.out)
        base = os.path.dirname(os.path.abspath(args.manifest))
        for i, r in mf.iterrows():
            lab = int(r["label"])
            if lab not in (0, 1):
                raise ValueError(f"Manifeste ligne {i} : label doit valoir 0 ou 1")
            p = r["path"] if os.path.isabs(str(r["path"])) else os.path.join(base, str(r["path"]))
            recs.append(dict(sid=str(r["id"]) if "id" in mf.columns else os.path.basename(p),
                             site=codes[str(r["site"])], y=lab, path=p))
    if not recs:
        raise FileNotFoundError(f"Aucun sujet reconnu ({args.dataset}) dans {args.data_dir or args.manifest}")
    return recs


FC_VERSION = "pearson_fisherz_v1"


def _pipeline_sha1():
    """Empreinte du CODE de prétraitement (lecture, extraction des ROI, FC Pearson -> Fisher z)."""
    src = "".join(inspect.getsource(f) for f in (load_mat_array, load_signals, extract_rois, fc_from_timeseries))
    return hashlib.sha1(src.encode()).hexdigest()


IO_ERRNOS = (5, 107, 116)   # EIO, ENOTCONN (« Transport endpoint is not connected »), ESTALE : Drive décroché


def _remount_drive():
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
        return True
    except Exception as e:   # hors Colab
        print(f"[io] remontage de Drive impossible ({e})")
        return False


def io_retry(fn, *a, tries=4, **k):
    """Lecture robuste sur Google Drive : en cas de déconnexion du montage, remonte Drive et réessaie.
    Après plusieurs échecs : arrêt explicite (jamais de sujet écarté en silence)."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except OSError as e:
            if getattr(e, "errno", None) not in IO_ERRNOS or i == tries - 1:
                if getattr(e, "errno", None) in IO_ERRNOS:
                    raise SystemExit(f"[io] Google Drive inaccessible après {tries} tentatives ({e}) : "
                                     f"relancer la cellule (la reprise est automatique).")
                raise
            print(f"[io] Drive déconnecté ({e}) : remontage et nouvel essai {i + 2}/{tries}…")
            time.sleep(5 * (i + 1))
            _remount_drive()
            time.sleep(5)


def _sha256_file(path):
    fh = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            fh.update(chunk)
    return fh.hexdigest()


def _manifest_spec(args, recs, prev_files=None, n_rehash=100):
    """Provenance du cache : paramètres de construction, code de prétraitement, SHA-256 du CONTENU de
    chaque fichier source. Les FC sont calculées sujet par sujet, sans aucune transformation ajustée sur
    plusieurs sujets : le cache ne contient donc aucune information issue des splits.
    prev_files (manifeste existant) : l'empreinte d'un fichier dont la taille et la date de modification
    n'ont pas changé est reprise ; tout fichier modifié ET n_rehash fichiers tirés au hasard sont
    re-hachés (contrôle du contenu). Renvoie (spec, files)."""
    t0 = time.time()
    rng = np.random.default_rng()
    names = sorted(recs, key=lambda r: os.path.basename(r["path"]))
    check = set(rng.choice(len(names), min(n_rehash, len(names)), replace=False).tolist()) if prev_files else set()
    files, n_hashed, h = {}, 0, hashlib.sha256()
    for i, r in enumerate(names):
        nm = os.path.basename(r["path"])
        st = io_retry(os.stat, r["path"])
        meta = [int(st.st_size), int(st.st_mtime)]
        old = (prev_files or {}).get(nm)
        if old is not None and old[:2] == meta and i not in check:
            sha = old[2]
        else:
            sha = io_retry(_sha256_file, r["path"])
            n_hashed += 1
            if old is not None and old[2] != sha:
                raise SystemExit(f"[data] le contenu de {nm} a changé depuis la construction du cache -> "
                                 f"indiquer un nouveau --cache pour le reconstruire.")
        files[nm] = meta + [sha]
        h.update(f"{nm}:{sha}\n".encode())
    print(f"[data] empreinte SHA-256 du contenu de {len(recs)} fichiers ({n_hashed} re-hachés, "
          f"{time.time() - t0:.0f} s)")
    spec = dict(dataset=args.dataset, roi_start=int(args.roi_start), roi_end=int(args.roi_end),
                min_tp=int(args.min_tp), max_bad_roi=float(args.max_bad_roi),
                exclude_sites=",".join(sorted(x.strip() for x in str(args.exclude_sites).split(",") if x.strip())),
                fc_version=FC_VERSION, pipeline_sha1=_pipeline_sha1(), n_files=len(recs),
                files_sha256=h.hexdigest())
    return spec, files


def _ids_sha1(ids):
    return hashlib.sha1("\n".join(sorted(str(i) for i in ids)).encode()).hexdigest()


def _lib_versions():
    import scipy
    return dict(numpy=np.__version__, scipy=scipy.__version__)


def _spot_check(args, d, recs, n):
    """Recalcule n sujets du cache depuis les fichiers bruts et compare (tolérance 1e-4)."""
    path = {str(r["sid"]): r["path"] for r in recs}
    ids = [str(i) for i in d["ids"]]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), min(n, len(ids)), replace=False)
    worst = 0.0
    for i in pick:
        raw = io_retry(load_signals, path[ids[i]])
        if args.dataset == "restmdd" and getattr(args, "atlas_check", "off") == "strict" and raw.shape[1] != 1833:
            raise SystemExit(f"[atlas] {os.path.basename(path[ids[i]])} : tableau {raw.shape}, attendu temps x 1833 ROI "
                             f"(ROISignals de REST-meta-MDD) -> orientation ou format inattendu, arrêt.")
        ts = extract_rois(raw, args.roi_start, args.roi_end)
        z, _ = fc_from_timeseries(ts)
        worst = max(worst, float(np.max(np.abs(z - d["fc"][i]))))
    return len(pick), worst


def _check_cache(args, d):
    """Le cache n'est réutilisé que s'il correspond exactement aux paramètres de construction et aux
    fichiers présents (manifeste JSON à côté du cache). Cache v5 sans manifeste : les identifiants du
    cache doivent tous exister dans le dossier de données ; le manifeste est alors écrit (legacy=True)."""
    mpath = args.cache + ".manifest.json"
    try:
        recs = list_subjects(args)
    except Exception as e:
        raise SystemExit(f"[data] dossier de données illisible ({e}) : provenance du cache non vérifiable -> arrêt.")
    if not recs:
        raise SystemExit(f"[data] aucun fichier source dans {args.data_dir} : provenance du cache non vérifiable "
                         f"-> arrêt (vérifier --data_dir et le montage de Drive).")
    man = None
    if os.path.exists(mpath):
        with open(mpath) as f:
            man = json.load(f)
    spec, files = _manifest_spec(args, recs, (man or {}).get("files"))
    listed = {str(r["sid"]) for r in recs}
    ids = {str(i) for i in d["ids"]}
    miss = ids - listed
    if miss:
        raise SystemExit(f"[data] {len(miss)} identifiants du cache absents du dossier (ex. {sorted(miss)[:3]}) : "
                         f"reconstruire le cache.")
    if man is not None:
        if man.get("legacy") and not args.allow_legacy_cache:
            raise SystemExit("[data] cache antérieur à v6 (provenance non vérifiable) : refusé. Indiquer un nouveau "
                             "--cache pour le reconstruire depuis les fichiers bruts (ou --allow_legacy_cache).")
        keys = [k for k in spec if not (man.get("legacy") and k in ("pipeline_sha1", "files_sha256"))]
        bad = {k: (man.get(k), spec[k]) for k in keys if man.get(k) != spec[k]}
        if not man.get("legacy") and man.get("ids_sha1") != _ids_sha1(d["ids"]):
            bad["ids_sha1"] = "sujets du cache différents de ceux du manifeste"
        if bad:
            raise SystemExit(f"[data] cache incompatible avec la configuration ou les fichiers ({list(bad)}). "
                             f"Indiquer un nouveau --cache pour le reconstruire.")
        if man.get("libs") and man["libs"] != _lib_versions():
            print(f"[data][warn] versions des bibliothèques différentes de la construction du cache "
                  f"({man['libs']} -> {_lib_versions()}) ; contrôle numérique par recalcul ci-dessous")
        n, worst = _spot_check(args, d, recs, args.cache_spot)
        if worst > 1e-4:
            raise SystemExit(f"[data] recalcul de contrôle : écart {worst:.2e} sur {n} sujets -> cache invalide.")
        print(f"[data] manifeste du cache vérifié ; {n} sujets recalculés depuis les fichiers bruts "
              f"(écart max {worst:.1e})")
        if man.get("files") != files:          # empreintes par fichier (vérifiées) mémorisées pour la suite
            man["files"] = files
            tmp = mpath + ".tmp"
            with open(tmp, "w") as f:
                json.dump(man, f)
            os.replace(tmp, mpath)
        return
    if not args.allow_legacy_cache:
        raise SystemExit("[data] cache sans manifeste (antérieur à v6) : sa provenance ne peut pas être établie. "
                         "Indiquer un nouveau --cache : il sera reconstruit depuis les fichiers bruts avec "
                         "manifeste (ou --allow_legacy_cache pour l'accepter après contrôle par échantillon).")
    n, worst = _spot_check(args, d, recs, max(args.cache_spot, 100))
    if worst > 1e-4:
        raise SystemExit(f"[data] cache ancien : écart {worst:.2e} au recalcul de {n} sujets -> refusé.")
    with open(mpath, "w") as f:
        json.dump(dict(spec, n_subjects=int(len(ids)), legacy=True, spot_checked=n), f)
    print(f"[data][warn] cache ancien accepté (--allow_legacy_cache) après recalcul de {n} sujets "
          f"(écart max {worst:.1e}) ; provenance complète NON établie -> manifeste legacy -> {mpath}")


def atlas_check(fc, args, out_dir):
    """Contrôle anatomique de l'atlas AAL-116 À PARTIR DES DONNÉES : dans AAL, les régions 1-108 sont
    rangées par paires gauche/droite (Precentral_L, Precentral_R, ...) et 109-116 = vermis. La
    connectivité homotopique (région gauche <-> même région droite) est l'une des plus fortes du
    connectome. Si les colonnes 0:116 sont bien AAL, (a) les paires (2k, 2k+1) ont une connectivité
    moyenne nettement supérieure aux autres paires et aux paires décalées (2k+1, 2k+2), et (b) pour
    une forte proportion de régions, le partenaire le plus connecté est l'homologue controlatéral."""
    n = fc.shape[1]
    if args.dataset not in ("restmdd", "abide") or n != 116 or args.atlas_check == "off":   # ABIDE rois_aal : même ordre AAL
        return None
    M = np.mean(fc[: min(len(fc), 500)], 0).astype(np.float64)   # FC moyenne (Fisher z)
    k = np.arange(54)
    homo = M[2 * k, 2 * k + 1]
    shifted = M[2 * k[:-1] + 1, 2 * k[:-1] + 2]
    mask = ~np.eye(n, dtype=bool)
    mask[2 * k, 2 * k + 1] = mask[2 * k + 1, 2 * k] = False
    others = M[:108, :108][mask[:108, :108]]
    Md = M.copy()
    np.fill_diagonal(Md, -np.inf)
    partner = np.where(np.arange(108) % 2 == 0, np.arange(108) + 1, np.arange(108) - 1)
    frac_top = float(np.mean(np.argmax(Md[:108], 1) == partner))
    res = dict(homotopic_mean_z=float(homo.mean()), shifted_mean_z=float(shifted.mean()),
               others_mean_z=float(others.mean()), frac_strongest_is_homologue=frac_top,
               n_subjects=int(min(len(fc), 500)))
    # critère : homotopique > décalé (+0,1) ET > autres paires (+0,2) ; un décalage d'une colonne ou un autre
    # atlas inverserait ou effacerait ce contraste. frac_top est rapporté à titre descriptif.
    ok = res["homotopic_mean_z"] > res["shifted_mean_z"] + 0.1 and res["homotopic_mean_z"] > res["others_mean_z"] + 0.2
    res["passed"] = bool(ok)
    with open(os.path.join(out_dir, "atlas_check.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[atlas] colonnes {args.roi_start}:{args.roi_end} : connectivité homotopique z={res['homotopic_mean_z']:.3f} "
          f"vs paires décalées {res['shifted_mean_z']:.3f} vs autres {res['others_mean_z']:.3f} ; "
          f"homologue = partenaire le plus fort pour {100 * frac_top:.0f} % des régions -> "
          + ("structure AAL (paires gauche/droite) CONFIRMÉE" if ok else "structure AAL NON retrouvée"))
    if not ok and args.atlas_check == "strict":
        raise SystemExit("[atlas] les colonnes utilisées ne présentent pas la structure gauche/droite d'AAL-116 : "
                         "vérifier --roi_start/--roi_end avant toute expérience.")
    return res


def build_dataset(args):
    if args.dataset == "fcnpz":   # connectivité déjà calculée (ex. SRPBS) : lecture + vérification d'intégrité
        def _load():
            with np.load(args.fc_npz, allow_pickle=True) as z:   # ids : tableau objet possible (fichier produit par le module 1)
                return {k: z[k] for k in z.files}
        d = io_retry(_load)
        d = dict(fc=d["fc"].astype(np.float32), y=d["y"].astype(np.int64), site=d["site"].astype(np.int64),
                 ids=d["ids"].astype(str))
        mpath = os.path.join(os.path.dirname(args.fc_npz), "manifest.json")
        if os.path.exists(mpath):
            man = json.load(open(mpath))
            sha = hashlib.sha256(d["fc"].tobytes()).hexdigest()
            if man.get("sha256") and man["sha256"] != sha:
                raise SystemExit(f"[data] {args.fc_npz} : empreinte SHA-256 différente du manifeste -> fichier modifié")
            print(f"[data] intégrité vérifiée (SHA-256 = manifeste) ; source : {man.get('source')} ; atlas : {man.get('atlas')}")
        assert d["fc"].ndim == 3 and d["fc"].shape[1] == d["fc"].shape[2], "fc doit être [N, R, R]"
        assert np.isfinite(d["fc"]).all(), "valeurs non finies dans fc"
        assert len(set(d["ids"].tolist())) == len(d["ids"]), "identifiants en double"
        print(f"[data] {len(d['ids'])} sujets, {d['fc'].shape[1]} régions, sites {sorted(set(d['site'].tolist()))} "
              f"(fcnpz : {args.fc_npz})")
        return d
    if os.path.exists(args.cache):
        def _load():   # lecture COMPLÈTE en mémoire (un fichier .npz resté ouvert devient invalide si Drive
            with np.load(args.cache, allow_pickle=True) as z:   # est remonté pendant les vérifications)
                return {k: z[k] for k in z.files}
        d = io_retry(_load)
        print(f"[data] cache chargé : {args.cache} ({d['fc'].shape[0]} sujets)")
        if not getattr(args, "synthetic", False):
            _check_cache(args, d)
        return d
    recs = list_subjects(args)
    excluded = {int(s) for s in args.exclude_sites.split(",") if s.strip()}
    fcs, sites, ys, ids, log = [], [], [], [], []
    seen, hashes = set(), {}
    print(f"[data] {len(recs)} sujets trouvés ({args.dataset}) ; lecture (la 1re fois sur Drive : quelques minutes)…")
    for fi, rec in enumerate(recs):
        sid, site, lab, f = rec["sid"], rec["site"], rec["y"], rec["path"]
        if sid in seen or site in excluded:
            continue
        if fi % 200 == 0:
            print(f"[data]   {fi}/{len(recs)}")
        try:
            raw = io_retry(load_signals, f)
            if not fcs and not log:  # diagnostic du format sur le premier fichier
                print(f"[data] format du 1er fichier ({sid}) : {raw.shape} -> colonnes "
                      f"{args.roi_start}:{args.roi_end} utilisées comme atlas (vérifier que c'est le bon atlas)")
            ts = extract_rois(raw, args.roi_start, args.roi_end)
        except Exception as e:  # fichier illisible
            log.append(dict(id=sid, site=site, kept=False, reason=f"lecture: {e}"))
            continue
        n_tp = ts.shape[0]
        if n_tp < args.min_tp:
            log.append(dict(id=sid, site=site, kept=False, reason=f"n_tp={n_tp}"))
            continue
        z, bad = fc_from_timeseries(ts)
        if bad > args.max_bad_roi:
            log.append(dict(id=sid, site=site, kept=False, reason=f"bad_roi={bad:.3f}"))
            continue
        # doublons : même matrice FC (au flottant près) sous deux identifiants -> fuite entre sites
        key = hashlib.sha256(np.round(z, 4).tobytes()).hexdigest()
        if key in hashes:
            log.append(dict(id=sid, site=site, kept=False, reason=f"doublon de {hashes[key]}"))
            continue
        hashes[key] = sid
        seen.add(sid)
        fcs.append(z)
        sites.append(site)
        ys.append(lab)  # 1 = patient (MDD/TSA/...), 0 = témoin
        ids.append(sid)
        log.append(dict(id=sid, site=site, label=lab, n_tp=n_tp, bad_roi=bad, kept=True, reason=""))
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(log).to_csv(os.path.join(args.out, "qc_log.csv"), index=False)
    d = dict(fc=np.stack(fcs), site=np.array(sites), y=np.array(ys), ids=np.array(ids))
    os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
    np.savez_compressed(args.cache, **d)
    with open(args.cache + ".manifest.json", "w") as f:
        spec, files = _manifest_spec(args, recs)
        json.dump(dict(spec, files=files, n_subjects=int(len(ids)), ids_sha1=_ids_sha1(ids), legacy=False,
                       libs=_lib_versions(), code_version=CODE_VERSION,
                       built=time.strftime("%Y-%m-%d %H:%M")), f)
    n_dup = sum(1 for r in log if str(r.get("reason", "")).startswith("doublon"))
    print(f"[data] {len(ids)} sujets retenus / {len(log)} lus ; doublons écartés : {n_dup} ; cache -> {args.cache}")
    return d


def mount_drive_if_needed(path):
    """Monte Google Drive sous Colab si le chemin y pointe et qu'il n'est pas encore monté.
    Fonctionne avec %run ou un import dans le notebook ; avec « !python » (sous-processus),
    Colab refuse le montage : il faut alors exécuter drive.mount dans une cellule avant."""
    if not path.startswith("/content/drive") or os.path.isdir("/content/drive/MyDrive"):
        return
    err = None
    try:
        from google.colab import drive
    except Exception as e:
        drive, err = None, e
    for force in (False, True):                 # 1) montage simple  2) remontage forcé
        if drive is None or os.path.isdir("/content/drive/MyDrive"):
            break
        try:
            drive.mount("/content/drive", force_remount=force)
        except Exception as e:
            err = e
            time.sleep(3)
    if not os.path.isdir("/content/drive/MyDrive"):
        e = err
        raise RuntimeError(
            f"Montage de Google Drive refusé par Colab ({e}). Causes habituelles :\n"
            "  - toutes les autorisations n'ont pas été cochées dans la fenêtre Google (cliquer « Tout sélectionner ») ;\n"
            "  - mauvais compte Google choisi (prendre celui qui contient REST-META-MDD) ;\n"
            "  - fenêtre de connexion bloquée ou expirée (autoriser les pop-ups pour colab.research.google.com).\n"
            "Solution : Exécution > Déconnecter et supprimer l'environnement d'exécution, puis dans une cellule séparée :\n"
            "    from google.colab import drive; drive.mount('/content/drive', force_remount=True)\n"
            "et relancer ce script une fois « Mounted at /content/drive » affiché.") from None
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Drive monté, mais le dossier {path} est introuvable.")


def find_pheno(args):
    """'auto' : premier fichier *Phenotypic*.xlsx/.xls/.csv trouvé dans data_dir."""
    if args.pheno != "auto":
        return args.pheno
    for pat in ("*Phenotypic*.xlsx", "*Phenotypic*.xls", "*Phenotypic*.csv", "*henotyp*.*"):
        hits = sorted(glob.glob(os.path.join(args.data_dir, pat)))
        if hits:
            print(f"[pheno] fichier phénotypique détecté : {os.path.basename(hits[0])}")
            return hits[0]
    print("[pheno] aucun fichier phénotypique trouvé (table démographique réduite)")
    return ""


def read_pheno(path):
    """Lit toutes les feuilles d'un classeur (REST-meta-MDD sépare patients et témoins)."""
    if path.endswith(("xlsx", "xls")):
        sheets = pd.read_excel(path, sheet_name=None)
        frames = [df for df in sheets.values() if len(df)]
        return pd.concat(frames, ignore_index=True, sort=False)
    return pd.read_csv(path)


def demographics(data, pheno_path, out_dir):
    df = pd.DataFrame(dict(id=data["ids"], site=data["site"], y=data["y"]))
    if pheno_path and os.path.exists(pheno_path):
        ph = read_pheno(pheno_path)
        idcol = next((c for c in ph.columns if ph[c].astype(str).str.match(ID_RE.pattern).any()), None)
        if idcol is not None:
            ph = ph.rename(columns={idcol: "id"})
            ph["id"] = ph["id"].astype(str).str.extract(ID_RE.pattern)[0]
            df = df.merge(ph, on="id", how="left")
    agg = {"n": ("id", "size"), "n_MDD": ("y", "sum")}
    age = next((c for c in df.columns if c.lower().startswith("age")), None)
    sex = next((c for c in df.columns if c.lower().startswith("sex")), None)
    if age:
        agg["age_mean"] = (age, "mean")
        agg["age_sd"] = (age, "std")
    if sex:
        agg["sex_code1"] = (sex, lambda s: int((s == 1).sum()))
        agg["sex_code2"] = (sex, lambda s: int((s == 2).sum()))
    tab = df.groupby("site").agg(**agg).reset_index()
    tab["n_HC"] = tab["n"] - tab["n_MDD"]
    tab.to_csv(os.path.join(out_dir, "demographics_by_site.csv"), index=False)
    return tab
