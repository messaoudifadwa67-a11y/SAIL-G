"""Tests rapides sur données synthétiques (aucune donnée réelle nécessaire) : pytest tests/"""
import os, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(args, tmp):
    cmd = [sys.executable, "-m", "sailg", "--synthetic", "--atlas_check", "off", "--out", str(tmp)] + args
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)


def test_selftest(tmp_path):
    """Les 23 tests du protocole (fuite de données, invariance au lot, statistiques, mutations) passent."""
    r = _run(["--selftest"], tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = pd.read_csv(tmp_path / "selftest.csv")
    assert st["ok"].all(), st[~st["ok"]]


def test_quick_run(tmp_path):
    """Une exécution courte de FT et SAIL-G produit runs.csv sans fuite de données."""
    r = _run(["--quick", "--methods", "FT,SAIL-G", "--seeds", "0", "--n_orders", "1"], tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    runs = pd.read_csv(tmp_path / "runs.csv")
    assert set(runs["method"]) >= {"FT", "SAIL-G"}
    if "AUDIT_LEAK" in runs:
        assert (runs["AUDIT_LEAK"].fillna(0) == 0).all()
