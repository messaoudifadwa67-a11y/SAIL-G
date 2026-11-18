"""Racine des données et des résultats.

Par défaut : Google Drive monté dans Colab (/content/drive/MyDrive).
Ailleurs : définir la variable d'environnement SAILG_ROOT (ex. export SAILG_ROOT=$HOME/sailg_data).
"""
import os


def drive_root():
    root = os.environ.get("SAILG_ROOT")
    if root:
        return root.rstrip("/")
    try:
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
    except ImportError:
        raise SystemExit("Hors Colab : définir SAILG_ROOT (dossier contenant les données et les résultats).")
    return "/content/drive/MyDrive"
