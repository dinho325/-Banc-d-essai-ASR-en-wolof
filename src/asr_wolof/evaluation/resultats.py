"""Assemble prédictions et manifeste, puis calcule les tableaux de résultats.

Une ligne de résultats par (modèle, condition, source, catégorie, normalisation). La source
« fleurs » et la source « groupe » sont toujours séparées : FLEURS est peut-être connu de Kiriku.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .metriques import calculer_metriques, comparer_bootstrap, facteur_temps_reel, intervalle_bootstrap
from .normalisation import obtenir

COLONNES_PREDICTIONS = ["id", "condition", "model", "hypothesis", "audio_duration_s", "inference_time_s", "device"]
ORDRE_MODELES = ("whisper", "mms", "kiriku")
TOUT = "tout"


def lire_manifeste(chemin: Path) -> dict[tuple[str, str], dict]:
    """Manifeste indexé par (id, condition)."""
    with open(chemin, encoding="utf-8", newline="") as f:
        return {(l["id"], l["condition"]): l for l in csv.DictReader(f)}


def lire_predictions(dossier: Path) -> list[dict]:
    """Toutes les prédictions <modele>_<condition>.csv du dossier (le sous-dossier essai/ est ignoré)."""
    lignes = []
    for chemin in sorted(Path(dossier).glob("*_*.csv")):
        with open(chemin, encoding="utf-8", newline="") as f:
            lecteur = csv.DictReader(f)
            manquantes = set(COLONNES_PREDICTIONS) - set(lecteur.fieldnames or [])
            if manquantes:
                raise ValueError(f"{chemin.name} : colonnes manquantes {sorted(manquantes)}")
            lignes.extend(lecteur)
    return lignes
