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


def joindre(predictions, manifeste) -> tuple[list[dict], list[str]]:
    """Ajoute référence, source et catégorie à chaque prédiction.

    Retourne (lignes, avertissements). Une prédiction absente du manifeste est une erreur ;
    une ligne du manifeste sans prédiction est signalée (modèle pas encore lancé, par exemple).
    """
    lignes, vus = [], defaultdict(set)
    for p in predictions:
        cle = (p["id"], p["condition"])
        if cle not in manifeste:
            raise ValueError(f"{p['model']} : {cle} absent du manifeste")
        m = manifeste[cle]
        vus[(p["model"], p["condition"])].add(p["id"])
        lignes.append({**p, "reference": m["reference"], "source": m["source"],
                       "categorie": m.get("categorie") or "standard"})
    avertissements = []
    for (modele, condition), ids in sorted(vus.items()):
        attendus = {i for (i, c) in manifeste if c == condition}
        if attendus - ids:
            avertissements.append(f"{modele} {condition} : {len(attendus - ids)} ligne(s) du manifeste sans prédiction")
    return lignes, avertissements


def par_groupes(lignes, cles) -> dict[tuple, list[dict]]:
    """Regroupe les lignes selon les colonnes `cles`."""
    groupes = defaultdict(list)
    for l in lignes:
        groupes[tuple(l[c] for c in cles)].append(l)
    return groupes


def _ordre(modele: str) -> int:
    return ORDRE_MODELES.index(modele) if modele in ORDRE_MODELES else len(ORDRE_MODELES)
