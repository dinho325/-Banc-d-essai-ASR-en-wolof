"""Recherche des phrases de test présentes dans les données de Kiriku (galsenai/wolof-audio-data).

Seule la colonne texte des fichiers parquet est lue (lecture partielle à distance) :
l'audio de galsen (~6,5 Go) n'est jamais téléchargé.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

COLONNES_FUITE = ["id", "split_galsen", "type", "similarite", "retiree", "reference_test", "phrase_galsen"]


def normaliser_pour_comparaison(texte: str) -> str:
    """NFC, minuscules, ponctuation retirée, espaces réduits. Conserve les lettres accentuées."""
    texte = unicodedata.normalize("NFC", texte).lower()
    texte = "".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in texte)
    return re.sub(r"\s+", " ", texte).strip()


def charger_phrases_galsen(repo: str, split: str, colonne: str = "sentence", cache: Path | None = None) -> list[str]:
    """Liste des phrases d'un split de galsen. Mise en cache dans un CSV si `cache` est donné."""
    if cache is not None and cache.exists():
        with cache.open(encoding="utf-8", newline="") as f:
            return [ligne[colonne] for ligne in csv.DictReader(f)]

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    fichiers = sorted(fs.glob(f"datasets/{repo}/data/{split}-*.parquet"))
    if not fichiers:
        raise FileNotFoundError(f"aucun fichier parquet pour {repo} / {split}")
    phrases: list[str] = []
    for chemin in fichiers:
        # lectures par plages exactes : seuls le pied de page et la colonne texte sont téléchargés
        with fs.open(chemin, "rb", block_size=1 << 16, cache_type="none") as f:
            table = pq.ParquetFile(f).read(columns=[colonne])
        phrases.extend(p for p in table.column(colonne).to_pylist() if p)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w", encoding="utf-8", newline="") as f:
            ecrivain = csv.DictWriter(f, fieldnames=[colonne])
            ecrivain.writeheader()
            ecrivain.writerows({colonne: p} for p in phrases)
    return phrases


def meilleure_correspondance(requete: str, index_exact: set[str], candidats: list[str], seuil: float):
    """Retourne (similarité, phrase) de la phrase la plus proche si elle atteint le seuil, sinon None."""
    if requete in index_exact:
        return 1.0, requete
    from rapidfuzz import fuzz, process

    trouve = process.extractOne(requete, candidats, scorer=fuzz.ratio, score_cutoff=seuil * 100)
    if trouve is None:
        return None
    return trouve[1] / 100, trouve[0]


def rechercher_fuite(
    references_test: dict[str, str],
    phrases_par_split: dict[str, list[str]],
    seuil: float,
    splits_retires: tuple[str, ...] = ("train",),
) -> list[dict]:
    """Compare chaque phrase de test à chaque split de galsen.

    Retourne une ligne par (id, split) dont la similarité atteint le seuil, au format de fuite.csv.
    `retiree` vaut « oui » quand la phrase figure dans un split vu à l'entraînement.
    La comparaison porte sur les textes normalisés ; `phrase_galsen` affiche la phrase d'origine.
    """
    lignes = []
    for split, phrases in phrases_par_split.items():
        originale: dict[str, str] = {}
        for p in phrases:
            originale.setdefault(normaliser_pour_comparaison(p), p)
        candidats = sorted(originale)
        index_exact = set(candidats)
        cache: dict[str, tuple[float, str] | None] = {}  # plusieurs locuteurs lisent la même phrase
        for id_, reference in references_test.items():
            requete = normaliser_pour_comparaison(reference)
            if requete not in cache:
                cache[requete] = meilleure_correspondance(requete, index_exact, candidats, seuil)
            resultat = cache[requete]
            if resultat is None:
                continue
            similarite, phrase = resultat
            lignes.append({
                "id": id_,
                "split_galsen": split,
                "type": "exacte" if similarite == 1.0 else "proche",
                "similarite": f"{similarite:.3f}",
                "retiree": "oui" if split in splits_retires else "non",
                "reference_test": reference,
                "phrase_galsen": originale[phrase],
            })
    # phrases retirées d'abord, puis par id
    lignes.sort(key=lambda l: (l["retiree"] != "oui", l["id"], l["split_galsen"]))
    return lignes


def phrases_communes(references_test: dict[str, str], references_train: list[str], seuil: float = 0.9) -> set[str]:
    """Retourne les id de test dont le texte normalisé figure (à `seuil` près) dans l'entraînement."""
    lignes = rechercher_fuite(references_test, {"train": references_train}, seuil)
    return {l["id"] for l in lignes if l["retiree"] == "oui"}


def ecrire_fuite(lignes: list[dict], sortie: Path) -> None:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with sortie.open("w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES_FUITE, lineterminator="\n")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
