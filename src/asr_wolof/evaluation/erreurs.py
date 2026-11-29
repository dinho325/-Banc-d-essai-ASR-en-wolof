"""Échantillonnage et synthèse des erreurs.

Protocole : 50 erreurs tirées au sort (graine fixe), réparties entre les trois modèles
(17 / 17 / 16), une par phrase, puis classées à la main dans results/error_analysis/erreurs.csv.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from .normalisation import normaliser

COLONNES_ERREURS = ["id", "model", "reference", "hypothesis", "segment_ref", "segment_hyp",
                    "categorie", "annotateur", "commentaire"]
NON_ANNOTEE = "non_annotee"


def lire_erreurs(chemin: Path) -> list[dict]:
    if not Path(chemin).exists():
        return []
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ecrire_erreurs(chemin: Path, erreurs: list[dict]) -> None:
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES_ERREURS, lineterminator="\n")
        w.writeheader()
        w.writerows({c: e.get(c, "") for c in COLONNES_ERREURS} for e in erreurs)
