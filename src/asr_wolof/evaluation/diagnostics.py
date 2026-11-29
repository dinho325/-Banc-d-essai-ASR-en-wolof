"""Diagnostics des sorties : hallucinations repérables sans annotation.

Un WER au-dessus de 100 % signifie que le modèle ajoute des mots. Ces indicateurs disent comment :
texte dans une autre écriture que l'alphabet latin, sortie bien plus longue que la référence,
boucle de répétition (défaut connu du décodage glouton de Whisper).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

COLONNES_DIAGNOSTICS = ["model", "condition", "source", "phrases", "autre_ecriture", "trop_longues",
                        "repetitions", "ratio_longueur", "ecritures"]
_BOUCLE = re.compile(r"\b(\w+(?:\s+\w+){0,2})(?:\s+\1){3,}")  # un à trois mots répétés au moins 4 fois
_SEUIL_LONGUEUR = 2.0  # hypothèse plus de deux fois plus longue que la référence (en mots)


def ecritures(texte: str) -> Counter:
    """Écritures des lettres du texte, d'après leur nom Unicode (LATIN, ETHIOPIC, KHMER…)."""
    return Counter(unicodedata.name(c, "INCONNU ?").split()[0] for c in texte if c.isalpha())


def autre_ecriture(texte: str) -> set[str]:
    """Écritures autres que latine présentes dans le texte (vide si tout est latin)."""
    return {e for e in ecritures(texte) if e != "LATIN"}


def repetition(texte: str) -> bool:
    """Vrai si un groupe d'un à trois mots se répète au moins quatre fois de suite."""
    return bool(_BOUCLE.search(texte.lower()))


def trop_longue(reference: str, hypothese: str, seuil: float = _SEUIL_LONGUEUR) -> bool:
    return len(hypothese.split()) > seuil * max(1, len(reference.split()))


def diagnostiquer(lignes) -> list[dict]:
    """Une ligne par (modèle, condition, source) : proportions de sorties suspectes."""
    groupes = defaultdict(list)
    for l in lignes:
        groupes[(l["model"], l["condition"], l["source"])].append(l)
    sorties = []
    for (modele, condition, source), g in groupes.items():
        etrangeres = Counter()
        for l in g:
            etrangeres.update(autre_ecriture(l["hypothesis"]))
        n = len(g)
        mots_ref = sum(len(l["reference"].split()) for l in g)
        mots_hyp = sum(len(l["hypothesis"].split()) for l in g)
        sorties.append({
            "model": modele, "condition": condition, "source": source, "phrases": n,
            "autre_ecriture": sum(bool(autre_ecriture(l["hypothesis"])) for l in g) / n,
            "trop_longues": sum(trop_longue(l["reference"], l["hypothesis"]) for l in g) / n,
            "repetitions": sum(repetition(l["hypothesis"]) for l in g) / n,
            "ratio_longueur": mots_hyp / mots_ref if mots_ref else float("nan"),
            "ecritures": " ".join(f"{e.lower()}:{k}" for e, k in etrangeres.most_common()),
        })
    return sorties
