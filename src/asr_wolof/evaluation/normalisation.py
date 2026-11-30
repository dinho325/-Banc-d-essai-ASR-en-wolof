"""Normalisation appliquée à l'identique aux références et aux hypothèses.

Trois variantes, du plus strict au plus tolérant :

- ``brute`` : le texte tel que le modèle l'a écrit (casse et ponctuation comprises) ;
- ``normalisee`` (principale) : NFC, minuscules, ponctuation retirée ; les accents et les lettres
  du wolof (à é ë ó ñ ŋ) sont conservés, car ils distinguent des mots ;
- ``souple`` : ``normalisee`` sans accents et sans lettres doublées (aa → a). L'écart avec
  ``normalisee`` mesure la part du WER due à l'orthographe, non stabilisée dans l'usage,
  plutôt qu'à la reconnaissance elle-même.
"""

from __future__ import annotations

import re
import unicodedata

LETTRES_WOLOF = "ñŋ"  # lettres à part entière : jamais ramenées à n
_DOUBLEE = re.compile(r"([^\W\d_])\1+")  # lettre répétée (les chiffres « 100 » restent intacts)


def espaces(texte: str) -> str:
    """Espaces multiples, tabulations et retours à la ligne ramenés à un seul espace."""
    return " ".join(str(texte or "").split())


def normaliser_brut(texte: str) -> str:
    """Forme Unicode NFC et espaces seulement : sert au WER « brut »."""
    return espaces(unicodedata.normalize("NFC", str(texte or "")))


def _sans_ponctuation(texte: str) -> str:
    """Ponctuation et symboles (catégories Unicode P* et S*) remplacés par un espace."""
    return "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in texte)


def normaliser(texte: str) -> str:
    """NFC, minuscules, ponctuation et espaces ; conserve les accents du wolof."""
    t = unicodedata.normalize("NFC", str(texte or "")).lower()
    return espaces(_sans_ponctuation(t))


def retirer_accents(texte: str) -> str:
    """Retire les diacritiques (é → e, ë → e, à → a) mais garde ñ et ŋ."""
    sortie = []
    for c in texte:
        if c in LETTRES_WOLOF:
            sortie.append(c)
        else:
            sortie.append("".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x)))
    return unicodedata.normalize("NFC", "".join(sortie))


def reduire_doubles(texte: str) -> str:
    """Lettres doublées ramenées à une seule (aa → a, ll → l)."""
    return _DOUBLEE.sub(r"\1", texte)


def normaliser_souple(texte: str) -> str:
    """Normalisation principale, puis sans accents ni lettres doublées."""
    return reduire_doubles(retirer_accents(normaliser(texte)))


VARIANTES = {"brute": normaliser_brut, "normalisee": normaliser, "souple": normaliser_souple}


def obtenir(nom: str):
    """Fonction de normalisation à partir de son nom dans configs/eval.yaml."""
    try:
        return VARIANTES[nom]
    except KeyError:
        raise ValueError(f"normalisation inconnue : {nom} (attendu : {', '.join(VARIANTES)})") from None
