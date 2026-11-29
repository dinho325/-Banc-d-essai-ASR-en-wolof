"""WER, CER et temps de calcul.

Les taux sont calculés sur l'ensemble du corpus : erreurs totales / unités de référence totales.
Ce n'est pas la moyenne des taux par phrase, qui donnerait autant de poids à une phrase de trois
mots qu'à une phrase de trente.
"""

from __future__ import annotations


def _paires_valides(references, hypotheses) -> tuple[list[str], list[str], int]:
    """Écarte les phrases dont la référence est vide (un taux d'erreur n'y a pas de sens)."""
    references, hypotheses = list(references), list(hypotheses)
    if len(references) != len(hypotheses):
        raise ValueError(f"{len(references)} références pour {len(hypotheses)} hypothèses")
    paires = [(r, h) for r, h in zip(references, hypotheses) if r.strip()]
    if not paires:
        raise ValueError("aucune référence non vide")
    return [r for r, _ in paires], [h for _, h in paires], len(references) - len(paires)


def calculer_metriques(references, hypotheses) -> dict:
    """WER et CER sur l'ensemble du corpus (jiwer), avec le détail des erreurs de mots.

    Les textes doivent déjà être normalisés. Retourne aussi le nombre de phrases ignorées
    parce que leur référence est vide.
    """
    import jiwer

    refs, hyps, ignorees = _paires_valides(references, hypotheses)
    mots = jiwer.process_words(refs, hyps)
    car = jiwer.process_characters(refs, hyps)
    return {
        "wer": mots.wer,
        "cer": car.cer,
        "substitutions": mots.substitutions,
        "suppressions": mots.deletions,
        "insertions": mots.insertions,
        "mots_reference": mots.hits + mots.substitutions + mots.deletions,
        "caracteres_reference": car.hits + car.substitutions + car.deletions,
        "phrases": len(refs),
        "phrases_ignorees": ignorees,
    }


def wer_phrase(reference: str, hypothese: str) -> float:
    """WER d'une seule phrase (pour trier ou repérer les erreurs, pas pour les scores)."""
    import jiwer

    return jiwer.wer(reference, hypothese)


def facteur_temps_reel(temps_s, durees_s) -> float:
    """RTF = somme des temps / somme des durées."""
    temps_s, durees_s = list(temps_s), list(durees_s)
    total = sum(durees_s)
    if total <= 0:
        raise ValueError("durée audio totale nulle")
    return sum(temps_s) / total


def comptes_par_phrase(references, hypotheses, unite: str = "mot"):
    """Erreurs et longueur de référence de chaque phrase (tableaux numpy), en mots ou en caractères."""
    import jiwer
    import numpy as np

    refs, hyps, _ = _paires_valides(references, hypotheses)
    traiter = jiwer.process_words if unite == "mot" else jiwer.process_characters
    erreurs, longueurs = [], []
    for r, h in zip(refs, hyps):
        o = traiter(r, h)
        erreurs.append(o.substitutions + o.deletions + o.insertions)
        longueurs.append(o.hits + o.substitutions + o.deletions)
    return np.array(erreurs, dtype=float), np.array(longueurs, dtype=float)
