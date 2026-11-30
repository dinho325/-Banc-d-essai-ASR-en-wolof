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


def intervalle_bootstrap(references, hypotheses, tirages: int = 1000, niveau: float = 0.95,
                         graine: int = 42, unite: str = "mot") -> tuple[float, float]:
    """Intervalle de confiance du taux d'erreur du corpus (bootstrap percentile sur les phrases).

    Avec peu de phrases (le jeu du groupe), l'intervalle est large : deux modèles dont les
    intervalles se recouvrent largement ne sont pas départagés.
    """
    import numpy as np

    erreurs, longueurs = comptes_par_phrase(references, hypotheses, unite)
    rng = np.random.default_rng(graine)
    tirage = rng.integers(0, len(erreurs), size=(tirages, len(erreurs)))
    taux = erreurs[tirage].sum(axis=1) / longueurs[tirage].sum(axis=1)
    alpha = (1 - niveau) / 2
    return float(np.quantile(taux, alpha)), float(np.quantile(taux, 1 - alpha))


def comparer_bootstrap(references, hypotheses_a, hypotheses_b, tirages: int = 1000,
                       niveau: float = 0.95, graine: int = 42) -> dict:
    """Compare deux modèles sur les mêmes phrases (bootstrap apparié).

    Retourne l'écart de WER (a − b), son intervalle, et la proportion des tirages où a fait mieux
    que b (les égalités comptent pour moitié). Proche de 0,5 : pas de différence nette.
    """
    import numpy as np

    erreurs_a, longueurs = comptes_par_phrase(references, hypotheses_a)
    erreurs_b, _ = comptes_par_phrase(references, hypotheses_b)
    rng = np.random.default_rng(graine)
    tirage = rng.integers(0, len(longueurs), size=(tirages, len(longueurs)))
    n = longueurs[tirage].sum(axis=1)
    ecart = (erreurs_a[tirage].sum(axis=1) - erreurs_b[tirage].sum(axis=1)) / n
    alpha = (1 - niveau) / 2
    return {
        "ecart_wer": float((erreurs_a.sum() - erreurs_b.sum()) / longueurs.sum()),
        "ecart_bas": float(np.quantile(ecart, alpha)),
        "ecart_haut": float(np.quantile(ecart, 1 - alpha)),
        "proportion_a_meilleur": float(np.mean(ecart < 0) + 0.5 * np.mean(ecart == 0)),
    }
