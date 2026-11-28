"""WER, CER et temps de calcul."""


def calculer_metriques(references, hypotheses):
    """WER et CER sur l'ensemble du corpus (jiwer)."""
    raise NotImplementedError


def facteur_temps_reel(temps_s, durees_s):
    """RTF = somme des temps / somme des durées."""
    raise NotImplementedError
