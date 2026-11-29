from collections import Counter

import pytest

from asr_wolof.evaluation.erreurs import (
    COLONNES_ERREURS, NON_ANNOTEE, echantillonner_erreurs, ecrire_erreurs, lire_erreurs, repartition,
    resumer_erreurs, segments_erreur,
)

pytest.importorskip("jiwer")


def predictions(n=30):
    lignes = []
    for modele in ("whisper", "mms", "kiriku"):
        for i in range(n):
            ref = f"Mot{i} dafa tàng lool."
            hyp = ref if i % 3 == 0 else f"mot{i} dafa tang lol"  # une phrase sur trois est juste
            lignes.append({"id": f"fleurs_{i:04d}", "model": modele, "reference": ref, "hypothesis": hyp})
    return lignes


def test_repartition():
    assert repartition(50, 3) == [17, 17, 16]
    assert repartition(6, 3) == [2, 2, 2]


def test_segments_erreur():
    assert segments_erreur("a b c d", "a x c") == [("substitute", "b", "x"), ("delete", "d", "")]
    assert segments_erreur("a b", "a b z") == [("insert", "", "z")]
    assert segments_erreur("a b", "a b") == []
