import unicodedata

import pytest

from asr_wolof.evaluation.normalisation import (
    normaliser, normaliser_brut, normaliser_souple, obtenir, reduire_doubles, retirer_accents,
)


def test_conserve_les_lettres_wolof():
    assert normaliser("Ñaata dërëm, ŋaam ?") == "ñaata dërëm ŋaam"
