import pytest

from asr_wolof.evaluation.normalisation import normaliser


@pytest.mark.skip(reason="à activer quand normaliser() sera implémentée")
def test_conserve_les_lettres_wolof():
    assert normaliser("Ñaata dërëm, ŋaam ?") == "ñaata dërëm ŋaam"
