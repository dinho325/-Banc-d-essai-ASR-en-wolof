import pytest

from asr_wolof.evaluation.diagnostics import autre_ecriture, diagnostiquer, repetition, trop_longue


def test_autre_ecriture():
    assert autre_ecriture("dafa tàng lool, ñaar ŋaam") == set()
    assert autre_ecriture("ndokel ለለለ") == {"ETHIOPIC"}
    assert autre_ecriture("123 !?") == set()


def test_repetition_et_longueur():
    assert repetition("ci biir ci ci ci ci")
    assert repetition("dama dem dama dem dama dem dama dem")
    assert not repetition("ci biir kër gi ci")
    assert trop_longue("a b", "a b c d e") and not trop_longue("a b", "a b c d")


def test_diagnostiquer():
    lignes = [{"model": "whisper", "condition": "16k", "source": "fleurs", "reference": "a b", "hypothesis": h}
              for h in ("a b", "ለለ", "x x x x x", "a c")]
    (d,) = diagnostiquer(lignes)
    assert d["phrases"] == 4
    assert d["autre_ecriture"] == pytest.approx(0.25)
    assert d["repetitions"] == pytest.approx(0.25) and d["trop_longues"] == pytest.approx(0.25)
    assert d["ratio_longueur"] == pytest.approx(10 / 8)  # 2 + 1 + 5 + 2 mots produits pour 4 × 2 attendus
    assert d["ecritures"] == "ethiopic:1"
