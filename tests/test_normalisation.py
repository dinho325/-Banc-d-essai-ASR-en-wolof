import unicodedata

import pytest

from asr_wolof.evaluation.normalisation import (
    normaliser, normaliser_brut, normaliser_souple, obtenir, reduire_doubles, retirer_accents,
)


def test_conserve_les_lettres_wolof():
    assert normaliser("Ñaata dërëm, ŋaam ?") == "ñaata dërëm ŋaam"


def test_ponctuation_et_symboles_deviennent_des_espaces():
    assert normaliser("Dafa tàng lool! «Waaw» — 5 % (Dakar)") == "dafa tàng lool waaw 5 dakar"
    assert normaliser("ñaar-fukk d'Amara.org") == "ñaar fukk d amara org"


def test_unicode_decompose_ramene_a_nfc():
    decompose = unicodedata.normalize("NFD", "Dërëm bi")
    assert decompose != "Dërëm bi"
    assert normaliser(decompose) == "dërëm bi"


def test_espaces_et_valeurs_vides():
    assert normaliser("  a \t b\n c ") == "a b c"
    assert normaliser("") == "" and normaliser(None) == ""


def test_brute_garde_casse_et_ponctuation():
    assert normaliser_brut("  Démb,  dama dem. ") == "Démb, dama dem."


def test_souple_sans_accents_ni_doubles_mais_garde_n_tilde_et_chiffres():
    assert retirer_accents("dërëm àjjuma ñaar ŋaam") == "derem ajjuma ñaar ŋaam"
    assert reduire_doubles("baatu laaf 100") == "batu laf 100"
    assert normaliser_souple("Bàyyéko, ñaari junni") == "bayeko ñari juni"


def test_variantes_par_nom():
    assert obtenir("normalisee") is normaliser
    with pytest.raises(ValueError):
        obtenir("inconnue")
