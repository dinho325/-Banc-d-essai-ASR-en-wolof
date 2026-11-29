import pytest

from asr_wolof.evaluation.metriques import (
    calculer_metriques, comparer_bootstrap, comptes_par_phrase, facteur_temps_reel, intervalle_bootstrap,
    wer_phrase,
)

pytest.importorskip("jiwer")


def test_wer_du_corpus_et_non_moyenne_des_phrases():
    refs = ["a b c d e f g h i j", "x"]
    hyps = ["a b c d e f g h i j", "y"]  # 0 erreur sur 10 mots, 1 erreur sur 1 mot
    m = calculer_metriques(refs, hyps)
    assert m["wer"] == pytest.approx(1 / 11)  # la moyenne des phrases donnerait 0,5
    assert m["mots_reference"] == 11 and m["phrases"] == 2


def test_detail_des_erreurs():
    m = calculer_metriques(["a b c"], ["a x c d"])  # une substitution, une insertion
    assert (m["substitutions"], m["suppressions"], m["insertions"]) == (1, 0, 1)
    assert m["wer"] == pytest.approx(2 / 3)
    assert wer_phrase("a b c", "a x c d") == pytest.approx(2 / 3)


def test_cer_compte_les_caracteres():
    m = calculer_metriques(["dërëm"], ["derem"])
    assert m["cer"] == pytest.approx(2 / 5)


def test_hypothese_vide_et_reference_vide():
    m = calculer_metriques(["a b", "", "c"], ["", "bruit", "c"])
    assert m["suppressions"] == 2 and m["phrases"] == 2 and m["phrases_ignorees"] == 1
    with pytest.raises(ValueError):
        calculer_metriques([""], ["a"])
    with pytest.raises(ValueError):
        calculer_metriques(["a"], ["a", "b"])


def test_facteur_temps_reel():
    assert facteur_temps_reel([1.0, 3.0], [10.0, 30.0]) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        facteur_temps_reel([1.0], [0.0])
