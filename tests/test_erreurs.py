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


def test_echantillon_equilibre_reproductible_et_seulement_des_erreurs():
    e = echantillonner_erreurs(predictions(), total=50, seed=42, modeles=["whisper", "mms", "kiriku"])
    assert Counter(x["model"] for x in e) == {"whisper": 17, "mms": 17, "kiriku": 16}
    assert all(int(x["id"][-4:]) % 3 for x in e)  # aucune phrase juste
    assert all(x["segment_ref"] or x["segment_hyp"] for x in e)
    assert all(x["categorie"] == "" for x in e)
    assert e == echantillonner_erreurs(predictions(), total=50, seed=42, modeles=["whisper", "mms", "kiriku"])
    assert e != echantillonner_erreurs(predictions(), total=50, seed=7, modeles=["whisper", "mms", "kiriku"])


def test_pas_assez_d_erreurs():
    with pytest.raises(ValueError):
        echantillonner_erreurs(predictions(n=6), total=50)


def test_lecture_ecriture(tmp_path):
    chemin = tmp_path / "erreurs.csv"
    assert lire_erreurs(chemin) == []
    ecrire_erreurs(chemin, [{"id": "a", "model": "mms", "categorie": "nombre"}])
    assert chemin.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLONNES_ERREURS)
    assert lire_erreurs(chemin)[0]["categorie"] == "nombre"


def test_resume_des_erreurs():
    erreurs = [{"id": "1", "model": "mms", "categorie": "nombre"},
               {"id": "2", "model": "mms", "categorie": " nombre "},
               {"id": "3", "model": "kiriku", "categorie": ""},
               {"id": "4", "model": "kiriku", "categorie": "accent"}]
    comptes, avertissements = resumer_erreurs(erreurs, ["nombre", "autre"])
    assert comptes[("mms", "nombre")] == 2 and comptes[("kiriku", NON_ANNOTEE)] == 1
    assert len(avertissements) == 1 and "accent" in avertissements[0]
