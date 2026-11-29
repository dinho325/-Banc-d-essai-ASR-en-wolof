"""Démo Gradio : logique testée avec un faux modèle, sans GPU ni téléchargement."""

import csv

import numpy as np
import pytest

from asr_wolof.demo import COLONNES, Demo, exemples_fleurs, taux_erreur
from asr_wolof.models.base import ModeleASR


class FauxModele(ModeleASR):
    def __init__(self, cle, texte="dafa tàng lool", langue=None):
        super().__init__(f"faux/{cle}", device="cpu")
        self.cle, self.texte, self.chargements, self.appels = cle, texte, 0, 0
        if langue:
            self.detecter_langue = lambda signal: langue

    def charger(self):
        self.chargements += 1

    def transcrire_signal(self, signal):
        self.appels += 1
        return self.texte


def fabrique(textes, langues=None):
    crees = {}

    def creer(cle, device=None, **surcharges):
        crees[cle] = FauxModele(cle, textes[cle], (langues or {}).get(cle))
        return crees[cle]

    return creer, crees


def test_une_ligne_par_modele_et_modeles_charges_une_fois():
    creer, crees = fabrique({"whisper": "dafa tang lol", "mms": "Dafa tàng lool."},
                            {"whisper": "sn"})
    demo = Demo(["whisper", "mms"], fabrique=creer)
    signal = np.zeros(32000, dtype=np.float32)
    lignes = demo.transcrire(signal, reference="Dafa tàng lool !")
    demo.transcrire(signal)

    assert [len(ligne) for ligne in lignes] == [len(COLONNES)] * 2
    whisper, mms = lignes
    assert whisper[0] == "Whisper large-v3" and whisper[2] == "sn"
    assert mms[2] == "—"  # pas de détection de langue pour MMS
    assert mms[5] == "0.0 %" and whisper[5] == "66.7 %"  # 2 mots sur 3 mal orthographiés
    assert all(m.chargements == 1 for m in crees.values())
    assert crees["mms"].appels == 1 + 2  # un tour de chauffe, puis deux requêtes


def test_sous_ensemble_de_modeles_et_sans_reference():
    creer, crees = fabrique({"whisper": "a", "mms": "b", "kiriku": "c"})
    demo = Demo(fabrique=creer)
    lignes = demo.transcrire(np.zeros(16000, dtype=np.float32), cles=["kiriku"])
    assert [ligne[1] for ligne in lignes] == ["c"]
    assert lignes[0][0] == "Kiriku"
    assert Demo(surcharges={"mms": {"model_id": "petit/mms"}}).nom("mms") == "mms : petit/mms"
    assert lignes[0][5] is None and set(crees) == {"kiriku"}  # seuls les modèles demandés sont chargés


def test_telephone_garde_la_longueur():
    creer, _ = fabrique({"mms": "x"})
    demo = Demo(["mms"], fabrique=creer)
    t = np.arange(16000) / 16000
    (ligne,) = demo.transcrire(np.sin(2 * np.pi * 440 * t).astype(np.float32), telephone=True)
    assert ligne[1] == "x"


def test_taux_erreur_ignore_casse_et_ponctuation():
    jiwer = pytest.importorskip("jiwer")  # noqa: F841
    assert taux_erreur("Ñaata la, dërëm ?", "ñaata la dërëm") == (0.0, 0.0)


def test_exemples_fleurs_ne_garde_que_l_audio_present(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"")
    manifeste = tmp_path / "test.csv"
    with open(manifeste, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path", "reference", "source", "condition", "categorie", "locuteur"])
        w.writerow(["fleurs_0001", "absent.wav", "x", "fleurs", "16k", "", ""])
        w.writerow(["fleurs_0002", "a.wav", "phrase", "fleurs", "16k", "", ""])
        w.writerow(["fleurs_0002", "a.wav", "phrase", "fleurs", "8k", "", ""])
    assert exemples_fleurs(manifeste, tmp_path) == [[str(tmp_path / "a.wav"), "phrase"]]
    assert exemples_fleurs(tmp_path / "rien.csv", tmp_path) == []
