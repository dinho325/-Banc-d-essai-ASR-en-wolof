"""Tests sans téléchargement : un faux modèle remplace les vrais."""

import csv
import time

import numpy as np
import pytest

from asr_wolof.models import CLES, classe_modele, creer_modele
from asr_wolof.models.base import ModeleASR
from asr_wolof.models.chrono import chronometrer_signal
from asr_wolof.models.execution import COLONNES_PREDICTIONS, transcrire_manifeste

sf = pytest.importorskip("soundfile")


class FauxModele(ModeleASR):
    cle = "faux"

    def __init__(self, pause=0.0, panne_apres=None):
        super().__init__("faux/modele", device="cpu")
        self.pause, self.panne_apres, self.appels = pause, panne_apres, 0

    def charger(self):
        pass

    def transcrire_signal(self, signal):
        self.appels += 1
        if self.panne_apres is not None and self.appels > self.panne_apres:
            raise RuntimeError("coupure simulée")
        time.sleep(self.pause)
        return f"  texte\n de {len(signal)} échantillons "


def manifeste(tmp_path, n=3):
    lignes = []
    for i in range(1, n + 1):
        chemin = tmp_path / "audio" / f"fleurs_{i:04d}.wav"
        chemin.parent.mkdir(exist_ok=True)
        sf.write(chemin, np.zeros(16000 * i, dtype=np.float32), 16000)
        lignes.append({"id": f"fleurs_{i:04d}", "audio_path": f"audio/{chemin.name}", "condition": "16k"})
    return lignes


def lire(chemin):
    with chemin.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_registre_et_config():
    assert set(CLES) == {"whisper", "mms", "kiriku"}
    assert classe_modele("kiriku").cle == "kiriku"
    modele = creer_modele("whisper", device="cpu", model_id="openai/whisper-tiny")
    assert modele.model_id == "openai/whisper-tiny"
    assert modele.options["task"] == "transcribe" and modele.options["language"] is None
    assert creer_modele("mms", device="cpu").options["target_lang"] == "wol"
    with pytest.raises(ValueError):
        classe_modele("inconnu")


def test_chrono_mesure_l_inference():
    texte, secondes = chronometrer_signal(FauxModele(pause=0.05), np.zeros(10, dtype=np.float32))
    assert "texte" in texte
    assert 0.04 < secondes < 1


def test_predictions_format_et_durees(tmp_path):
    sortie = tmp_path / "pred.csv"
    resume = transcrire_manifeste(FauxModele(), manifeste(tmp_path), sortie, tmp_path)
    lignes = lire(sortie)
    assert list(lignes[0]) == COLONNES_PREDICTIONS
    assert [l["audio_duration_s"] for l in lignes] == ["1.000", "2.000", "3.000"]
    assert lignes[0]["hypothesis"] == "texte de 16000 échantillons"  # espaces et retours à la ligne nettoyés
    assert lignes[0]["model"] == "faux" and lignes[0]["device"] == "cpu"
    assert resume["transcrits"] == 3 and resume["duree_audio_s"] == pytest.approx(6)


def test_reprise_apres_coupure(tmp_path):
    lignes, sortie = manifeste(tmp_path, n=4), tmp_path / "pred.csv"
    with pytest.raises(RuntimeError):
        # 1 appel de chauffe + 2 transcriptions, puis panne
        transcrire_manifeste(FauxModele(panne_apres=3), lignes, sortie, tmp_path)
    assert [l["id"] for l in lire(sortie)] == ["fleurs_0001", "fleurs_0002"]
    resume = transcrire_manifeste(FauxModele(), lignes, sortie, tmp_path)
    assert resume["deja_faits"] == 2 and resume["transcrits"] == 2
    assert [l["id"] for l in lire(sortie)] == ["fleurs_0001", "fleurs_0002", "fleurs_0003", "fleurs_0004"]


def test_audio_manquant(tmp_path):
    lignes = [{"id": "x", "audio_path": "absent.wav", "condition": "16k"}]
    with pytest.raises(FileNotFoundError, match="01_preparer_donnees"):
        transcrire_manifeste(FauxModele(), lignes, tmp_path / "pred.csv", tmp_path)
