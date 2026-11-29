import csv

import numpy as np
import pytest

from asr_wolof.data.fuite import normaliser_pour_comparaison, phrases_communes, rechercher_fuite
from asr_wolof.data.preparation import construire_manifeste, lire_fleurs, lire_groupe


def test_normalisation_conserve_les_lettres_wolof():
    assert normaliser_pour_comparaison("  Ñaata dërëm, ŋaam ?  ") == "ñaata dërëm ŋaam"
    assert normaliser_pour_comparaison("Vallée bu Cochamó – barabu") == "vallée bu cochamó barabu"


def test_fuite_exacte_proche_et_absente():
    test = {
        "fleurs_0001": "Garab yi dañuy defar ay lekk.",
        "fleurs_0002": "Garab yi dañuy defar ay lekk.",  # même phrase, autre locuteur
        "fleurs_0003": "Phrase totalement inédite pour le test.",
        "fleurs_0004": "Dafa tàng lool tey ci Dakar ak Tiès.",
    }
    galsen = {
        "train": ["garab yi dañuy defar ay lekk", "beneen kàddu"],
        "test": ["dafa tàng lool tey ci dakar ak tiès bi"],
    }
    lignes = rechercher_fuite(test, galsen, seuil=0.9)
    par_cle = {(l["id"], l["split_galsen"]): l for l in lignes}
    assert set(par_cle) == {("fleurs_0001", "train"), ("fleurs_0002", "train"), ("fleurs_0004", "test")}
    assert par_cle[("fleurs_0001", "train")]["type"] == "exacte"
    assert par_cle[("fleurs_0001", "train")]["retiree"] == "oui"
    assert par_cle[("fleurs_0004", "test")]["type"] == "proche"
    assert par_cle[("fleurs_0004", "test")]["retiree"] == "non"
    assert phrases_communes(test, galsen["train"]) == {"fleurs_0001", "fleurs_0002"}


def test_lire_fleurs_ordre_et_ids(tmp_path):
    tsv = tmp_path / "test.tsv"
    tsv.write_text(
        "20\tb.wav\tDeuxième.\tdeuxième\t…\t16000\tMALE\n"
        "10\tz.wav\tPremière.\tpremière\t…\t16000\tFEMALE\n"
        "10\ta.wav\tPremière.\tpremière\t…\t32000\tMALE\n",
        encoding="utf-8",
    )
    lignes = lire_fleurs(tsv)
    assert [(l["id"], l["fichier"]) for l in lignes] == [
        ("fleurs_0001", "a.wav"), ("fleurs_0002", "z.wav"), ("fleurs_0003", "b.wav")]
    assert lignes[0]["reference"] == "Première."


def test_lire_groupe_ignore_les_phrases_incompletes(tmp_path):
    phrases = tmp_path / "groupe_phrases.csv"
    phrases.write_text(
        "id,reference,categorie,locuteur,relecteur\n"
        "groupe_001,Naka nga def ?,standard,L1,L2\n"
        "groupe_002,,standard,L1,\n"
        "groupe_003,Ñaata la ?,montant,L2,\n",
        encoding="utf-8",
    )
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "groupe_001.wav").write_bytes(b"")
    pretes, avertissements = lire_groupe(phrases, audio)
    assert [p["id"] for p in pretes] == ["groupe_001"]
    assert any("groupe_002" in a for a in avertissements)
    assert any("groupe_003" in a and "audio" in a for a in avertissements)


def test_manifeste_colonnes_et_conditions(tmp_path):
    entrees = [{"id": "fleurs_0001", "reference": "Ref.", "source": "fleurs", "categorie": "standard",
                "locuteur": ""}]
    sortie = tmp_path / "test.csv"
    construire_manifeste(sortie, entrees)
    with sortie.open(encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    assert list(lignes[0]) == ["id", "audio_path", "reference", "source", "condition", "categorie", "locuteur"]
    assert [(l["condition"], l["audio_path"]) for l in lignes] == [
        ("16k", "data/processed/16k/fleurs_0001.wav"), ("8k", "data/processed/8k/fleurs_0001.wav")]


def test_degradation_coupe_au_dessus_de_4_khz():
    pytest.importorskip("librosa")
    from asr_wolof.data.degradation import degrader_signal

    sr = 16000
    t = np.arange(sr) / sr
    grave, aigu = np.sin(2 * np.pi * 1000 * t), np.sin(2 * np.pi * 6000 * t)
    sortie_grave = degrader_signal(grave.astype(np.float32), sr, 8000)
    sortie_aigu = degrader_signal(aigu.astype(np.float32), sr, 8000)
    assert len(sortie_grave) == sr
    assert np.sqrt(np.mean(sortie_grave**2)) > 0.6  # 1 kHz conservé (efficace d'un sinus ≈ 0,707)
    assert np.sqrt(np.mean(sortie_aigu**2)) < 0.05  # 6 kHz supprimé


def test_m4a_lu_par_ffmpeg_quand_soundfile_echoue(tmp_path, monkeypatch):
    import soundfile as sf

    from asr_wolof.data import preparation

    entree = tmp_path / "groupe_001.m4a"
    entree.write_bytes(b"\x00\x00\x00\x18ftypM4A ")  # soundfile ne lit pas ce conteneur
    appels = []

    def faux_ffmpeg(chemin, frequence):
        appels.append((chemin, frequence))
        return np.zeros(frequence, dtype=np.float32)

    monkeypatch.setattr(preparation, "decoder_ffmpeg", faux_ffmpeg)
    duree = preparation.convertir_audio(entree, tmp_path / "groupe_001.wav")
    assert appels == [(entree, 16000)]
    assert duree == pytest.approx(1.0)
    assert sf.info(tmp_path / "groupe_001.wav").samplerate == 16000
