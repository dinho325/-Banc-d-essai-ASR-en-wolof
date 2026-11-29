"""Chaîne d'évaluation de bout en bout sur un petit jeu fabriqué (sans modèle ni GPU)."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from asr_wolof.evaluation.resultats import (
    COLONNES_METRIQUES, comparer_modeles, evaluer, joindre, lire_manifeste, lire_predictions, tableau_markdown,
)

pytest.importorskip("jiwer")
RACINE = Path(__file__).resolve().parents[1]
PHRASES = ["Dafa tàng lool tey.", "Sama yaay dem na Ndar.", "Ñaata dërëm la?", "Démb dama dem Pikine."]


def ecrire(chemin, colonnes, lignes):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonnes, lineterminator="\n")
        w.writeheader()
        w.writerows(lignes)


def jeu(tmp_path, n=24, groupe=0):
    """Manifeste FLEURS (+ groupe) et prédictions pour deux modèles, 16k seulement."""
    manif, preds = [], {"mms": [], "kiriku": []}
    ids = [(f"fleurs_{i:04d}", "fleurs", "standard") for i in range(n)]
    ids += [(f"groupe_{i:03d}", "groupe", ("standard", "montant")[i % 2]) for i in range(groupe)]
    for k, (id_, source, cat) in enumerate(ids):
        ref = PHRASES[k % len(PHRASES)]
        manif.append({"id": id_, "audio_path": f"x/{id_}.wav", "reference": ref, "source": source,
                      "condition": "16k", "categorie": cat, "locuteur": ""})
        mms = " ".join(ref.split()[:-1]) if k % 2 else ref  # un mot manquant une phrase sur deux
        kiriku = ref if k % 3 else ref + " bi"  # un mot en trop une phrase sur trois
        for modele, hyp in (("mms", mms), ("kiriku", kiriku)):
            preds[modele].append({"id": id_, "condition": "16k", "model": modele, "hypothesis": hyp,
                                  "audio_duration_s": "4.000", "inference_time_s": "0.4000", "device": "cpu"})
    ecrire(tmp_path / "test.csv", list(manif[0]), manif)
    for modele, lignes in preds.items():
        ecrire(tmp_path / "predictions" / f"{modele}_16k.csv", list(lignes[0]), lignes)
    return tmp_path


def test_joindre_et_evaluer(tmp_path):
    racine = jeu(tmp_path, groupe=4)
    lignes, avert = joindre(lire_predictions(racine / "predictions"), lire_manifeste(racine / "test.csv"))
    assert len(lignes) == 2 * 28 and avert == []
    m = evaluer(lignes, ("normalisee",), tirages=100)
    kiriku = [x for x in m if x["model"] == "kiriku"]
    assert all(0 < x["wer"] < 0.2 for x in kiriku if x["categorie"] == "tout")
    assert {(x["source"], x["categorie"]) for x in kiriku} == {
        ("fleurs", "tout"), ("groupe", "tout"), ("groupe", "standard"), ("groupe", "montant")}
    assert all(x["rtf"] == pytest.approx(0.1) for x in m)
    assert [x["model"] for x in m][0] == "mms"  # ordre whisper, mms, kiriku
    assert "| MMS `wol` | FLEURS |" in tableau_markdown(m)
    (c,) = [c for c in comparer_modeles(lignes, tirages=100) if c["source"] == "fleurs"]
    assert (c["model_a"], c["model_b"]) == ("mms", "kiriku") and c["ecart_wer"] > 0


def test_prediction_hors_manifeste_et_couverture(tmp_path):
    racine = jeu(tmp_path)
    manif = lire_manifeste(racine / "test.csv")
    preds = lire_predictions(racine / "predictions")
    _, avert = joindre(preds[1:], manif)
    assert any("sans prédiction" in a for a in avert)
    with pytest.raises(ValueError):
        joindre(preds + [dict(preds[0], id="inconnu")], manif)


def lancer(racine, *options):
    return subprocess.run([sys.executable, str(RACINE / "scripts" / "03_evaluer.py"),
                           "--predictions", str(racine / "predictions"), "--manifeste", str(racine / "test.csv"),
                           "--sortie", str(racine / "results"), "--sans-figures", *options],
                          capture_output=True, text=True, encoding="utf-8")


def test_script_bout_en_bout_et_annotations_protegees(tmp_path):
    racine = jeu(tmp_path, n=120)
    r = lancer(racine)
    assert r.returncode == 0, r.stderr
    with open(racine / "results" / "metrics" / "metriques.csv", encoding="utf-8") as f:
        lecteur = csv.DictReader(f)
        assert lecteur.fieldnames == COLONNES_METRIQUES and len(list(lecteur)) == 2 * 3
    for nom in ("comparaisons.csv", "diagnostics.csv", "resume.md"):
        assert (racine / "results" / "metrics" / nom).exists()
    chemin = racine / "results" / "error_analysis" / "erreurs.csv"
    with open(chemin, encoding="utf-8") as f:
        erreurs = list(csv.DictReader(f))
    assert len(erreurs) == 50
    assert [sum(e["model"] == m for e in erreurs) for m in ("mms", "kiriku")] == [25, 25]  # whisper absent

    erreurs[0]["categorie"] = "orthographe"  # une annotation à la main
    ecrire(chemin, list(erreurs[0]), erreurs)
    assert lancer(racine).returncode == 0  # relancer ne touche pas au fichier
    assert lancer(racine, "--tirer-erreurs").returncode != 0  # retirer refusé sans --forcer
    with open(chemin, encoding="utf-8") as f:
        assert next(csv.DictReader(f))["categorie"] == "orthographe"
