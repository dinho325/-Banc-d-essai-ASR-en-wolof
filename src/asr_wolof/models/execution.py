"""Transcription d'un manifeste avec reprise : chaque prédiction est écrite dès qu'elle est prête.

Si Colab coupe, relancer la même commande reprend après la dernière ligne écrite.
Format de sortie (CONTRIBUTING.md) :
  id, condition, model, hypothesis, audio_duration_s, inference_time_s, device
"""

from __future__ import annotations

import csv
from pathlib import Path

from .base import FREQUENCE, charger_audio, nom_device
from .chrono import chauffer, chronometrer_signal

COLONNES_PREDICTIONS = ["id", "condition", "model", "hypothesis", "audio_duration_s", "inference_time_s", "device"]


def deja_faits(sortie: Path) -> set[tuple[str, str]]:
    """Couples (id, condition) déjà présents dans le fichier de prédictions."""
    if not Path(sortie).exists():
        return set()
    with Path(sortie).open(encoding="utf-8", newline="") as f:
        return {(l["id"], l["condition"]) for l in csv.DictReader(f)}


def transcrire_manifeste(modele, lignes: list[dict], sortie: Path, racine: Path = Path("."),
                         progression=None) -> dict:
    """Transcrit les lignes du manifeste absentes de `sortie`. Retourne un résumé chiffré.

    `modele` doit être chargé. `progression` : fonction d'enveloppe optionnelle (ex. tqdm).
    """
    sortie = Path(sortie)
    faits = deja_faits(sortie)
    a_faire = [l for l in lignes if (l["id"], l["condition"]) not in faits]
    resume = {"total": len(lignes), "deja_faits": len(lignes) - len(a_faire), "transcrits": 0,
              "duree_audio_s": 0.0, "temps_inference_s": 0.0, "hypotheses_vides": 0}
    if not a_faire:
        return resume

    manquants = [l["audio_path"] for l in a_faire if not (Path(racine) / l["audio_path"]).exists()]
    if manquants:
        raise FileNotFoundError(f"{len(manquants)} fichier(s) audio absent(s), par ex. {manquants[0]} : "
                                "lancer d'abord scripts/01_preparer_donnees.py")

    chauffer(modele, charger_audio(str(Path(racine) / a_faire[0]["audio_path"])))
    device = nom_device(modele.device)

    sortie.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not sortie.exists() or sortie.stat().st_size == 0
    with sortie.open("a", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES_PREDICTIONS, lineterminator="\n")
        if nouveau:
            ecrivain.writeheader()
        for ligne in (progression(a_faire) if progression else a_faire):
            signal = charger_audio(str(Path(racine) / ligne["audio_path"]))
            texte, secondes = chronometrer_signal(modele, signal)
            texte = " ".join(texte.split())  # une ligne CSV par prédiction
            duree = len(signal) / FREQUENCE
            ecrivain.writerow({"id": ligne["id"], "condition": ligne["condition"], "model": modele.cle,
                               "hypothesis": texte, "audio_duration_s": f"{duree:.3f}",
                               "inference_time_s": f"{secondes:.4f}", "device": device})
            f.flush()
            resume["transcrits"] += 1
            resume["duree_audio_s"] += duree
            resume["temps_inference_s"] += secondes
            resume["hypotheses_vides"] += not texte
    return resume
