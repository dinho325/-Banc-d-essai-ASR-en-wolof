"""Transcrit le jeu de test avec un modèle.

Écrit results/predictions/<modele>_<condition>.csv au fil de l'eau : relancer la même commande
reprend là où elle s'était arrêtée. Un seul modèle est chargé par exécution (mémoire du T4).

Exemples :
  python scripts/02_transcrire.py --model whisper                    # 16 kHz, tout le jeu de test
  python scripts/02_transcrire.py --model mms --condition 8k
  python scripts/02_transcrire.py --model kiriku --limite 5          # essai (results/predictions/essai/)
  python scripts/02_transcrire.py --model whisper --model-id openai/whisper-tiny --limite 3   # test sans GPU
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from asr_wolof.models import CLES, creer_modele  # noqa: E402
from asr_wolof.models.execution import transcrire_manifeste  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=CLES)
    parser.add_argument("--condition", default="16k", choices=["16k", "8k"])
    parser.add_argument("--source", choices=["fleurs", "groupe"], help="ne transcrire qu'une source")
    parser.add_argument("--limite", type=int, help="ne transcrire que les N premières lignes (essai)")
    parser.add_argument("--manifeste", type=Path, default=RACINE / "data" / "manifests" / "test.csv")
    parser.add_argument("--sortie", type=Path, help="fichier de prédictions (défaut : results/predictions/…)")
    parser.add_argument("--model-id", help="remplace le model_id de configs/models.yaml (essais)")
    parser.add_argument("--device", help="cuda ou cpu (défaut : cuda si disponible)")
    args = parser.parse_args()

    from tqdm import tqdm

    with args.manifeste.open(encoding="utf-8", newline="") as f:
        lignes = [l for l in csv.DictReader(f) if l["condition"] == args.condition]
    if args.source:
        lignes = [l for l in lignes if l["source"] == args.source]
    if args.limite:
        lignes = lignes[: args.limite]
    dossier = RACINE / "results" / "predictions"
    if args.limite or args.model_id:
        dossier = dossier / "essai"  # les essais ne se mélangent pas aux vrais résultats
    sortie = args.sortie or dossier / f"{args.model}_{args.condition}.csv"

    modele = creer_modele(args.model, RACINE / "configs" / "models.yaml", device=args.device, model_id=args.model_id)
    print(f"Modèle : {modele.model_id} ({args.model}) sur {modele.device}")
    print(f"Jeu    : {len(lignes)} lignes, condition {args.condition}" + (f", source {args.source}" if args.source else ""))
    print(f"Sortie : {sortie.relative_to(RACINE) if sortie.is_relative_to(RACINE) else sortie}")

    debut = time.perf_counter()
    modele.charger()
    print(f"Chargement : {time.perf_counter() - debut:.1f} s (exclu des mesures)")

    resume = transcrire_manifeste(modele, lignes, sortie, RACINE, progression=lambda x: tqdm(x, unit="fichier"))
    print(f"\n{resume['transcrits']} transcrit(s), {resume['deja_faits']} déjà présent(s) sur {resume['total']}")
    if resume["transcrits"]:
        rtf = resume["temps_inference_s"] / resume["duree_audio_s"]
        print(f"Audio {resume['duree_audio_s']:.0f} s, inférence {resume['temps_inference_s']:.0f} s, RTF {rtf:.3f}")
        if resume["hypotheses_vides"]:
            print(f"ATTENTION : {resume['hypotheses_vides']} transcription(s) vide(s)")


if __name__ == "__main__":
    main()
