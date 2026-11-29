"""Démo Gradio : transcrire un audio (micro ou fichier) avec les trois modèles.

Exemples :
    python scripts/demo_gradio.py                         # trois modèles, lien local
    python scripts/demo_gradio.py --share                 # lien public temporaire (Colab, Kaggle)
    python scripts/demo_gradio.py --modeles mms kiriku    # sous-ensemble (moins de mémoire)
    python scripts/demo_gradio.py --modeles whisper --model-id whisper=openai/whisper-tiny --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from asr_wolof.demo import Demo, construire_interface, exemples_fleurs  # noqa: E402
from asr_wolof.models import CLES  # noqa: E402


def lire_surcharges(valeurs: list[str]) -> dict:
    surcharges = {}
    for v in valeurs:
        cle, _, model_id = v.partition("=")
        if cle not in CLES or not model_id:
            sys.exit(f"--model-id attend CLE=IDENTIFIANT avec CLE parmi {', '.join(CLES)} : {v!r}")
        surcharges[cle] = {"model_id": model_id}
    return surcharges


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modeles", nargs="+", choices=CLES, default=list(CLES))
    p.add_argument("--model-id", action="append", default=[], metavar="CLE=ID",
                   help="remplace l'identifiant d'un modèle (essai avec un petit modèle)")
    p.add_argument("--device", help="cuda, cpu… (défaut : GPU s'il y en a un)")
    p.add_argument("--precharger", action="store_true", help="charger les modèles avant d'ouvrir la page")
    p.add_argument("--share", action="store_true", help="lien public temporaire Gradio")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    demo = Demo(args.modeles, device=args.device, surcharges=lire_surcharges(args.model_id))
    if args.precharger:
        for cle in demo.cles:
            print(f"Chargement de {cle}…", flush=True)
            demo.modele(cle)
    exemples = exemples_fleurs(RACINE / "data" / "manifests" / "test.csv", RACINE)
    construire_interface(demo, exemples).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
