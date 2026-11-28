"""Transcrit le jeu de test avec un modèle."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["whisper", "mms", "kiriku"])
    parser.add_argument("--condition", default="16k", choices=["16k", "8k"])
    parser.parse_args()
    raise SystemExit("À implémenter : voir les modules de src/asr_wolof/")


if __name__ == "__main__":
    main()
