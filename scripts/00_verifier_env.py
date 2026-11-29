"""Vérifie que l'environnement est prêt : Python, GPU, FFmpeg, paquets, jeton et accès aux modèles.

Usage : python scripts/00_verifier_env.py [--sans-reseau]
Code de sortie 0 si tout est OK, 1 sinon.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

PAQUETS = [
    "torch", "torchaudio", "transformers", "accelerate", "datasets", "huggingface_hub",
    "soundfile", "librosa", "jiwer", "rapidfuzz", "gradio", "pandas", "yaml", "tqdm",
]
JEUX_DE_DONNEES = {
    "google/fleurs": ["data/wo_sn/test.tsv", "data/wo_sn/audio/test.tar.gz"],
    "galsenai/wolof-audio-data": [],
}

echecs: list[str] = []


def ok(msg: str) -> None:
    print(f"  OK     {msg}")


def avert(msg: str) -> None:
    print(f"  ATTENTION {msg}")


def echec(msg: str) -> None:
    print(f"  ECHEC  {msg}")
    echecs.append(msg)


def charger_env() -> None:
    """Lit .env (KEY=VALUE) sans écraser les variables déjà définies."""
    fichier = RACINE / ".env"
    if not fichier.exists():
        return
    for ligne in fichier.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, valeur = ligne.split("=", 1)
            if valeur.strip():
                os.environ.setdefault(cle.strip(), valeur.strip())


def verifier_python() -> None:
    print("\n[Python]")
    v = sys.version_info
    msg = f"Python {v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) <= (3, 13):
        ok(msg)
    else:
        avert(f"{msg} : testé sur 3.10 à 3.13 (torch peut manquer pour d'autres versions)")


def verifier_paquets() -> None:
    print("\n[Paquets]")
    for nom in PAQUETS:
        try:
            module = importlib.import_module(nom)
            ok(f"{nom} {getattr(module, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001
            echec(f"{nom} introuvable ({exc.__class__.__name__}) : pip install -r requirements.txt")
    try:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) < Version("4.44"):
            echec("transformers < 4.44")
    except Exception:  # noqa: BLE001
        pass
    try:
        importlib.import_module("asr_wolof")
        ok("asr_wolof importable")
    except Exception:  # noqa: BLE001
        echec("asr_wolof non importable : pip install -e .")


def verifier_materiel() -> None:
    print("\n[Matériel]")
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            ok(f"GPU {p.name}, {p.total_memory / 1e9:.1f} Go")
            if p.total_memory < 14e9:
                avert("moins de 14 Go de VRAM : charger un seul modèle à la fois, en float16")
        else:
            avert("pas de GPU : l'inférence sera très lente (utiliser Colab avec GPU T4)")
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        ok("ffmpeg disponible")
    else:
        echec("ffmpeg introuvable dans le PATH")
    libre = shutil.disk_usage(RACINE).free / 1e9
    (ok if libre > 20 else avert)(f"{libre:.0f} Go libres sur le disque (prévoir ~20 Go : modèles + audio)")


def verifier_hf(sans_reseau: bool) -> None:
    print("\n[Hugging Face]")
    jeton = os.environ.get("HF_TOKEN")
    if not jeton:
        try:
            from huggingface_hub import get_token

            jeton = get_token()
        except Exception:  # noqa: BLE001
            jeton = None
    if not jeton:
        echec("aucun jeton : définir HF_TOKEN (.env ou secret Colab) ou lancer `hf auth login`")
        return
    ok("jeton trouvé")
    if sans_reseau:
        return

    import yaml
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=jeton)
    try:
        ok(f"connecté en tant que {api.whoami()['name']}")
    except Exception as exc:  # noqa: BLE001
        echec(f"jeton refusé ({exc.__class__.__name__})")
        return

    print("\n[Modèles]")
    config = yaml.safe_load((RACINE / "configs" / "models.yaml").read_text(encoding="utf-8"))
    for cle, params in config.items():
        model_id = params["model_id"]
        try:
            hf_hub_download(model_id, "config.json", token=jeton)
            ok(f"{cle}: {model_id} accessible")
        except Exception as exc:  # noqa: BLE001
            nom = exc.__class__.__name__
            if "Gated" in nom:
                echec(f"{cle}: accepter les conditions sur https://huggingface.co/{model_id}")
            else:
                echec(f"{cle}: {model_id} inaccessible ({nom})")
        if cle == "mms":
            fichier = f"adapter.{params['target_lang']}.safetensors"
            if api.file_exists(model_id, fichier):
                ok(f"mms: adaptateur {fichier} présent")
            else:
                echec(f"mms: adaptateur {fichier} absent")

    print("\n[Jeux de données]")
    for repo, fichiers in JEUX_DE_DONNEES.items():
        try:
            api.dataset_info(repo)
            manquants = [f for f in fichiers if not api.file_exists(repo, f, repo_type="dataset")]
            if manquants:
                echec(f"{repo}: fichiers manquants {manquants}")
            else:
                ok(f"{repo} accessible")
        except Exception as exc:  # noqa: BLE001
            echec(f"{repo} inaccessible ({exc.__class__.__name__})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sans-reseau", action="store_true", help="ne pas interroger Hugging Face")
    args = parser.parse_args()

    charger_env()
    verifier_python()
    verifier_paquets()
    verifier_materiel()
    verifier_hf(args.sans_reseau)

    print()
    if echecs:
        print(f"{len(echecs)} problème(s) à corriger.")
        sys.exit(1)
    print("Environnement prêt.")


if __name__ == "__main__":
    main()
