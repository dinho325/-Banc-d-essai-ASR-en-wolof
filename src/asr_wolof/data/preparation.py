"""Téléchargement de FLEURS, lecture des phrases du groupe, conversion audio et manifeste."""

from __future__ import annotations

import csv
import tarfile
from pathlib import Path

COLONNES_MANIFESTE = ["id", "audio_path", "reference", "source", "condition", "categorie", "locuteur"]
EXTENSIONS_AUDIO = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus")


def telecharger_fleurs(dossier: Path, repo: str = "google/fleurs", config: str = "wo_sn",
                       split: str = "test", audio: bool = True) -> tuple[Path, Path]:
    """Télécharge le TSV (et l'archive audio) de FLEURS, puis extrait les WAV.

    Retourne (chemin du TSV, dossier des WAV d'origine). Les téléchargements déjà faits sont réutilisés.
    """
    from huggingface_hub import hf_hub_download

    dossier = Path(dossier)
    tsv = Path(hf_hub_download(repo, f"data/{config}/{split}.tsv", repo_type="dataset", local_dir=dossier))
    dossier_wav = dossier / config / split
    if audio and not (dossier_wav / ".extrait").exists():
        archive = hf_hub_download(repo, f"data/{config}/audio/{split}.tar.gz", repo_type="dataset", local_dir=dossier)
        dossier_wav.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            for membre in tar.getmembers():
                if membre.isfile() and membre.name.endswith(".wav"):
                    membre.name = Path(membre.name).name  # aplatit l'arborescence de l'archive
                    tar.extract(membre, dossier_wav, filter="data")
        (dossier_wav / ".extrait").touch()
    return tsv, dossier_wav


def lire_fleurs(tsv: Path) -> list[dict]:
    """Lit le TSV de FLEURS et attribue les id fleurs_0001…

    Ordre : identifiant de phrase FLEURS, puis nom de fichier (une même phrase est lue par plusieurs
    locuteurs). C'est l'ordre du manifeste d'origine. La référence est la transcription brute
    (casse et ponctuation conservées) ; FLEURS ne fournit pas d'identifiant de locuteur.
    """
    lignes = []
    for brut in Path(tsv).read_text(encoding="utf-8").splitlines():
        if not brut.strip():
            continue
        champs = brut.split("\t")
        lignes.append({"phrase_id": int(champs[0]), "fichier": champs[1], "reference": champs[2],
                       "num_samples": int(champs[5]), "genre": champs[6]})
    lignes.sort(key=lambda l: (l["phrase_id"], l["fichier"]))
    for i, ligne in enumerate(lignes, 1):
        ligne.update(id=f"fleurs_{i:04d}", source="fleurs", categorie="standard", locuteur="")
    return lignes


def trouver_audio(dossier: Path, id_: str) -> Path | None:
    for ext in EXTENSIONS_AUDIO:
        chemin = Path(dossier) / f"{id_}{ext}"
        if chemin.exists():
            return chemin
    return None


def lire_groupe(phrases_csv: Path, dossier_audio: Path) -> tuple[list[dict], list[str]]:
    """Lit groupe_phrases.csv. Retourne (phrases prêtes, avertissements).

    Une phrase n'est retenue que si sa référence est remplie et son audio présent
    (groupe_001.wav, .m4a, .mp3…).
    """
    pretes, avertissements = [], []
    with Path(phrases_csv).open(encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            reference = (ligne.get("reference") or "").strip()
            audio = trouver_audio(dossier_audio, ligne["id"])
            if not reference:
                avertissements.append(f"{ligne['id']} : référence vide")
                continue
            if audio is None:
                avertissements.append(f"{ligne['id']} : audio absent de {dossier_audio}")
                continue
            if not (ligne.get("relecteur") or "").strip():
                avertissements.append(f"{ligne['id']} : pas encore relue (colonne relecteur vide)")
            pretes.append({"id": ligne["id"], "reference": reference, "source": "groupe",
                           "categorie": ligne.get("categorie") or "standard",
                           "locuteur": ligne.get("locuteur", ""), "audio_origine": audio})
    return pretes, avertissements


def decoder_ffmpeg(entree: Path, frequence: int = 16000):
    """Décode n'importe quel format lu par FFmpeg (m4a des téléphones…) en mono float32.

    L'exécutable est pris dans la variable FFMPEG, sinon dans le PATH.
    """
    import os
    import shutil
    import subprocess

    import numpy as np

    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(f"{entree} : format non lu par soundfile et FFmpeg introuvable "
                           "(l'installer, ou définir la variable FFMPEG)")
    r = subprocess.run([exe, "-nostdin", "-loglevel", "error", "-i", str(entree),
                        "-ac", "1", "-ar", str(frequence), "-f", "f32le", "-"],
                       capture_output=True)
    if r.returncode:
        raise RuntimeError(f"FFmpeg n'a pas pu lire {entree} : "
                           f"{r.stderr.decode('utf-8', 'replace').strip()}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def lire_audio(entree: Path, frequence: int = 16000):
    """Lit un fichier audio en mono à `frequence` : soundfile (wav, flac, mp3, ogg), sinon FFmpeg.

    soundfile est appelé directement : selon sa version, librosa.load bascule sur audioread
    (déprécié, erreurs différentes) ou échoue ; ici le comportement ne dépend pas de librosa.
    """
    import librosa
    import soundfile as sf

    try:
        signal, origine = sf.read(entree, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        return decoder_ffmpeg(entree, frequence)
    signal = signal.mean(axis=1)
    if origine != frequence:
        signal = librosa.resample(signal, orig_sr=origine, target_sr=frequence)
    return signal


def convertir_audio(entree: Path, sortie: Path, frequence: int = 16000) -> float:
    """Convertit en WAV mono PCM 16 bits à `frequence`. Retourne la durée en secondes."""
    import soundfile as sf

    signal = lire_audio(entree, frequence)
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    sf.write(sortie, signal, frequence, subtype="PCM_16")
    return len(signal) / frequence


def chemin_audio(id_: str, condition: str) -> str:
    """Chemin relatif à la racine du dépôt, tel qu'écrit dans le manifeste."""
    return f"data/processed/{condition}/{id_}.wav"


def construire_manifeste(sortie: Path, entrees: list[dict], conditions=("16k", "8k")) -> list[dict]:
    """Écrit le manifeste CSV (colonnes : voir CONTRIBUTING.md) : toutes les lignes 16k, puis 8k."""
    lignes = [
        {"id": e["id"], "audio_path": chemin_audio(e["id"], condition), "reference": e["reference"],
         "source": e["source"], "condition": condition, "categorie": e["categorie"], "locuteur": e["locuteur"]}
        for condition in conditions
        for e in entrees
    ]
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    with Path(sortie).open("w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES_MANIFESTE, lineterminator="\n")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    return lignes
