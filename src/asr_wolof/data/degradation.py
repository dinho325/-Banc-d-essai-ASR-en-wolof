"""Simulation d'un canal téléphonique."""

from __future__ import annotations

from pathlib import Path


def degrader_signal(signal, frequence: int = 16000, frequence_telephone: int = 8000):
    """Sous-échantillonne à `frequence_telephone` puis revient à `frequence`.

    Tout ce qui dépasse frequence_telephone / 2 (4 kHz) est perdu, comme au téléphone ;
    la longueur du signal est conservée.
    """
    import librosa

    bas = librosa.resample(signal, orig_sr=frequence, target_sr=frequence_telephone)
    retour = librosa.resample(bas, orig_sr=frequence_telephone, target_sr=frequence)
    return librosa.util.fix_length(retour, size=len(signal))


def degrader_8k(entree: Path, sortie: Path, frequence: int = 16000, frequence_telephone: int = 8000) -> None:
    """Sous-échantillonne à 8 kHz, puis revient à 16 kHz (entrée attendue par les modèles)."""
    import librosa
    import soundfile as sf

    signal, _ = librosa.load(entree, sr=frequence, mono=True)
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    sf.write(sortie, degrader_signal(signal, frequence, frequence_telephone), frequence, subtype="PCM_16")
