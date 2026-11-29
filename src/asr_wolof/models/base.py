"""Interface commune aux trois modèles."""

from __future__ import annotations

from abc import ABC, abstractmethod

FREQUENCE = 16000


def charger_audio(audio_path: str, frequence: int = FREQUENCE):
    """Lit un fichier audio en float32 mono à `frequence` Hz (rééchantillonne si besoin)."""
    import numpy as np
    import soundfile as sf

    signal, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    if sr != frequence:
        import librosa

        signal = librosa.resample(signal, orig_sr=sr, target_sr=frequence)
    return np.ascontiguousarray(signal, dtype=np.float32)


def choisir_device(device: str | None = None) -> str:
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def nom_device(device: str) -> str:
    """Nom lisible du matériel, écrit dans les prédictions (ex. « cuda:Tesla T4 »)."""
    if device.startswith("cuda"):
        import torch

        return f"cuda:{torch.cuda.get_device_name(0)}"
    return device


class ModeleASR(ABC):
    """Un modèle se charge une fois (`charger`), puis transcrit des signaux 16 kHz mono.

    La lecture du fichier audio est séparée de l'inférence pour que le chronomètre
    ne mesure que le modèle.
    """

    cle: str = ""

    def __init__(self, model_id: str, device: str | None = None, **options):
        self.model_id = model_id
        self.device = choisir_device(device)
        self.options = options

    @abstractmethod
    def charger(self) -> None:
        """Charge les poids (hors mesure du temps)."""

    @abstractmethod
    def transcrire_signal(self, signal) -> str:
        """Transcrit un signal float32 mono à 16 kHz."""

    def transcrire(self, audio_path: str) -> str:
        """Transcrit un fichier audio."""
        return self.transcrire_signal(charger_audio(audio_path))

    def decharger(self) -> None:
        """Libère la mémoire GPU (utile pour enchaîner plusieurs modèles dans un même processus)."""
        import gc

        for attribut in ("model", "processor"):
            if hasattr(self, attribut):
                delattr(self, attribut)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
