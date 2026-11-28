"""Interface commune aux trois modèles."""

from abc import ABC, abstractmethod


class ModeleASR(ABC):
    @abstractmethod
    def charger(self) -> None:
        """Charge les poids (hors mesure du temps)."""

    @abstractmethod
    def transcrire(self, audio_path: str) -> str:
        """Transcrit un fichier audio."""
