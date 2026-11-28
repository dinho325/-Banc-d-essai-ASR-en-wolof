"""Kiriku-Wolof-ASR (AI Hub Senegal)."""

from .base import ModeleASR


class Kiriku(ModeleASR):
    def charger(self) -> None:
        raise NotImplementedError

    def transcrire(self, audio_path: str) -> str:
        raise NotImplementedError
