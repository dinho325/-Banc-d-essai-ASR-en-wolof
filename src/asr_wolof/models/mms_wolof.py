"""MMS avec adaptateur wolof."""

from .base import ModeleASR


class MMSWolof(ModeleASR):
    def charger(self) -> None:
        raise NotImplementedError

    def transcrire(self, audio_path: str) -> str:
        raise NotImplementedError
