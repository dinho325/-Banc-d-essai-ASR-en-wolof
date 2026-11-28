"""Whisper large-v3."""

from .base import ModeleASR


class WhisperV3(ModeleASR):
    def charger(self) -> None:
        raise NotImplementedError

    def transcrire(self, audio_path: str) -> str:
        raise NotImplementedError
