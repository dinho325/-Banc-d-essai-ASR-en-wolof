"""Kiriku-Wolof-ASR (AI Hub Senegal) : whisper-large-v2 affiné sur du wolof.

Même architecture que Whisper : on réutilise ModeleWhisper, sans jeton de langue forcé.
Modèle « gated » : accepter les conditions sur sa page Hugging Face et fournir HF_TOKEN.
"""

from __future__ import annotations

from .whisper_v3 import ModeleWhisper


class Kiriku(ModeleWhisper):
    cle = "kiriku"
