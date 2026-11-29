"""Mesure du temps de calcul.

Seule l'inférence est chronométrée : chargement du modèle et lecture du fichier sont exclus.
Sur GPU, les calculs sont asynchrones : on synchronise avant et après la mesure.
"""

from __future__ import annotations

import time

from .base import charger_audio


def _synchroniser(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def chronometrer_signal(modele, signal) -> tuple[str, float]:
    """Retourne (texte, secondes d'inférence) pour un signal déjà chargé."""
    _synchroniser(modele.device)
    debut = time.perf_counter()
    texte = modele.transcrire_signal(signal)
    _synchroniser(modele.device)
    return texte, time.perf_counter() - debut


def transcrire_chronometre(modele, audio_path):
    """Retourne (texte, secondes). Le fichier est lu avant le départ du chronomètre."""
    return chronometrer_signal(modele, charger_audio(audio_path))


def chauffer(modele, signal, tours: int = 1) -> None:
    """Tours de chauffe non mesurés : le premier appel paie l'initialisation (noyaux CUDA, caches)."""
    for _ in range(tours):
        chronometrer_signal(modele, signal)
