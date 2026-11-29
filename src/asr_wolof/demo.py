"""Démo Gradio : un même audio transcrit par les trois modèles, côte à côte.

La logique (chargement paresseux, transcription chronométrée, WER indicatif) est séparée de
l'interface pour être testable sans Gradio ni GPU.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .models import CLES, creer_modele
from .models.base import FREQUENCE
from .models.chrono import chauffer, chronometrer_signal

NOMS = {"whisper": "Whisper large-v3", "mms": "MMS-1b-all (wol)", "kiriku": "Kiriku"}
COLONNES = ["Modèle", "Transcription", "Langue détectée", "Inférence (s)", "RTF", "WER indicatif", "CER indicatif"]


def taux_erreur(reference: str, hypothese: str) -> tuple[float, float]:
    """WER et CER après une normalisation simple (minuscules, ponctuation retirée).

    Indicatif seulement : la normalisation officielle du projet est dans asr_wolof.evaluation.
    """
    import jiwer

    from .data.fuite import normaliser_pour_comparaison

    ref = normaliser_pour_comparaison(reference)
    hyp = normaliser_pour_comparaison(hypothese)
    if not ref:
        return float("nan"), float("nan")
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp)


class Demo:
    """Garde les modèles chargés entre deux requêtes (le chargement prend une à deux minutes)."""

    def __init__(self, cles=CLES, device: str | None = None, surcharges: dict | None = None,
                 fabrique=creer_modele):
        self.cles = tuple(cles)
        self.device = device
        self.surcharges = surcharges or {}
        self.fabrique = fabrique
        self.modeles: dict = {}

    def nom(self, cle: str) -> str:
        """Nom affiché ; l'identifiant réel quand le modèle est remplacé pour un essai."""
        remplace = self.surcharges.get(cle, {}).get("model_id")
        return f"{cle} : {remplace}" if remplace else NOMS.get(cle, cle)

    def modele(self, cle: str):
        if cle not in self.modeles:
            m = self.fabrique(cle, device=self.device, **self.surcharges.get(cle, {}))
            m.charger()
            chauffer(m, _silence(1.0))  # le premier appel paie l'initialisation CUDA
            self.modeles[cle] = m
        return self.modeles[cle]

    def transcrire(self, signal, cles=None, telephone: bool = False, reference: str = "") -> list[list]:
        """Une ligne par modèle, dans l'ordre de COLONNES."""
        if telephone:
            from .data.degradation import degrader_signal

            signal = degrader_signal(signal, FREQUENCE, 8000)
        duree = len(signal) / FREQUENCE
        lignes = []
        for cle in cles or self.cles:
            m = self.modele(cle)
            texte, secondes = chronometrer_signal(m, signal)
            langue = m.detecter_langue(signal) if hasattr(m, "detecter_langue") else "—"
            wer, cer = taux_erreur(reference, texte) if reference.strip() else (None, None)
            lignes.append([self.nom(cle), texte, langue, round(secondes, 2),
                           round(secondes / duree, 3) if duree else None,
                           _pourcent(wer), _pourcent(cer)])
        return lignes


def _silence(secondes: float):
    import numpy as np

    return np.zeros(int(secondes * FREQUENCE), dtype=np.float32)


def _pourcent(x):
    return None if x is None or x != x else f"{100 * x:.1f} %"


def exemples_fleurs(manifeste: Path, racine: Path, nombre: int = 3) -> list[list]:
    """Quelques phrases FLEURS 16 kHz déjà préparées (audio + référence), si elles existent."""
    if not Path(manifeste).exists():
        return []
    exemples = []
    with open(manifeste, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            chemin = Path(racine) / ligne["audio_path"]
            if ligne["source"] == "fleurs" and ligne["condition"] == "16k" and chemin.exists():
                exemples.append([str(chemin), ligne["reference"]])
                if len(exemples) == nombre:
                    break
    return exemples


def construire_interface(demo: Demo, exemples: list[list] | None = None):
    import gradio as gr

    from .data.preparation import lire_audio

    def lancer(chemin, cles, telephone, reference):
        if not chemin:
            raise gr.Error("Enregistrer ou déposer un audio d'abord.")
        if not cles:
            raise gr.Error("Choisir au moins un modèle.")
        signal = lire_audio(chemin, FREQUENCE)
        if len(signal) / FREQUENCE > 60:
            gr.Warning("Audio de plus d'une minute : la transcription peut être longue.")
        ordre = [c for c in demo.cles if c in cles]
        return demo.transcrire(signal, ordre, telephone, reference or "")

    with gr.Blocks(title="Banc d'essai ASR en wolof") as interface:
        gr.Markdown(
            "# Banc d'essai ASR en wolof\n"
            "Le même audio transcrit par chaque modèle. Le premier passage charge les modèles "
            "(une à deux minutes). La langue détectée montre sous quelle langue Whisper « entend » "
            "le wolof, qui ne figure pas dans sa liste."
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
                reference = gr.Textbox(label="Texte attendu (facultatif, pour le WER indicatif)", lines=2)
            with gr.Column():
                cles = gr.CheckboxGroup(choices=[(demo.nom(c), c) for c in demo.cles],
                                        value=list(demo.cles), label="Modèles")
                telephone = gr.Checkbox(label="Simuler le téléphone (8 kHz)")
                bouton = gr.Button("Transcrire", variant="primary")
        sortie = gr.Dataframe(headers=COLONNES, label="Résultats", wrap=True, interactive=False)
        gr.Markdown(
            "_WER et CER indicatifs : normalisation simple (minuscules, ponctuation retirée). "
            "Les scores officiels du projet sont calculés sur tout le corpus par `scripts/03_evaluer.py`._"
        )
        if exemples:
            gr.Examples(exemples, inputs=[audio, reference], label="Exemples FLEURS")
        bouton.click(lancer, inputs=[audio, cles, telephone, reference], outputs=sortie)
    return interface
