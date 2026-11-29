"""Whisper large-v3, et base commune aux modèles de la famille Whisper (Kiriku)."""

from __future__ import annotations

from .base import FREQUENCE, ModeleASR

DUREE_FENETRE_S = 30  # Whisper traite des fenêtres de 30 s ; au-delà, transcription longue séquentielle


class ModeleWhisper(ModeleASR):
    """Whisper via transformers (WhisperForConditionalGeneration).

    Options (configs/models.yaml) :
      language : None = détection automatique (le wolof n'a pas de jeton de langue dans Whisper)
      task     : "transcribe" (jamais "translate")
      dtype    : "float16" sur GPU, ignoré sur CPU (float32)
      num_beams, max_new_tokens : paramètres de décodage
    """

    def charger(self) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        dtype = getattr(torch, self.options.get("dtype") or "float16") if self.device != "cpu" else torch.float32
        self.dtype = dtype
        self.processor = WhisperProcessor.from_pretrained(self.model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.model_id, dtype=dtype)
        self.model.to(self.device).eval()

    def _parametres_generation(self) -> dict:
        params = {"task": self.options.get("task") or "transcribe"}
        if self.options.get("language"):
            params["language"] = self.options["language"]
        for cle in ("num_beams", "max_new_tokens"):
            if self.options.get(cle) is not None:
                params[cle] = self.options[cle]
        return params

    def transcrire_signal(self, signal) -> str:
        import torch

        extracteur = self.processor.feature_extractor
        long = len(signal) > DUREE_FENETRE_S * FREQUENCE
        if long:
            # transcription longue : pas de troncature, masque d'attention requis
            entrees = extracteur(signal, sampling_rate=FREQUENCE, return_tensors="pt", truncation=False,
                                 padding="longest", return_attention_mask=True)
        else:
            entrees = extracteur(signal, sampling_rate=FREQUENCE, return_tensors="pt")
        caracteristiques = entrees.input_features.to(self.device, dtype=self.dtype)
        params = self._parametres_generation()
        if long:
            params.update(attention_mask=entrees.attention_mask.to(self.device), return_timestamps=True)
        with torch.inference_mode():
            ids = self.model.generate(caracteristiques, **params)
        return self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def detecter_langue(self, signal) -> str:
        """Langue détectée par Whisper (diagnostic : sous quel code le wolof est-il reconnu ?)."""
        import torch

        entrees = self.processor.feature_extractor(signal, sampling_rate=FREQUENCE, return_tensors="pt")
        with torch.inference_mode():
            jeton = self.model.detect_language(entrees.input_features.to(self.device, dtype=self.dtype))
        return self.processor.tokenizer.decode(jeton[0]).strip("<|>")


class WhisperV3(ModeleWhisper):
    cle = "whisper"
