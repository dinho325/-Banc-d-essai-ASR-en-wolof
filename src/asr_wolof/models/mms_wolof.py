"""MMS (facebook/mms-1b-all) avec adaptateur wolof.

wav2vec 2.0 + tête CTC : pas de génération autorégressive, donc pas d'hallucination,
mais pas de modèle de langue non plus (orthographe lettre par lettre).
Licence CC-BY-NC 4.0 : usage non commercial uniquement.
"""

from __future__ import annotations

from .base import FREQUENCE, ModeleASR


class MMSWolof(ModeleASR):
    cle = "mms"

    def charger(self) -> None:
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        langue = self.options.get("target_lang") or "wol"
        nom_dtype = self.options.get("dtype") or "float32"
        self.dtype = getattr(torch, nom_dtype) if self.device != "cpu" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.set_target_lang(langue)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id)
        self.model.load_adapter(langue)
        self.model.to(self.device, dtype=self.dtype).eval()

    def transcrire_signal(self, signal) -> str:
        import torch

        entrees = self.processor.feature_extractor(signal, sampling_rate=FREQUENCE, return_tensors="pt")
        valeurs = entrees.input_values.to(self.device, dtype=self.dtype)
        with torch.inference_mode():
            logits = self.model(valeurs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        return self.processor.tokenizer.decode(ids).strip()
