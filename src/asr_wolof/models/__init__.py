"""Modèles ASR (membre 2)."""

from __future__ import annotations

from pathlib import Path

CLES = ("whisper", "mms", "kiriku")


def classe_modele(cle: str):
    if cle == "whisper":
        from .whisper_v3 import WhisperV3

        return WhisperV3
    if cle == "mms":
        from .mms_wolof import MMSWolof

        return MMSWolof
    if cle == "kiriku":
        from .kiriku import Kiriku

        return Kiriku
    raise ValueError(f"modèle inconnu : {cle} (attendu : {', '.join(CLES)})")


def creer_modele(cle: str, config: dict | Path | None = None, device: str | None = None, **surcharges):
    """Instancie un modèle à partir de configs/models.yaml (ou d'un dict déjà lu).

    `surcharges` remplace des options de la config (ex. model_id="openai/whisper-tiny" pour un essai).
    """
    if config is None or isinstance(config, (str, Path)):
        import yaml

        chemin = Path(config) if config else Path(__file__).resolve().parents[3] / "configs" / "models.yaml"
        config = yaml.safe_load(chemin.read_text(encoding="utf-8"))
    options = {**config[cle], **{k: v for k, v in surcharges.items() if v is not None}}
    model_id = options.pop("model_id")
    return classe_modele(cle)(model_id, device=device, **options)
