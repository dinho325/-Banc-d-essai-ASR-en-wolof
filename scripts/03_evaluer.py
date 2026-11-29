"""Calcule WER, CER, RTF et prépare les erreurs à annoter.

    python scripts/03_evaluer.py                  # métriques, comparaisons, figures, échantillon d'erreurs
    python scripts/03_evaluer.py --sans-figures
    python scripts/03_evaluer.py --tirer-erreurs  # retire l'échantillon (refusé s'il est déjà annoté)

Entrées : results/predictions/<modele>_<condition>.csv, data/manifests/test.csv, configs/eval.yaml.
Sorties : results/metrics/{metriques,comparaisons}.csv, results/metrics/resume.md,
          results/figures/*.png, results/error_analysis/erreurs.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from asr_wolof.evaluation import erreurs as E  # noqa: E402
from asr_wolof.evaluation.diagnostics import COLONNES_DIAGNOSTICS, diagnostiquer  # noqa: E402
from asr_wolof.evaluation.resultats import (  # noqa: E402
    COLONNES_COMPARAISONS, COLONNES_METRIQUES, _ordre, comparer_modeles, ecrire_csv, evaluer, joindre,
    lire_manifeste, lire_predictions, tableau_markdown,
)


def _v(x: float, decimales: int = 1) -> str:
    """Nombre à la française (virgule décimale)."""
    return f"{x:.{decimales}f}".replace(".", ",")


def charger_config(chemin: Path) -> dict:
    import yaml

    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, default=RACINE / "results" / "predictions")
    p.add_argument("--manifeste", type=Path, default=RACINE / "data" / "manifests" / "test.csv")
    p.add_argument("--config", type=Path, default=RACINE / "configs" / "eval.yaml")
    p.add_argument("--sortie", type=Path, default=RACINE / "results")
    p.add_argument("--sans-figures", action="store_true")
    p.add_argument("--tirer-erreurs", action="store_true", help="refaire le tirage des erreurs à annoter")
    p.add_argument("--forcer", action="store_true", help="avec --tirer-erreurs : écraser même un fichier annoté")
    return p.parse_args()
