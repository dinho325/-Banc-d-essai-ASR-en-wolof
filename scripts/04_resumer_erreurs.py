"""Synthèse des erreurs annotées à la main (results/error_analysis/erreurs.csv).

    python scripts/04_resumer_erreurs.py

Vérifie les catégories (configs/eval.yaml), compte les erreurs par modèle et par catégorie,
écrit results/error_analysis/resume.csv et la figure results/figures/erreurs_categories.png.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from asr_wolof.evaluation.erreurs import NON_ANNOTEE, lire_erreurs, resumer_erreurs  # noqa: E402
from asr_wolof.evaluation.resultats import _ordre  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--erreurs", type=Path, default=RACINE / "results" / "error_analysis" / "erreurs.csv")
    p.add_argument("--config", type=Path, default=RACINE / "configs" / "eval.yaml")
    p.add_argument("--sortie", type=Path, default=RACINE / "results")
    p.add_argument("--sans-figure", action="store_true")
    args = p.parse_args()

    import yaml

    categories = yaml.safe_load(args.config.read_text(encoding="utf-8"))["erreurs"]["categories"]
    erreurs = lire_erreurs(args.erreurs)
    if not erreurs:
        sys.exit(f"{args.erreurs} est vide : lancer d'abord scripts/03_evaluer.py")
    comptes, avertissements = resumer_erreurs(erreurs, categories)
    for a in avertissements:
        print("  ! " + a)

    modeles = sorted({m for m, _ in comptes}, key=_ordre)
    colonnes = categories + [NON_ANNOTEE]
    lignes = [{"model": m, **{c: comptes.get((m, c), 0) for c in colonnes},
               "total": sum(n for (mm, _), n in comptes.items() if mm == m)} for m in modeles]
    lignes.append({"model": "total", **{c: sum(comptes.get((m, c), 0) for m in modeles) for c in colonnes},
                   "total": len(erreurs)})
    chemin = args.sortie / "error_analysis" / "resume.csv"
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", *colonnes, "total"], lineterminator="\n")
        w.writeheader()
        w.writerows(lignes)

    largeur = max(len(c) for c in colonnes)
    print(f"{'':10}" + "".join(f"{c:>{largeur + 1}}" for c in colonnes) + "  total")
    for l in lignes:
        print(f"{l['model']:10}" + "".join(f"{l[c]:>{largeur + 1}}" for c in colonnes) + f"  {l['total']:>5}")
    annotees = len(erreurs) - lignes[-1][NON_ANNOTEE]
    print(f"\n{annotees} / {len(erreurs)} erreur(s) annotée(s) -> {chemin}")

    if annotees and not args.sans_figure:
        from asr_wolof.evaluation.figures import figure_categories

        print("Figure :", figure_categories({k: v for k, v in comptes.items() if k[1] != NON_ANNOTEE},
                                            args.sortie / "figures" / "erreurs_categories.png", categories))


if __name__ == "__main__":
    main()
