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


def ecrire_resume(chemin: Path, metriques, comparaisons, diagnostics, avertissements) -> None:
    """resume.md : tableaux prêts à coller dans le README et le rapport."""
    parties = ["# Résultats\n", "Généré par `scripts/03_evaluer.py`. WER et CER calculés sur tout le corpus ; "
               "intervalle de confiance à 95 % par bootstrap sur les phrases.\n"]
    for condition in sorted({m["condition"] for m in metriques}):
        parties += [f"## Condition {condition}\n", tableau_markdown(metriques, condition), ""]
    if comparaisons:
        parties += ["## Comparaisons deux à deux (WER normalisé, bootstrap apparié)\n",
                    "Écart négatif : A fait mieux que B. Si l'intervalle contient 0, les deux modèles ne sont pas départagés.\n",
                    "| Condition | Jeu | A | B | Écart A − B | IC 95 % | P(A meilleur) |", "|---|---|---|---|---|---|---|"]
        for c in comparaisons:
            parties.append(f"| {c['condition']} | {c['source']} | {c['model_a']} | {c['model_b']} "
                           f"| {_v(100 * c['ecart_wer'])} pts | {_v(100 * c['ecart_bas'])} / {_v(100 * c['ecart_haut'])} "
                           f"| {_v(c['proportion_a_meilleur'], 2)} |")
        parties.append("")
    if diagnostics:
        parties += ["## Sorties suspectes (hallucinations)\n",
                    "Part des phrases dont l'hypothèse contient une autre écriture que l'alphabet latin, est plus de "
                    "deux fois plus longue que la référence, ou contient une boucle de répétition.\n",
                    "| Modèle | Condition | Jeu | Autre écriture | Trop longues | Répétitions | Mots produits / attendus "
                    "| Écritures (phrases) |", "|---|---|---|---|---|---|---|---|"]
        for d in diagnostics:
            parties.append(f"| {d['model']} | {d['condition']} | {d['source']} | {_v(100 * d['autre_ecriture'])} % "
                           f"| {_v(100 * d['trop_longues'])} % | {_v(100 * d['repetitions'])} % "
                           f"| {_v(d['ratio_longueur'], 2)} | {d['ecritures'] or '–'} |")
        parties.append("")
    if avertissements:
        parties += ["## Avertissements\n"] + [f"- {a}" for a in avertissements] + [""]
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    Path(chemin).write_text("\n".join(parties), encoding="utf-8")


def produire_figures(metriques, dossier: Path) -> list[Path]:
    from asr_wolof.evaluation import figures as F

    return [
        F.figure_barres(metriques, "wer", dossier / "wer.png", "WER normalisé par modèle (barre = IC 95 %)"),
        F.figure_barres(metriques, "cer", dossier / "cer.png", "CER normalisé par modèle"),
        F.figure_rtf(metriques, dossier / "rtf.png"),
        F.figure_normalisation(metriques, dossier / "normalisation.png"),
    ]


def preparer_erreurs(lignes, cfg: dict, chemin: Path, tirer: bool, forcer: bool) -> str:
    """Tire l'échantillon des 50 erreurs s'il n'existe pas encore ; ne détruit jamais des annotations."""
    existantes = E.lire_erreurs(chemin)
    annotees = [e for e in existantes if (e.get("categorie") or "").strip()]
    if existantes and not tirer:
        return f"{chemin.name} : {len(existantes)} erreur(s) déjà tirée(s), {len(annotees)} annotée(s) (inchangé)"
    if annotees and not forcer:
        sys.exit(f"{chemin} contient {len(annotees)} annotation(s) : ajouter --forcer pour les écraser")
    cfg_e = cfg["erreurs"]
    candidates = [l for l in lignes if l["condition"] == cfg_e["condition"]]
    presents = {l["model"] for l in candidates}
    modeles = [m for m in cfg_e.get("modeles") or [] if m in presents] + sorted(presents - set(cfg_e.get("modeles") or []))
    erreurs = E.echantillonner_erreurs(candidates, cfg_e["total"], cfg["seed"], modeles)
    E.ecrire_erreurs(chemin, erreurs)
    return f"{chemin.name} : {len(erreurs)} erreur(s) tirée(s) ({cfg_e['condition']}, graine {cfg['seed']}), à annoter"


def main() -> None:
    args = arguments()
    cfg = charger_config(args.config)
    predictions = lire_predictions(args.predictions)
    if not predictions:
        sys.exit(f"Aucune prédiction dans {args.predictions} : lancer d'abord scripts/02_transcrire.py")
    lignes, avertissements = joindre(predictions, lire_manifeste(args.manifeste))
    print(f"{len(lignes)} prédiction(s) ; modèles : {', '.join(sorted({l['model'] for l in lignes}))}")
    for a in avertissements:
        print("  ! " + a)

    b = cfg.get("bootstrap", {})
    reglages = dict(tirages=b.get("tirages", 1000), niveau=b.get("niveau", 0.95), graine=cfg["seed"])
    metriques = evaluer(lignes, cfg.get("variantes", ["brute", "normalisee", "souple"]), **reglages)
    comparaisons = comparer_modeles(lignes, cfg.get("principale", "normalisee"), **reglages)
    diagnostics = sorted(diagnostiquer(lignes), key=lambda d: (_ordre(d["model"]), d["condition"], d["source"]))
    dossier_m = args.sortie / "metrics"
    ecrire_csv(dossier_m / "metriques.csv", metriques, COLONNES_METRIQUES)
    ecrire_csv(dossier_m / "comparaisons.csv", comparaisons, COLONNES_COMPARAISONS)
    ecrire_csv(dossier_m / "diagnostics.csv", diagnostics, COLONNES_DIAGNOSTICS)
    ecrire_resume(dossier_m / "resume.md", metriques, comparaisons, diagnostics, avertissements)
    print(f"Métriques : {len(metriques)} ligne(s) -> {dossier_m}")
    for condition in sorted({m["condition"] for m in metriques}):
        print(f"\nCondition {condition}\n" + tableau_markdown(metriques, condition))

    if not args.sans_figures:
        for f in produire_figures(metriques, args.sortie / "figures"):
            print(f"Figure : {f}")
    print(preparer_erreurs(lignes, cfg, args.sortie / "error_analysis" / "erreurs.csv",
                           args.tirer_erreurs, args.forcer))


if __name__ == "__main__":
    main()
