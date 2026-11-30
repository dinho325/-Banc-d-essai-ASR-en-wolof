"""Échantillonnage et synthèse des erreurs.

Protocole : 50 erreurs tirées au sort (graine fixe), réparties entre les trois modèles
(17 / 17 / 16), une par phrase, puis classées à la main dans results/error_analysis/erreurs.csv.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from .normalisation import normaliser

COLONNES_ERREURS = ["id", "model", "reference", "hypothesis", "segment_ref", "segment_hyp",
                    "categorie", "annotateur", "commentaire"]
NON_ANNOTEE = "non_annotee"


def lire_erreurs(chemin: Path) -> list[dict]:
    if not Path(chemin).exists():
        return []
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ecrire_erreurs(chemin: Path, erreurs: list[dict]) -> None:
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES_ERREURS, lineterminator="\n")
        w.writeheader()
        w.writerows({c: e.get(c, "") for c in COLONNES_ERREURS} for e in erreurs)


def segments_erreur(reference: str, hypothese: str) -> list[tuple[str, str, str]]:
    """Segments où l'hypothèse diffère de la référence : (type, segment_ref, segment_hyp).

    type vaut substitute, delete ou insert (alignement de jiwer, sur des mots).
    """
    import jiwer

    o = jiwer.process_words(reference, hypothese)
    ref, hyp = o.references[0], o.hypotheses[0]
    return [(b.type, " ".join(ref[b.ref_start_idx:b.ref_end_idx]), " ".join(hyp[b.hyp_start_idx:b.hyp_end_idx]))
            for b in o.alignments[0] if b.type != "equal"]


def repartition(total: int, n_modeles: int) -> list[int]:
    """Quotas par modèle : 50 pour 3 donne [17, 17, 16]."""
    base, reste = divmod(total, n_modeles)
    return [base + (i < reste) for i in range(n_modeles)]


def echantillonner_erreurs(predictions, total: int = 50, seed: int = 42, modeles=None) -> list[dict]:
    """Tire les erreurs à annoter, équilibrées entre modèles.

    `predictions` : dicts avec id, model, reference, hypothesis (une seule condition).
    Seules les phrases fausses après normalisation sont candidates ; pour chacune, un segment
    d'erreur est tiré au hasard. Le résultat est reproductible pour une même graine.
    """
    predictions = list(predictions)
    modeles = list(modeles or sorted({p["model"] for p in predictions}))
    rng = random.Random(seed)
    erreurs = []
    for modele, quota in zip(modeles, repartition(total, len(modeles))):
        candidates = sorted((p for p in predictions if p["model"] == modele
                             and normaliser(p["reference"]) != normaliser(p["hypothesis"])),
                            key=lambda p: p["id"])
        if len(candidates) < quota:
            raise ValueError(f"{modele} : {len(candidates)} phrase(s) fausse(s) pour {quota} demandée(s)")
        for p in sorted(rng.sample(candidates, quota), key=lambda p: p["id"]):
            _, seg_ref, seg_hyp = rng.choice(segments_erreur(normaliser(p["reference"]), normaliser(p["hypothesis"])))
            erreurs.append({"id": p["id"], "model": modele, "reference": p["reference"],
                            "hypothesis": p["hypothesis"], "segment_ref": seg_ref, "segment_hyp": seg_hyp,
                            "categorie": "", "annotateur": "", "commentaire": ""})
    return erreurs


def resumer_erreurs(erreurs, categories=None) -> tuple[Counter, list[str]]:
    """Compte les erreurs par modèle et par catégorie.

    Retourne (Counter {(modèle, catégorie): n}, avertissements). Une ligne sans catégorie compte
    comme « non_annotee » ; une catégorie hors de la liste de configs/eval.yaml est signalée.
    """
    comptes, avertissements = Counter(), []
    for e in erreurs:
        categorie = (e.get("categorie") or "").strip() or NON_ANNOTEE
        if categories and categorie not in categories and categorie != NON_ANNOTEE:
            avertissements.append(f"{e['id']} ({e['model']}) : catégorie inconnue « {categorie} »")
        comptes[(e["model"], categorie)] += 1
    return comptes, avertissements
