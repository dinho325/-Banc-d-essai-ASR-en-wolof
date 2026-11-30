"""Assemble prédictions et manifeste, puis calcule les tableaux de résultats.

Une ligne de résultats par (modèle, condition, source, catégorie, normalisation). La source
« fleurs » et la source « groupe » sont toujours séparées : FLEURS est peut-être connu de Kiriku.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .metriques import calculer_metriques, comparer_bootstrap, facteur_temps_reel, intervalle_bootstrap
from .normalisation import obtenir

COLONNES_PREDICTIONS = ["id", "condition", "model", "hypothesis", "audio_duration_s", "inference_time_s", "device"]
COLONNES_METRIQUES = ["model", "condition", "source", "categorie", "normalisation", "phrases", "mots_reference",
                      "wer", "wer_bas", "wer_haut", "cer", "substitutions", "suppressions", "insertions",
                      "rtf", "audio_s", "inference_s"]
COLONNES_COMPARAISONS = ["condition", "source", "model_a", "model_b", "ecart_wer", "ecart_bas", "ecart_haut",
                         "proportion_a_meilleur", "phrases"]
ORDRE_MODELES = ("whisper", "mms", "kiriku")
TOUT = "tout"


def lire_manifeste(chemin: Path) -> dict[tuple[str, str], dict]:
    """Manifeste indexé par (id, condition)."""
    with open(chemin, encoding="utf-8", newline="") as f:
        return {(l["id"], l["condition"]): l for l in csv.DictReader(f)}


def lire_predictions(dossier: Path) -> list[dict]:
    """Toutes les prédictions <modele>_<condition>.csv du dossier (le sous-dossier essai/ est ignoré)."""
    lignes = []
    for chemin in sorted(Path(dossier).glob("*_*.csv")):
        with open(chemin, encoding="utf-8", newline="") as f:
            lecteur = csv.DictReader(f)
            manquantes = set(COLONNES_PREDICTIONS) - set(lecteur.fieldnames or [])
            if manquantes:
                raise ValueError(f"{chemin.name} : colonnes manquantes {sorted(manquantes)}")
            lignes.extend(lecteur)
    return lignes


def joindre(predictions, manifeste) -> tuple[list[dict], list[str]]:
    """Ajoute référence, source et catégorie à chaque prédiction.

    Retourne (lignes, avertissements). Une prédiction absente du manifeste est une erreur ;
    une ligne du manifeste sans prédiction est signalée (modèle pas encore lancé, par exemple).
    """
    lignes, vus = [], defaultdict(set)
    for p in predictions:
        cle = (p["id"], p["condition"])
        if cle not in manifeste:
            raise ValueError(f"{p['model']} : {cle} absent du manifeste")
        m = manifeste[cle]
        vus[(p["model"], p["condition"])].add(p["id"])
        lignes.append({**p, "reference": m["reference"], "source": m["source"],
                       "categorie": m.get("categorie") or "standard"})
    avertissements = []
    for (modele, condition), ids in sorted(vus.items()):
        attendus = {i for (i, c) in manifeste if c == condition}
        if attendus - ids:
            avertissements.append(f"{modele} {condition} : {len(attendus - ids)} ligne(s) du manifeste sans prédiction")
    return lignes, avertissements


def par_groupes(lignes, cles) -> dict[tuple, list[dict]]:
    """Regroupe les lignes selon les colonnes `cles`."""
    groupes = defaultdict(list)
    for l in lignes:
        groupes[tuple(l[c] for c in cles)].append(l)
    return groupes


def _ordre(modele: str) -> int:
    return ORDRE_MODELES.index(modele) if modele in ORDRE_MODELES else len(ORDRE_MODELES)


def evaluer(lignes, variantes=("brute", "normalisee", "souple"), tirages: int = 1000, niveau: float = 0.95,
            graine: int = 42) -> list[dict]:
    """Métriques par (modèle, condition, source), puis par catégorie quand une source en a plusieurs."""
    resultats = []
    groupes = {(m, c, s, TOUT): g for (m, c, s), g in par_groupes(lignes, ("model", "condition", "source")).items()}
    for (m, c, s, cat), g in par_groupes(lignes, ("model", "condition", "source", "categorie")).items():
        if len({l["categorie"] for l in lignes if l["source"] == s}) > 1:
            groupes[(m, c, s, cat)] = g
    for (modele, condition, source, categorie), g in sorted(
            groupes.items(), key=lambda kv: (_ordre(kv[0][0]), kv[0][1], kv[0][2], kv[0][3] != TOUT, kv[0][3])):
        durees = [float(l["audio_duration_s"]) for l in g]
        temps = [float(l["inference_time_s"]) for l in g]
        for variante in variantes:
            norm = obtenir(variante)
            refs = [norm(l["reference"]) for l in g]
            hyps = [norm(l["hypothesis"]) for l in g]
            m = calculer_metriques(refs, hyps)
            bas, haut = intervalle_bootstrap(refs, hyps, tirages, niveau, graine)
            resultats.append({"model": modele, "condition": condition, "source": source, "categorie": categorie,
                              "normalisation": variante, **m, "wer_bas": bas, "wer_haut": haut,
                              "rtf": facteur_temps_reel(temps, durees), "audio_s": sum(durees),
                              "inference_s": sum(temps)})
    return resultats


def comparer_modeles(lignes, variante: str = "normalisee", tirages: int = 1000, niveau: float = 0.95,
                     graine: int = 42) -> list[dict]:
    """Bootstrap apparié pour chaque paire de modèles, sur les phrases communes."""
    norm = obtenir(variante)
    sorties = []
    for (condition, source), g in sorted(par_groupes(lignes, ("condition", "source")).items()):
        par_modele = {m: {l["id"]: l for l in ls} for (m,), ls in par_groupes(g, ("model",)).items()}
        for a, b in combinations(sorted(par_modele, key=_ordre), 2):
            ids = sorted(set(par_modele[a]) & set(par_modele[b]))
            if not ids:
                continue
            refs = [norm(par_modele[a][i]["reference"]) for i in ids]
            r = comparer_bootstrap(refs, [norm(par_modele[a][i]["hypothesis"]) for i in ids],
                                   [norm(par_modele[b][i]["hypothesis"]) for i in ids], tirages, niveau, graine)
            sorties.append({"condition": condition, "source": source, "model_a": a, "model_b": b, **r,
                            "phrases": len(ids)})
    return sorties


def _formater(valeur):
    return f"{valeur:.4f}" if isinstance(valeur, float) else valeur


def ecrire_csv(chemin: Path, lignes, colonnes) -> None:
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonnes, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: _formater(v) for k, v in l.items()} for l in lignes)


NOMS = {"whisper": "Whisper large-v3", "mms": "MMS `wol`", "kiriku": "Kiriku"}
NOMS_SOURCES = {"fleurs": "FLEURS", "groupe": "Groupe"}


def _pc(x) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def tableau_markdown(metriques, condition: str = "16k") -> str:
    """Tableau du README : WER brut, WER et CER normalisés (avec intervalle), RTF, pour une condition."""
    index = {(m["model"], m["source"], m["normalisation"]): m for m in metriques
             if m["condition"] == condition and m["categorie"] == TOUT}
    lignes = ["| Modèle | Jeu | WER brut | WER normalisé (IC 95 %) | CER normalisé | WER souple | RTF |",
              "|---|---|---|---|---|---|---|"]
    for modele in sorted({k[0] for k in index}, key=_ordre):
        for source in sorted({k[1] for k in index if k[0] == modele}):
            b, n, s = (index.get((modele, source, v)) for v in ("brute", "normalisee", "souple"))
            if not n:
                continue
            lignes.append(f"| {NOMS.get(modele, modele)} | {NOMS_SOURCES.get(source, source)} "
                          f"| {_pc(b['wer']) if b else '–'} | {_pc(n['wer'])} ({_pc(n['wer_bas'])} – {_pc(n['wer_haut'])}) "
                          f"| {_pc(n['cer'])} | {_pc(s['wer']) if s else '–'} | {n['rtf']:.3f} |".replace("0.", "0,"))
    return "\n".join(lignes)
