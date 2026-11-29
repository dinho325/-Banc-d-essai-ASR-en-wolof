"""Prépare l'audio, vérifie la fuite de données et écrit le manifeste.

Étapes :
  1. télécharge FLEURS wo_sn (TSV + audio) dans data/raw/fleurs/ ;
  2. cherche les phrases de test dans galsenai/wolof-audio-data (texte seul) -> fuite.csv ;
  3. retire les phrases vues à l'entraînement de Kiriku, pour les trois modèles ;
  4. ajoute les phrases du groupe prêtes (référence remplie + audio dans data/raw/groupe/) ;
  5. convertit l'audio en 16 kHz mono, puis produit la version « téléphone » 8 kHz ;
  6. écrit test.csv et compare avec les manifestes déjà présents.

Exemples :
  python scripts/01_preparer_donnees.py                    # tout
  python scripts/01_preparer_donnees.py --limite 10        # essai rapide (sortie dans data/processed/essai/)
  python scripts/01_preparer_donnees.py --sans-audio       # manifestes seulement
  python scripts/01_preparer_donnees.py --fuite-existante  # réutilise fuite.csv sans interroger galsen
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from asr_wolof.data.degradation import degrader_8k  # noqa: E402
from asr_wolof.data.fuite import charger_phrases_galsen, ecrire_fuite, rechercher_fuite  # noqa: E402
from asr_wolof.data.preparation import (  # noqa: E402
    chemin_audio,
    construire_manifeste,
    convertir_audio,
    lire_fleurs,
    lire_groupe,
    telecharger_fleurs,
)


def lire_csv(chemin: Path) -> list[dict]:
    if not chemin.exists():
        return []
    with chemin.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def comparer(nom: str, ancien: list[dict], nouveau: list[dict], cle: tuple[str, ...]) -> None:
    """Affiche les différences entre l'ancien et le nouveau CSV, ligne par ligne selon `cle`."""
    if not ancien:
        print(f"  {nom} : pas de version précédente")
        return
    a = {tuple(l[c] for c in cle): l for l in ancien}
    n = {tuple(l[c] for c in cle): l for l in nouveau}
    ajoutees, retirees = sorted(set(n) - set(a)), sorted(set(a) - set(n))
    modifiees = sorted(k for k in set(a) & set(n) if a[k] != n[k])
    if not (ajoutees or retirees or modifiees):
        meme_ordre = [tuple(l[c] for c in cle) for l in ancien] == [tuple(l[c] for c in cle) for l in nouveau]
        print(f"  {nom} : identique ({len(nouveau)} lignes{'' if meme_ordre else ', ordre différent'})")
        return
    print(f"  {nom} : {len(ajoutees)} ajoutée(s), {len(retirees)} retirée(s), {len(modifiees)} modifiée(s)")
    for etiquette, cles in (("+", ajoutees), ("-", retirees)):
        for k in cles[:5]:
            print(f"    {etiquette} {k}")
    for k in modifiees[:5]:
        champs = [c for c in a[k] if a[k].get(c) != n[k].get(c)]
        print(f"    ~ {k} : " + ", ".join(f"{c} {a[k].get(c)!r} -> {n[k].get(c)!r}" for c in champs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limite", type=int, help="ne traiter que les N premières phrases FLEURS (essai)")
    parser.add_argument("--sans-audio", action="store_true", help="ne pas télécharger ni convertir l'audio")
    parser.add_argument("--fuite-existante", action="store_true", help="réutiliser data/manifests/fuite.csv")
    parser.add_argument("--seuil", type=float, help="seuil de similarité (défaut : configs/donnees.yaml)")
    parser.add_argument("--sortie", type=Path, help="dossier des manifestes (défaut : data/manifests)")
    parser.add_argument("--forcer", action="store_true", help="reconvertir l'audio déjà présent")
    args = parser.parse_args()

    import yaml
    from tqdm import tqdm

    cfg = yaml.safe_load((RACINE / "configs" / "donnees.yaml").read_text(encoding="utf-8"))
    cfg_f, cfg_a, cfg_fuite = cfg["fleurs"], cfg["audio"], cfg["fuite"]
    seuil = args.seuil if args.seuil is not None else cfg_fuite["seuil"]
    manifestes = RACINE / "data" / "manifests"
    sortie = args.sortie or (RACINE / "data" / "processed" / "essai" if args.limite else manifestes)

    # 1. FLEURS
    print("[1/6] FLEURS")
    tsv, dossier_wav = telecharger_fleurs(RACINE / "data" / "raw" / "fleurs", cfg_f["repo"], cfg_f["config"],
                                          cfg_f["split"], audio=not args.sans_audio)
    fleurs = lire_fleurs(tsv)
    if args.limite:
        fleurs = fleurs[: args.limite]
    print(f"  {len(fleurs)} enregistrements, {len({f['reference'] for f in fleurs})} phrases distinctes")

    # 2. Fuite de données
    print(f"[2/6] Fuite de données (seuil {seuil})")
    references = {f["id"]: f["reference"] for f in fleurs}
    if args.fuite_existante:
        lignes_fuite = [l for l in lire_csv(manifestes / "fuite.csv") if l["id"] in references]
    else:
        galsen = {
            split: charger_phrases_galsen(cfg_fuite["repo"], split, cfg_fuite["colonne_texte"],
                                          cache=RACINE / "data" / "raw" / "galsen" / f"{split}.csv")
            for split in cfg_fuite["splits"]
        }
        print("  galsen : " + ", ".join(f"{s} {len(p)} phrases" for s, p in galsen.items()))
        lignes_fuite = rechercher_fuite(references, galsen, seuil, tuple(cfg_fuite["splits_retires"]))
    retirees = {l["id"] for l in lignes_fuite if l["retiree"] == "oui"}
    for split in cfg_fuite["splits"]:
        n = sum(l["split_galsen"] == split for l in lignes_fuite)
        print(f"  trouvées dans galsen/{split} : {n}")

    # 3. Retrait
    print("[3/6] Retrait des phrases vues à l'entraînement")
    gardees = [f for f in fleurs if f["id"] not in retirees]
    print(f"  {len(retirees)} retirée(s) : {', '.join(sorted(retirees)) or 'aucune'} -> {len(gardees)} gardées")

    # 4. Groupe
    print("[4/6] Phrases du groupe")
    groupe, avertissements = lire_groupe(manifestes / "groupe_phrases.csv", RACINE / "data" / "raw" / "groupe")
    redigees = [l for l in lire_csv(manifestes / "groupe_phrases.csv") if (l.get("reference") or "").strip()]
    print(f"  {len(groupe)} prête(s) (référence + audio) ; {len(redigees)} rédigée(s) "
          f"sur {len(lire_csv(manifestes / 'groupe_phrases.csv'))} lignes")
    if avertissements:
        print(f"  {len(avertissements)} avertissement(s), par exemple : {avertissements[0]}")

    # 5. Audio
    entrees = gardees + groupe
    if args.sans_audio:
        print("[5/6] Audio : ignoré (--sans-audio)")
    else:
        print("[5/6] Audio 16 kHz et 8 kHz")
        for e in tqdm(entrees, unit="fichier"):
            origine = e.get("audio_origine") or dossier_wav / e["fichier"]
            sortie_16k = RACINE / chemin_audio(e["id"], "16k")
            sortie_8k = RACINE / chemin_audio(e["id"], "8k")
            if args.forcer or not sortie_16k.exists():
                convertir_audio(origine, sortie_16k, cfg_a["frequence"])
            if args.forcer or not sortie_8k.exists():
                degrader_8k(sortie_16k, sortie_8k, cfg_a["frequence"], cfg_a["frequence_telephone"])

    # 6. Manifestes
    print(f"[6/6] Manifestes -> {sortie.relative_to(RACINE) if sortie.is_relative_to(RACINE) else sortie}")
    anciens = {nom: lire_csv(sortie / nom) for nom in ("test.csv", "fuite.csv")}
    nouveau_test = construire_manifeste(sortie / "test.csv", entrees)
    ecrire_fuite(lignes_fuite, sortie / "fuite.csv")
    comparer("test.csv", anciens["test.csv"], nouveau_test, ("id", "condition"))
    comparer("fuite.csv", anciens["fuite.csv"], lire_csv(sortie / "fuite.csv"), ("id", "split_galsen"))
    print("Terminé.")


if __name__ == "__main__":
    main()
