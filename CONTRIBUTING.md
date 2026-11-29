# Travailler à trois

## Branches

- `main` : version stable. On n'y pousse jamais directement.
- `@dinho325/donnees`, `@maigadems/modeles`, `@yohanfredyh/evaluation` : une branche par personne.
- Travail transversal (installation, documentation) : une branche courte dédiée, par exemple `setup/etape0`.

## Routine

```bash
git switch @maigadems/modeles       # sa propre branche
git fetch origin
git merge origin/main               # récupérer le travail des autres

# ... travailler ...

git add <fichiers>
git commit -m "data: ajoute le manifeste FLEURS"
git push
```

Ouvrir ensuite une Pull Request vers `main`. Un autre membre la relit avant la fusion.

Préfixes de commit : `data:`, `model:`, `eval:`, `docs:`, `test:`, `fix:`.

## Formats d'échange

Ces fichiers CSV (UTF-8) permettent à chacun d'avancer sans attendre les autres. Tout changement de colonnes se décide à trois.

### Manifeste (membre 1 → membre 2) : `data/manifests/test.csv`

| Colonne | Exemple / valeurs |
|---|---|
| `id` | `fleurs_0001`, `groupe_001` |
| `audio_path` | chemin relatif à la racine du dépôt |
| `reference` | transcription de référence |
| `source` | `fleurs`, `groupe` |
| `condition` | `16k`, `8k` |
| `categorie` | `standard`, `code_switching`, `montant` |
| `locuteur` | code anonyme (`L1`, `L2`, `L3`), vide si inconnu |

La clé d'une ligne est le couple (`id`, `condition`).

### Prédictions (membre 2 → membre 3) : `results/predictions/<modele>_<condition>.csv`

`id, condition, model, hypothesis, audio_duration_s, inference_time_s, device`

### Erreurs annotées : `results/error_analysis/erreurs.csv`

`id, model, reference, hypothesis, segment_ref, segment_hyp, categorie, annotateur, commentaire`

## À ne pas versionner

Audio, poids de modèles, jetons (`.env`).
