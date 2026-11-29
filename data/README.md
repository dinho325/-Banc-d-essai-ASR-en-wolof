# Données

| Dossier | Contenu | Versionné |
|---|---|---|
| `raw/fleurs/` | FLEURS `wo_sn` téléchargé (TSV + WAV d'origine) | non |
| `raw/galsen/` | cache du texte de galsenai/wolof-audio-data (recherche de fuite) | non |
| `raw/groupe/` | 50 enregistrements du groupe | non |
| `processed/16k/` | audio mono 16 kHz, PCM 16 bits | non |
| `processed/8k/` | version « téléphone » (8 kHz puis retour à 16 kHz) | non |
| `processed/essai/` | manifestes produits avec `--limite` | non |
| `manifests/` | CSV du jeu de test | oui |
| `extensions/` | textes des extensions | oui |

## Régénérer les données

```bash
python scripts/01_preparer_donnees.py              # tout (≈ 300 Mo FLEURS + texte galsen)
python scripts/01_preparer_donnees.py --limite 10  # essai rapide, manifestes dans processed/essai/
```

Le script affiche, à la fin, les différences avec les manifestes déjà présents. Réglages : [`configs/donnees.yaml`](../configs/donnees.yaml).

### FLEURS

- Fichiers lus directement sur le Hub : `data/wo_sn/test.tsv` et `data/wo_sn/audio/test.tar.gz` (pas de `load_dataset`).
- Référence = transcription **brute** (casse et ponctuation conservées) ; la normalisation se fait à l'évaluation.
- Numérotation `fleurs_0001…` : tri par identifiant de phrase FLEURS, puis par nom de fichier. Une même phrase est lue par plusieurs locuteurs : 371 enregistrements pour 239 phrases distinctes.
- FLEURS ne donne pas d'identifiant de locuteur (seulement le genre) : la colonne `locuteur` reste vide.

### Fuite de données

- Seule la colonne `sentence` des fichiers parquet de galsen est lue (lectures partielles) : l'audio (~6,5 Go) n'est jamais téléchargé.
- Textes comparés après normalisation (NFC, minuscules, sans ponctuation), d'abord à l'identique, puis par similarité `rapidfuzz` (ratio ≥ `seuil`).
- `fuite.csv` liste chaque phrase trouvée, par split de galsen. `retiree = oui` pour le split `train` : ces phrases sont retirées du jeu de test **pour les trois modèles**.
- Les phrases trouvées dans le split `test` de galsen ne sont pas retirées, mais Kiriku a pu être réglé sur ce split : à signaler dans les limites.

## Enregistrer les 50 phrases

- Phrases rédigées par le groupe (pas copiées d'un corpus public), réparties entre les 3 membres.
- Inclure des nombres, des noms propres et des mots français courants ; quelques phrases mêlant wolof et français (`categorie = code_switching`) et des montants en dërëm (`categorie = montant`).
- Chaque personne enregistrée signe un accord écrit avant tout enregistrement.
- Format : WAV mono, 16 kHz ou plus, nommé `groupe_001.wav` (`.m4a`, `.mp3`, `.flac`, `.ogg` acceptés, convertis par le script ; le `.m4a` des téléphones passe par FFmpeg, déjà présent sur Colab). Déposer les fichiers dans `raw/groupe/` (via un Drive partagé, jamais dans git).
- Faire relire chaque transcription de référence par un second membre (colonne `relecteur`).
- Compléter `manifests/groupe_phrases.csv`. Une phrase n'entre dans `test.csv` que si sa référence est remplie **et** son audio présent.

Les modèles reçoivent de l'audio à 16 kHz : la version 8 kHz est sous-échantillonnée puis **ré-échantillonnée à 16 kHz** avant l'inférence.
