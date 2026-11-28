# Données

| Dossier | Contenu | Versionné |
|---|---|---|
| `raw/fleurs/` | FLEURS `wo_sn` téléchargé | non |
| `raw/groupe/` | 50 enregistrements du groupe | non |
| `processed/16k/` | audio mono 16 kHz | non |
| `processed/8k/` | version « téléphone » | non |
| `manifests/` | CSV du jeu de test | oui |
| `extensions/` | textes des extensions | oui |

## Enregistrer les 50 phrases

- Phrases rédigées par le groupe (pas copiées d'un corpus public), réparties entre les 3 membres.
- Inclure des nombres, des noms propres et des mots français courants.
- Format : WAV mono, 16 kHz ou plus, nommé `groupe_001.wav`.
- Faire relire chaque transcription de référence par un second membre.
- Compléter `manifests/groupe_phrases.csv`.

Les modèles reçoivent de l'audio à 16 kHz : la version 8 kHz est sous-échantillonnée puis **ré-échantillonnée à 16 kHz** avant l'inférence.
