# Banc d'essai ASR en wolof

> Avant de construire un service vocal en wolof, il faut savoir quel modèle existant s'en sort le mieux, **et pourquoi**.

Projet P6, réalisé en groupe de 3.

## Objectif

Comparer au moins trois modèles de reconnaissance vocale (ASR) sur **le même jeu de test**, mesurer WER, CER et temps de calcul, puis expliquer les erreurs.

## Pipeline

```mermaid
flowchart LR
    A[FLEURS wo_sn<br/>+ 50 phrases du groupe] --> B[Manifeste<br/>CSV]
    B --> C[3 modèles ASR]
    C --> D[Normalisation]
    D --> E[WER / CER / temps]
    E --> F[Analyse de 50 erreurs]
```

## Modèles comparés

| Clé | Modèle | Base | Licence | À savoir |
|---|---|---|---|---|
| `whisper` | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | Whisper | Apache-2.0 | Le wolof (`wo`) **ne figure pas** dans la liste des langues de Whisper : le réglage de langue doit être documenté. |
| `mms` | [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) + adaptateur `wol` | wav2vec 2.0 (CTC) | CC-BY-NC 4.0 (usage non commercial) | L'adaptateur `adapter.wol.safetensors` est bien publié. |
| `kiriku` | [AIHubSN/Kiriku-Wolof-ASR](https://huggingface.co/AIHubSN/Kiriku-Wolof-ASR) | whisper-large-v2 affiné | Apache-2.0 | Modèle *gated* : accès accordé automatiquement après acceptation des conditions sur sa page. Sans jeton de langue forcé. |

L'exemple de code de la fiche Kiriku charge `AIHubSN/kiriku-ASR` : cet identifiant redirige vers `AIHubSN/Kiriku-Wolof-ASR` (vérifié via l'API Hugging Face), c'est donc le même modèle.

## Jeu de test

| Source | Contenu | Emplacement |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) `wo_sn` | Phrases wolof, split `test` | `data/raw/fleurs/` |
| Groupe | 50 phrases enregistrées par les 3 membres | `data/raw/groupe/` |

### Attention : risque de fuite de données

Kiriku est entraîné sur [galsenai/wolof-audio-data](https://huggingface.co/datasets/galsenai/wolof-audio-data), dont la fiche cite **FLEURS** parmi ses sources (présent dans le split `train`). Un score de Kiriku sur FLEURS peut donc être artificiellement bon.

Règles du projet :

1. Avant toute évaluation, chercher les phrases de test FLEURS dans les données d'entraînement (`src/asr_wolof/data/fuite.py`).
2. Retirer les phrases communes, pour les **trois** modèles.
3. Publier les scores **séparément** pour FLEURS et pour les 50 phrases du groupe (inédites à condition d'être rédigées par nous).

## Mesures

| Mesure | Définition |
|---|---|
| WER | Taux d'erreur par mot, calculé sur tout le corpus (pas une moyenne des phrases) |
| CER | Taux d'erreur par caractère, même principe |
| RTF | Temps d'inférence / durée audio, hors chargement du modèle, même machine pour les trois |

**Piège principal :** l'orthographe du wolof n'est pas stabilisée dans l'usage, ce qui fait exploser le WER. On ne conclut jamais sur le WER seul : il faut le CER **et** l'analyse qualitative. Les scores sont donnés avant et après normalisation. La normalisation principale conserve les lettres et les accents (`à é ë ó ñ ŋ`).

### Normalisation

Appliquée à l'identique aux références et aux hypothèses ([`normalisation.py`](src/asr_wolof/evaluation/normalisation.py)) :

| Variante | Traitement | Sert à |
|---|---|---|
| `brute` | Unicode NFC, espaces | Ce que le modèle a réellement écrit (casse, ponctuation) |
| `normalisee` (**principale**) | + minuscules, ponctuation et symboles retirés ; accents et `ñ ŋ` conservés | Les scores de référence |
| `souple` | + accents retirés (sauf `ñ ŋ`), lettres doublées réduites (`aa` → `a`) | Mesurer la part du WER due à l'orthographe |

Chaque WER est accompagné d'un **intervalle de confiance à 95 %** (bootstrap sur les phrases, 1 000 tirages). Deux modèles sont comparés par **bootstrap apparié** sur les mêmes phrases : si l'intervalle de l'écart contient 0, ils ne sont pas départagés.

## Analyse d'erreurs

50 erreurs tirées au sort (graine fixe), réparties entre les trois modèles (17 / 17 / 16), classées à la main :

| Catégorie | Sens |
|---|---|
| `orthographe` | Bon mot, graphie différente |
| `mot_francais` | Mot français mal reconnu ou « wolofisé » |
| `nombre` | Nombre, montant, date |
| `nom_propre` | Personne, lieu, organisation |
| `mot_manquant` | Mot absent de la transcription |
| `autre` | Tout le reste (à commenter) |

**Procédure.** `03_evaluer.py` tire l'échantillon une seule fois (condition 16k, graine 42) dans [`results/error_analysis/erreurs.csv`](results/error_analysis/erreurs.csv) : phrases fausses seulement, un segment d'erreur par phrase (`segment_ref` → `segment_hyp`). Chacun remplit `categorie`, `annotateur` (L1, L2, L3) et `commentaire`, puis `python scripts/04_resumer_erreurs.py` compte les erreurs par modèle et catégorie et trace la figure. Un fichier annoté n'est jamais écrasé (nouveau tirage seulement avec `--tirer-erreurs --forcer`).

## Extensions

- [ ] Phrases mélangeant wolof et français (`data/extensions/code_switching/`)
- [ ] Audio dégradé à 8 kHz pour simuler le téléphone (`data/processed/8k/`)
- [ ] Montants en *dërëm* (1 dërëm = 5 F CFA) (`data/extensions/montants_derem/`)

## Structure du dépôt

```text
.
├── configs/                 # modèles et paramètres d'évaluation
├── data/
│   ├── raw/{fleurs,groupe}/     # audio d'origine (non versionné)
│   ├── processed/{16k,8k}/      # audio préparé (non versionné)
│   ├── manifests/               # CSV décrivant le jeu de test
│   └── extensions/              # code-switching, montants en dërëm
├── src/asr_wolof/
│   ├── data/                    # préparation, dégradation, fuite de données
│   ├── models/                  # un fichier par modèle
│   └── evaluation/              # normalisation, métriques, erreurs
├── scripts/                 # points d'entrée du pipeline
├── notebooks/               # colab.ipynb (exécution de référence), exploration
├── results/                 # prédictions, métriques, erreurs, figures
├── reports/                 # rapport final
└── tests/
```

## Installation

### Accès Hugging Face (une fois par personne)

1. Créer un compte sur [huggingface.co](https://huggingface.co), puis un jeton **Read** dans *Settings → Access Tokens*.
2. Ouvrir la page de [Kiriku](https://huggingface.co/AIHubSN/Kiriku-Wolof-ASR) et accepter les conditions (accès immédiat).

### Sur Google Colab (environnement de référence)

1. Ouvrir [`notebooks/colab.ipynb`](notebooks/colab.ipynb) dans Colab ; *Exécution → Modifier le type d'exécution → GPU T4*.
2. Dans l'onglet 🔑 *Secrets*, ajouter `HF_TOKEN` (votre jeton) et autoriser l'accès au notebook. Avec l'extension Colab de VS Code, les secrets ne sont pas accessibles : le notebook demande alors le jeton dans une invite masquée.
3. Exécuter les cellules dans l'ordre : clonage, installation, connexion, vérification.

### Sur Kaggle (si le quota Colab est épuisé)

[`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb) reprend le même pipeline sur un T4 Kaggle (30 h de GPU par semaine). Prérequis : numéro de téléphone vérifié, *Accelerator* `GPU T4 x2`, *Internet* `On`, *Persistence* `Files only`, secret `HF_TOKEN`, audio du groupe dans un Dataset Kaggle **privé**. Les trois modèles doivent tourner sur la même plateforme pour que les RTF soient comparables ; indiquer la plateforme dans le rapport.

### En local

Prérequis : Python 3.10 à 3.13, Git, FFmpeg. Un GPU est fortement conseillé.

```bash
# le nom du dépôt commence par « - » : le cloner dans un dossier au nom simple
git clone https://github.com/dinho325/-Banc-d-essai-ASR-en-wolof.git asr-wolof
cd asr-wolof

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell : .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .

cp .env.example .env             # puis y coller HF_TOKEN (ou : hf auth login)
```

### Vérifier l'environnement

```bash
python scripts/00_verifier_env.py
```

Le script contrôle Python, le GPU, FFmpeg, les versions clés, le jeton et l'accès aux trois modèles. Tout doit être `OK` avant de lancer le pipeline.

## Utilisation

> État : `01` à `04` sont opérationnels.

```bash
python scripts/01_preparer_donnees.py            # FLEURS + fuite + groupe -> audio 16k/8k et data/manifests/ (détails : data/README.md)
python scripts/02_transcrire.py --model whisper  # puis --model mms, --model kiriku ; ajouter --condition 8k
python scripts/03_evaluer.py                     # métriques, comparaisons, figures, erreurs à annoter
python scripts/04_resumer_erreurs.py             # après annotation des 50 erreurs
```

### Transcription (`02_transcrire.py`)

- Un modèle par exécution ; sortie `results/predictions/<modele>_<condition>.csv`, écrite ligne par ligne. Relancer la même commande reprend après la dernière ligne (utile quand Colab coupe).
- Temps mesuré : inférence seule, après un tour de chauffe, GPU synchronisé avant et après ; chargement du modèle et lecture du fichier exclus.
- Réglages identiques pour Whisper et Kiriku : `task: transcribe`, pas de langue forcée (`language: null`, détection automatique), décodage glouton (`num_beams: 1`), float16 sur GPU. MMS : adaptateur `wol`, décodage CTC glouton, float32. Voir [`configs/models.yaml`](configs/models.yaml).
- Essais : `--limite N` (5 fichiers par exemple) ; `--model-id openai/whisper-tiny --device cpu` pour tester la chaîne sans GPU. Les essais sont écrits dans `results/predictions/essai/`.

### Évaluation (`03_evaluer.py`, `04_resumer_erreurs.py`)

- Lit toutes les prédictions `results/predictions/<modele>_<condition>.csv` et le manifeste ; signale les lignes du manifeste sans prédiction. Environ 7 s sur CPU pour 2 208 prédictions.
- Écrit dans `results/metrics/` : `metriques.csv` (une ligne par modèle, condition, jeu, catégorie et normalisation), `comparaisons.csv` (bootstrap apparié), `diagnostics.csv` (hallucinations) et `resume.md` (tableaux prêts à copier) ; les figures dans `results/figures/`. Détail des fichiers : [`results/README.md`](results/README.md).
- Réglages dans [`configs/eval.yaml`](configs/eval.yaml) : variantes de normalisation, bootstrap, taille et répartition de l'échantillon d'erreurs.

### Démo (`demo_gradio.py`)

```bash
python scripts/demo_gradio.py --share            # lien public temporaire (Colab, Kaggle interactif)
python scripts/demo_gradio.py --modeles mms kiriku
```

Un audio (micro ou fichier) est transcrit par chaque modèle coché, côte à côte : transcription, langue détectée par Whisper et Kiriku, temps d'inférence, RTF. Option « Simuler le téléphone (8 kHz) ». Avec le texte attendu, un WER et un CER **indicatifs** (normalisation simple) ; les scores officiels restent ceux de `03_evaluer.py`. Les trois modèles tiennent ensemble sur un T4 (~10 Go) ; ils sont chargés au premier passage et gardés en mémoire. Les exemples FLEURS apparaissent si `01_preparer_donnees.py` a été lancé.

## Équipe et branches

| Membre | Nom | Branche | Responsabilité | Dossiers |
|---|---|---|---|---|
| 1 | _@dinho325_ | `@dinho325/donnees` | Jeu de test, enregistrements, 8 kHz, fuite de données | `data/`, `src/asr_wolof/data/` |
| 2 | _@maigadems_ | `@maigadems/modeles` | Les trois modèles, temps de calcul | `configs/models.yaml`, `src/asr_wolof/models/` |
| 3 | _@yohanfredyh_ | `@yohanfredyh/evaluation` | Normalisation, WER/CER, erreurs, figures | `configs/eval.yaml`, `src/asr_wolof/evaluation/`, `results/`, `tests/` |

Tout le monde enregistre des phrases, annote des erreurs et rédige le rapport. Méthode de travail et formats d'échange : [CONTRIBUTING.md](CONTRIBUTING.md).

## Résultats

FLEURS `wo_sn` test, 368 phrases (3 retirées pour fuite), Kaggle, un Tesla T4. Généré par `03_evaluer.py` ([`results/metrics/resume.md`](results/metrics/resume.md)). Le jeu du groupe sera ajouté dès que ses prédictions seront calculées.

**16 kHz**

| Modèle | Jeu | WER brut | WER normalisé (IC 95 %) | CER normalisé | WER souple | RTF |
|---|---|---|---|---|---|---|
| Whisper large-v3 | FLEURS | 142,1 % | 140,6 % (121,5 % – 161,6 %) | 88,2 % | 134,1 % | 0,167 |
| MMS `wol` | FLEURS | 49,1 % | 38,5 % (37,0 % – 40,1 %) | 11,6 % | 28,1 % | 0,036 |
| Kiriku | FLEURS | 47,9 % | 36,8 % (35,0 % – 38,7 %) | 12,8 % | 27,3 % | 0,102 |

**8 kHz (téléphone simulé)**

| Modèle | Jeu | WER brut | WER normalisé (IC 95 %) | CER normalisé | WER souple | RTF |
|---|---|---|---|---|---|---|
| Whisper large-v3 | FLEURS | 126,5 % | 125,5 % (111,5 % – 142,6 %) | 82,3 % | 119,6 % | 0,177 |
| MMS `wol` | FLEURS | 50,0 % | 39,4 % (37,8 % – 40,9 %) | 11,9 % | 28,9 % | 0,037 |
| Kiriku | FLEURS | 49,2 % | 38,4 % (36,5 % – 40,4 %) | 13,7 % | 29,1 % | 0,102 |

![WER normalisé par modèle](results/figures/wer.png)

**Constats sur FLEURS**

- **Whisper large-v3 est inutilisable en wolof** : WER au-dessus de 100 %, car il ajoute des mots. Sur 4,1 % des phrases à 16 kHz (11,1 % à 8 kHz), sa sortie contient une autre écriture que l'alphabet latin (éthiopien, khmer, birman, arabe…), et 7,6 % de ses sorties sont plus de deux fois trop longues ([`diagnostics.csv`](results/metrics/diagnostics.csv)).
- **Kiriku et MMS sont proches.** À 16 kHz, Kiriku a un WER plus bas de 1,7 point (IC 95 % : +0,2 à +3,2, bootstrap apparié) mais MMS a un CER plus bas (11,6 % contre 12,8 %). À 8 kHz, l'écart de WER n'est pas significatif (IC : −0,7 à +2,5). Kiriku a pu voir des phrases proches de FLEURS à l'entraînement : le jeu du groupe doit trancher.
- **L'orthographe pèse lourd** : la normalisation souple fait baisser le WER d'environ 10 points pour MMS et Kiriku (38,5 % → 28,1 %, 36,8 % → 27,3 %). Une bonne partie des « erreurs » sont des graphies concurrentes d'un même mot.
- **Le passage à 8 kHz coûte peu** à MMS et Kiriku (+0,9 et +1,6 point de WER).
- **MMS est le plus rapide** : RTF 0,036, soit environ 3 fois plus vite que Kiriku (0,102) et 5 fois plus vite que Whisper (0,167).

## Conclusion

_À rédiger : quel modèle, pour quel usage, et pourquoi._

## Consentement et licences

Les voix enregistrées sont des données personnelles : l'audio n'est pas versionné, et chaque personne enregistrée donne son accord avant tout partage. Respecter les licences de chaque modèle et jeu de données.
