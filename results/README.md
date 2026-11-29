# Résultats

Tout ce dossier est versionné ; seul `error_analysis/erreurs.csv` se modifie à la main (annotations).

| Fichier | Produit par | Contenu |
|---|---|---|
| `predictions/<modele>_<condition>.csv` | `02_transcrire.py` | Une transcription par audio, avec durée et temps d'inférence |
| `metrics/metriques.csv` | `03_evaluer.py` | WER, CER (+ détail S/D/I), intervalle de confiance du WER, RTF, par modèle × condition × jeu × catégorie × normalisation |
| `metrics/comparaisons.csv` | `03_evaluer.py` | Écart de WER entre deux modèles sur les mêmes phrases, intervalle à 95 %, proportion des tirages où A fait mieux |
| `metrics/diagnostics.csv` | `03_evaluer.py` | Part des sorties dans une autre écriture que le latin, trop longues, en boucle ; mots produits / attendus |
| `metrics/resume.md` | `03_evaluer.py` | Les mêmes chiffres en tableaux Markdown (README, rapport) |
| `figures/{wer,cer,rtf,normalisation}.png` | `03_evaluer.py` | Figures du rapport |
| `error_analysis/erreurs.csv` | `03_evaluer.py`, puis à la main | Les 50 erreurs tirées (16k, graine 42), à annoter |
| `error_analysis/resume.csv`, `figures/erreurs_categories.png` | `04_resumer_erreurs.py` | Erreurs par modèle et catégorie |

## Lire les chiffres

- **WER / CER** : erreurs totales / mots (caractères) de référence totaux, sur tout le jeu. Un WER au-dessus de 100 % est possible : le modèle ajoute des mots (colonne `insertions`).
- **Normalisation** : `brute` (texte tel quel), `normalisee` (scores de référence), `souple` (sans accents ni lettres doublées). L'écart `normalisee` → `souple` est la part due à l'orthographe.
- **Intervalle de confiance** : bootstrap sur les phrases. Avec les 15 phrases du groupe, il est large : ne pas conclure sur un écart de quelques points.
- **RTF** : temps d'inférence / durée audio, sur un même GPU (Tesla T4, Kaggle). En dessous de 1, plus rapide que le temps réel.
