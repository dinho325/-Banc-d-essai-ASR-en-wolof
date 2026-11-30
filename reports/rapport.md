# Rapport : banc d'essai ASR en wolof

## 1. Contexte
## 2. Jeu de test et contrôle de la fuite de données
## 3. Modèles et réglages
## 4. Normalisation

L'orthographe du wolof n'est pas stabilisée dans l'usage : un même mot s'écrit de plusieurs façons (`dañuy` / `danuy`, `bàyyéko` / `bàyyeeko`). Comparer les textes tels quels pénaliserait un modèle pour une ponctuation ou une majuscule. La même normalisation est donc appliquée aux références et aux hypothèses, en trois variantes :

- **brute** : Unicode NFC et espaces seulement ;
- **normalisée** (variante principale, celle des scores) : minuscules, ponctuation et symboles retirés ; les accents et les lettres `ñ ŋ` sont conservés, car ils distinguent des mots ;
- **souple** : sans accents (sauf `ñ ŋ`) et sans lettres doublées. L'écart avec la variante normalisée mesure la part du WER due à l'orthographe plutôt qu'à la reconnaissance.

WER et CER sont calculés sur tout le corpus (erreurs totales / mots de référence totaux), avec un intervalle de confiance à 95 % obtenu par bootstrap sur les phrases (1 000 tirages). Les modèles sont comparés deux à deux par bootstrap apparié sur les mêmes phrases.

## 5. Résultats (WER, CER, temps de calcul)

FLEURS `wo_sn` test : 368 phrases (8 876 mots), après retrait des 3 phrases vues à l'entraînement de Kiriku. Calcul sur Kaggle, un Tesla T4. Tableaux complets : `results/metrics/resume.md`.

| Modèle | WER normalisé 16 kHz (IC 95 %) | WER 8 kHz | CER 16 kHz | WER souple 16 kHz | RTF |
|---|---|---|---|---|---|
| Whisper large-v3 | 140,6 % (121,5 – 161,6) | 125,5 % | 88,2 % | 134,1 % | 0,167 |
| MMS `wol` | 38,5 % (37,0 – 40,1) | 39,4 % | 11,6 % | 28,1 % | 0,036 |
| Kiriku | 36,8 % (35,0 – 38,7) | 38,4 % | 12,8 % | 27,3 % | 0,102 |

- **Whisper** ajoute 4 662 mots pour 8 876 mots de référence, d'où un WER au-dessus de 100 %. 4,1 % de ses sorties à 16 kHz (11,1 % à 8 kHz) contiennent une autre écriture que l'alphabet latin (éthiopien, khmer, birman, arabe, singhalais…) et 2,4 % une boucle de répétition. Faute de wolof dans sa liste de langues, il transcrit vers d'autres langues.
- **Kiriku contre MMS** : à 16 kHz, Kiriku fait 1,7 point de WER de moins (IC 95 % de l'écart : 0,2 à 3,2 points), mais MMS a un CER plus bas (11,6 % contre 12,8 %) : Kiriku se trompe moins souvent de mot, MMS de lettre. Kiriku ajoute aussi plus de mots (508 insertions contre 289). À 8 kHz, l'écart de WER n'est pas significatif (−0,7 à +2,5 points).
- **Orthographe** : la normalisation souple retire environ 10 points de WER à MMS et à Kiriku.
- **Téléphone (8 kHz)** : +0,9 point de WER pour MMS, +1,6 pour Kiriku.
- **Temps de calcul** : MMS est environ 3 fois plus rapide que Kiriku et 5 fois plus rapide que Whisper ; les trois restent bien plus rapides que le temps réel (RTF < 0,2).

_Jeu du groupe : à ajouter quand ses prédictions seront calculées. Avec 15 phrases, les intervalles de confiance seront larges._

## 6. Analyse des 50 erreurs

Protocole : 50 phrases fausses tirées au sort en 16 kHz (graine 42), 17 pour Whisper, 17 pour MMS et 16 pour Kiriku, avec un segment d'erreur par phrase (`results/error_analysis/erreurs.csv`). Chaque membre classe une partie des erreurs à la main dans l'une des six catégories (orthographe, mot français, nombre, nom propre, mot manquant, autre), puis `scripts/04_resumer_erreurs.py` produit le décompte et la figure.

_À compléter après l'annotation._
## 7. Extensions
## 8. Limites
## 9. Recommandation
