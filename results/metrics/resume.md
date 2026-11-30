# Résultats

Généré par `scripts/03_evaluer.py`. WER et CER calculés sur tout le corpus ; intervalle de confiance à 95 % par bootstrap sur les phrases.

## Condition 16k

| Modèle | Jeu | WER brut | WER normalisé (IC 95 %) | CER normalisé | WER souple | RTF |
|---|---|---|---|---|---|---|
| Whisper large-v3 | FLEURS | 142,1 % | 140,6 % (121,5 % – 161,6 %) | 88,2 % | 134,1 % | 0,167 |
| MMS `wol` | FLEURS | 49,1 % | 38,5 % (37,0 % – 40,1 %) | 11,6 % | 28,1 % | 0,036 |
| Kiriku | FLEURS | 47,9 % | 36,8 % (35,0 % – 38,7 %) | 12,8 % | 27,3 % | 0,102 |

## Condition 8k

| Modèle | Jeu | WER brut | WER normalisé (IC 95 %) | CER normalisé | WER souple | RTF |
|---|---|---|---|---|---|---|
| Whisper large-v3 | FLEURS | 126,5 % | 125,5 % (111,5 % – 142,6 %) | 82,3 % | 119,6 % | 0,177 |
| MMS `wol` | FLEURS | 50,0 % | 39,4 % (37,8 % – 40,9 %) | 11,9 % | 28,9 % | 0,037 |
| Kiriku | FLEURS | 49,2 % | 38,4 % (36,5 % – 40,4 %) | 13,7 % | 29,1 % | 0,102 |

## Comparaisons deux à deux (WER normalisé, bootstrap apparié)

Écart négatif : A fait mieux que B. Si l'intervalle contient 0, les deux modèles ne sont pas départagés.

| Condition | Jeu | A | B | Écart A − B | IC 95 % | P(A meilleur) |
|---|---|---|---|---|---|---|
| 16k | fleurs | whisper | mms | 102,1 pts | 82,7 / 123,3 | 0,00 |
| 16k | fleurs | whisper | kiriku | 103,9 pts | 84,2 / 124,6 | 0,00 |
| 16k | fleurs | mms | kiriku | 1,7 pts | 0,2 / 3,2 | 0,01 |
| 8k | fleurs | whisper | mms | 86,1 pts | 72,4 / 102,8 | 0,00 |
| 8k | fleurs | whisper | kiriku | 87,1 pts | 73,3 / 103,8 | 0,00 |
| 8k | fleurs | mms | kiriku | 1,0 pts | -0,7 / 2,5 | 0,12 |

## Sorties suspectes (hallucinations)

Part des phrases dont l'hypothèse contient une autre écriture que l'alphabet latin, est plus de deux fois plus longue que la référence, ou contient une boucle de répétition.

| Modèle | Condition | Jeu | Autre écriture | Trop longues | Répétitions | Mots produits / attendus | Écritures (phrases) |
|---|---|---|---|---|---|---|---|
| whisper | 16k | fleurs | 4,1 % | 7,6 % | 2,4 % | 1,34 | ethiopic:6 sinhala:3 khmer:2 devanagari:1 myanmar:1 gurmukhi:1 malayalam:1 |
| whisper | 8k | fleurs | 11,1 % | 6,0 % | 1,9 % | 1,14 | myanmar:13 khmer:13 arabic:9 sinhala:3 bengali:1 gurmukhi:1 devanagari:1 |
| mms | 16k | fleurs | 0,0 % | 0,0 % | 0,0 % | 1,00 | – |
| mms | 8k | fleurs | 0,0 % | 0,0 % | 0,0 % | 1,00 | – |
| kiriku | 16k | fleurs | 0,0 % | 0,0 % | 0,0 % | 1,04 | – |
| kiriku | 8k | fleurs | 0,0 % | 0,3 % | 0,3 % | 1,04 | – |
