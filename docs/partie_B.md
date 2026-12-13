# Partie B — Détection (EF3)

## Choix
| Élément | Choix | Justification |
|---|---|---|
| Un étage | YOLO11s (pré-entraîné COCO) | Rapide et léger ; garde une NMS, donc compatible avec la NMS de C |
| Deux étages | Faster R-CNN ResNet-50 FPN (pré-entraîné COCO) | Famille différente (RPN puis classification des régions) |
| Entrée | 640 px (côté long) pour les deux | Comparaison à résolution égale |
| Ancres | défaut contre petites (8 à 128 px) | La médiane des têtes sans casque est de 22,5 px |
| Détections max | 300 | Jusqu'à 162 têtes par image |

## Protocole
- Découpage de A, graine 42, sélection des poids sur val (mAP@0.5:0.95). Test : `--final`, une seule fois.
- Comparaison des deux familles **uniquement** avec `src/detect/evaluate.py` (même NMS, même métrique).
  La mAP affichée par Ultralytics pendant l'entraînement n'est pas calculée de la même façon.
- Limite à signaler : les augmentations diffèrent (mosaïque et autres pour YOLO ; retournement et luminosité pour Faster R-CNN).
- Rappel « sans casque » mesuré à IoU 0,5 et au seuil `--conf` (0,25 provisoire ; le seuil final est choisi par C sur val, voir `seuils_val.csv`).

## Contrat avec C
`results/detections/<yolo|frcnn>_<split>.json` : `{"000000.jpg": [{"box":[x1,y1,x2,y2],"cls":"helmet","score":0.9}]}`
(clé = nom du fichier image, pixels de l'image d'origine, avant NMS finale, score >= 0,01, 3000 boîtes au maximum).
La NMS interne du RPN de Faster R-CNN reste active : elle fait partie du modèle.

## Résultats (à remplir après entraînement)
| | YOLO11s | Faster R-CNN |
|---|---|---|
| mAP@0.5 / mAP@0.5:0.95 | | |
| Rappel / précision « sans casque » | | |
| Rappel « sans casque » sur chantier | | |
| ms/image (GPU) / FPS | | |
| Paramètres / poids (Mo) | | |
