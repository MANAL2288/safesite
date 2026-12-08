# SafeSite — Note de cadrage (semaine 1)

**Projet d'ingénierie — Vision par ordinateur avancée avec réseaux de neurones profonds (2026–2027)**
Équipe : Manal (A, données et classification pré-entraînée) · _B (détection)_ · _C (CNN depuis zéro, post-traitement, démonstrateur)_

> **Statut : brouillon.** Les sections 2 et 3.1 sont rédigées à partir des résultats de `src/data/prepare.py`. Les passages marqués _[à valider]_ sont à relire et à compléter en équipe.

---

## 1. Besoin reformulé _[à valider]_

Une entreprise de BTP souhaite surveiller automatiquement le port du casque à partir des images de ses caméras de chantier. Pour chaque image, le système doit :

- **localiser chaque tête** et indiquer si elle porte un casque ;
- **compter les personnes sans casque** ;
- **déclencher une alerte** dès qu'au moins une personne sans casque est présente.

La priorité du client est de **ne manquer aucune personne sans casque** : une alerte manquée expose un ouvrier à un risque grave, alors qu'une fausse alerte ne coûte qu'une vérification. La métrique principale est donc le **rappel de la classe « sans casque »**, quitte à accepter une précision plus faible.

Le système comporte trois briques : un module de **classification** des têtes (CNN conçu par l'équipe comparé à un modèle pré-entraîné), un module de **détection** sur l'image entière (un détecteur à un étage, YOLO, et un à deux étages, Faster R-CNN), et une **sortie métier** au format JSON accompagnée d'un démonstrateur.

## 2. Analyse des données

### 2.1 Contenu du jeu SHWD

Le jeu SHWD contient **7 581 images** annotées au format Pascal VOC (un fichier XML par image). Toutes les images ont été retrouvées et s'ouvrent correctement ; 13 portent l'extension `.JPG` en majuscules, ce que notre script gère.

Les annotations comptent **120 561 objets** répartis en trois noms de classe : `person` (tête sans casque, 111 514), `hat` (tête avec casque, 9 044) et `dog` (3, classe hors sujet). Nous avons renommé les classes en `no_helmet` et `helmet`. Attention : dans SHWD, `person` désigne une **tête sans casque** et non une personne entière.

### 2.2 Contrôle qualité des annotations

Le contrôle a porté sur la présence et la lisibilité des fichiers, la cohérence de la taille déclarée des images, les boîtes inversées, hors image ou débordantes, les boîtes de taille quasi nulle, les doublons et les noms de classe. **Seules 8 annotations ont été supprimées (0,007 %)** :

| Anomalie | Nombre | Décision |
|---|---|---|
| Classe hors sujet (`dog`) | 3 | boîte supprimée |
| Boîte de moins de 4 px de côté | 5 | boîte supprimée |
| Boîte hors image, débordante ou inversée, doublon, image corrompue ou sans XML | 0 | — |

Après nettoyage, il reste **120 553 têtes** : 111 512 `no_helmet` et 9 041 `helmet`. Le détail figure dans `results/data/anomalies_report.csv`.

### 2.3 Constats

1. **Un fort déséquilibre des classes.** Il y a environ **12 têtes sans casque pour 1 tête avec casque**. Un classifieur qui répondrait toujours « sans casque » obtiendrait déjà 91 % d'exactitude (accuracy), qui n'est donc pas une métrique pertinente ici.
2. **Un biais de domaine.** L'examen des noms de fichiers et des images montre que **4 340 images (57 %)** portent les préfixes `PartA_` (1 999) et `PartB_` (2 341). Il s'agit de **scènes de salle de classe issues du jeu SCUT-HEAD** (caméras de surveillance pour PartA, photos du web pour PartB), qui ne contiennent que des têtes sans casque. Les images de chantier sont celles aux noms `part*` (1 633) et numériques (1 608). Un modèle risque d'associer le décor « salle de classe » à la classe « sans casque » au lieu d'analyser la tête.
3. **De nombreuses images quasi identiques.** Les caméras PartA filment les mêmes salles en continu. Le hash perceptuel a regroupé les 7 581 images en **5 524 groupes** (2 057 fusions).
4. **Des têtes petites et des scènes denses.** Certaines images contiennent des dizaines de têtes de quelques pixels. **564 têtes font moins de 8 px** et sont jugées inexploitables pour la classification. _[ajouter la taille médiane des têtes, lue dans `results/data/eda_stats.json`]_

## 3. Protocole d'évaluation

### 3.1 Découpage des données

- **Proportions** : 70 % train, 15 % validation, 15 % test, par image, avec une graine fixe (42).
- **Absence de fuite** : les images quasi identiques (hash perceptuel, distance ≤ 5) sont placées **dans le même ensemble**.
- **Stratification** sur la présence d'au moins un casque dans l'image, pour que chaque ensemble contienne sa part d'images avec casque.
- **Test gelé** : les listes `splits/train.txt`, `val.txt` et `test.txt` sont versionnées et partagées par toute l'équipe. Le test ne sert ni à l'entraînement, ni au choix du modèle, ni au réglage des hyperparamètres. Il n'est utilisé qu'**une seule fois**, en semaine 5.

| Ensemble | Images | Images avec casque | Têtes `helmet` | Têtes `no_helmet` |
|---|---|---|---|---|
| train | 5 308 (70,0 %) | 2 253 | 6 183 | 81 551 |
| val | 1 137 (15,0 %) | 483 | 1 445 | 14 408 |
| test | 1 136 (15,0 %) | 482 | 1 413 | 15 553 |

Les vignettes de classification (64 × 64, carré centré sur la tête avec 15 % de marge) sont découpées **après** le découpage. Elles héritent donc de l'ensemble de leur image : 119 989 vignettes au total.

### 3.2 Métriques _[à valider]_

- **Classification** : précision, rappel et F1 **par classe**, F1 macro et matrice de confusion. L'accuracy seule n'est pas retenue, à cause du déséquilibre.
- **Détection** : mAP@0.5, mAP@0.5:0.95 et **rappel de la classe « sans casque »**, calculés avec le même outil (torchmetrics) pour les deux détecteurs.
- **Sortie métier** : rappel et précision de l'alerte au niveau de l'image, et erreur sur le nombre de personnes sans casque.
- **Robustesse** : résultats par taille de tête, par densité de la scène et **par source (chantier ou salle de classe)**.
- **Vitesse et légèreté** : ms par image, nombre de paramètres et taille du fichier de poids.

### 3.3 Solution de référence

Une baseline sans apprentissage, fondée sur la proportion de pixels de couleur de casque en HSV, a été mesurée sur la validation. Elle atteint un F1 macro de 0,769 et un rappel « sans casque » de 0,928 (voir le README), ce qui servira de point de comparaison.

## 4. Risques identifiés

| Risque | Impact | Mesure prévue |
|---|---|---|
| Déséquilibre des classes (1 pour 12) | Le modèle néglige la classe rare et l'accuracy est trompeuse | Métriques par classe, perte pondérée ou sur-échantillonnage, même stratégie pour tous les classifieurs |
| Biais de domaine (57 % de salles de classe) | Le modèle apprend le décor ; performance surestimée sur chantier | Évaluation séparée sur les images de chantier ; analyse des erreurs par source |
| Quasi-doublons | Fuite entre ensembles et scores gonflés | Regroupement par hash perceptuel avant découpage |
| Petites têtes et scènes denses | Détections manquées, donc baisse du rappel | Analyse par taille de tête (ENF4) ; résolution d'entrée et seuils adaptés _[B]_ |
| Seuils mal réglés | Personnes sans casque non signalées | Seuils de confiance et de NMS choisis sur la validation pour favoriser le rappel _[C]_ |
| Temps de calcul limité (GPU Colab ou Kaggle) | Moins d'expériences possibles | Vignettes 64 × 64, plan d'expériences ciblé _[à valider]_ |

## 5. Répartition des rôles

| Membre | Responsabilités |
|---|---|
| A — Manal | Chaîne de données (EF1), baseline classique, classification pré-entraînée (ResNet-18), script d'évaluation commun |
| B — _[nom]_ | Détection (EF3) : YOLO et Faster R-CNN, vitesse et légèreté (ENF2, ENF3), robustesse (ENF4) |
| C — _[nom]_ | CNN depuis zéro (EF2), IoU et NMS, seuils et sortie JSON (EF4), démonstrateur (EF5), tableau de conformité |
