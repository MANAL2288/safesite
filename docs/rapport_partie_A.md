# SafeSite — Rapport final : sections de la Personne A (brouillon)

> Sections à intégrer au rapport commun : **2. Données**, **4. Expériences et résultats** (baseline et classification pré-entraînée) et **6. Analyse des erreurs** (partie classification). À raccourcir si besoin pour respecter la limite de 10 pages.

---

## 2. Données

### 2.1 Jeu de données

Le jeu SHWD (Safety Helmet Wearing Dataset) contient 7 581 images annotées au format Pascal VOC, avec un fichier XML par image. Chaque tête est décrite par une boîte englobante (`xmin`, `ymin`, `xmax`, `ymax`) et un nom de classe : `hat` pour une tête casquée et `person` pour une tête **sans casque** (et non une personne entière). Nous avons renommé ces classes en `helmet` et `no_helmet`.

### 2.2 Problèmes d'annotation rencontrés

Un contrôle automatique (`src/data/prepare.py`, étapes `parse` et `clean`) a vérifié la présence et la lisibilité de chaque image, la cohérence de la taille déclarée, la validité géométrique des boîtes (inversées, hors image, débordantes, de taille quasi nulle), les doublons et les noms de classe.

- Les 7 581 images sont présentes et lisibles ; 13 portent l'extension `.JPG` en majuscules, ce que le script gère.
- Sur 120 561 annotations, **8 ont été supprimées** : 3 portant une classe hors sujet (`dog`) et 5 boîtes de moins de 4 px de côté.
- Aucune boîte hors image, débordante ou inversée, aucun doublon et aucune image corrompue n'ont été détectés.

Il reste 120 553 têtes : **111 512 sans casque et 9 041 avec casque**. Toutes les décisions sont tracées dans `results/data/anomalies_report.csv`.

L'analyse des erreurs du classifieur (section 6) a en outre révélé quelques annotations douteuses : des têtes étiquetées « sans casque » dont la vignette contient un casque, ce que l'annotation automatique ne pouvait pas détecter.

### 2.3 Analyse exploratoire

1. **Déséquilibre des classes.** Il y a environ 12 têtes sans casque pour une tête casquée. Un classifieur répondant toujours « sans casque » atteindrait 91 % d'exactitude : l'accuracy n'est donc pas une métrique pertinente, et nous utilisons la précision, le rappel et le F1 par classe.
2. **Biais de domaine.** 4 340 images (57 %), aux préfixes `PartA_` et `PartB_`, proviennent du jeu SCUT-HEAD : ce sont des scènes de salle de classe (caméras de surveillance et photos du web) qui ne contiennent que des têtes sans casque. Les images de chantier (préfixe `part`, ou noms numériques) représentent 3 241 images. Un modèle risque d'apprendre le décor plutôt que la tête.
3. **Images quasi identiques.** Les caméras de surveillance filment les mêmes salles en continu. Le hash perceptuel a regroupé les images en 5 524 groupes (2 057 fusions).
4. **Petites têtes et scènes denses.** Certaines images contiennent des dizaines de têtes de quelques pixels ; 564 têtes de moins de 8 px sont jugées inexploitables pour la classification.

### 2.4 Préparation et découpage

Le découpage est fait **par image**, en 70 / 15 / 15 (graine 42) :

- les quasi-doublons (distance de hash perceptuel ≤ 5) sont placés dans le même ensemble, pour éviter toute fuite ;
- il est stratifié sur la présence d'au moins un casque dans l'image ;
- il est **gelé** dans `splits/` et partagé par toute l'équipe ; le test n'est utilisé qu'une fois, à la recette.

| Ensemble | Images | Images avec casque | Têtes helmet | Têtes no_helmet |
|---|---|---|---|---|
| train | 5 308 | 2 253 | 6 183 | 81 551 |
| val | 1 137 | 483 | 1 445 | 14 408 |
| test | 1 136 | 482 | 1 413 | 15 553 |

Les annotations sont ensuite exportées au format YOLO (centre et taille normalisés, classes 0/1) et au format torchvision (coins en pixels, classes 1/2, 0 étant réservé au fond). Les vignettes de classification sont découpées **après** le découpage : un carré centré sur la tête, avec 15 % de marge, redimensionné en 64 × 64. Cela donne 119 989 vignettes. Toute la chaîne est reproductible : relancée sur Colab, elle produit exactement les mêmes vignettes que sur le poste local.

---

## 4. Expériences et résultats (partie classification)

### 4.1 Solution de référence sans apprentissage

Pour justifier le recours au deep learning, nous avons défini une règle colorimétrique. Dans la zone haute de la vignette, on calcule la proportion de pixels de couleur de casque en HSV (rouge, orange, jaune, bleu, blanc). Si elle dépasse un seuil T, la tête est classée « casque ». T = 0,45 a été choisi sur le train ; la mesure est faite sur la validation.

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| helmet | 0,496 | 0,723 | 0,588 |
| no_helmet | 0,971 | 0,928 | 0,949 |

Le F1 macro est de 0,769, et **1 033 têtes sans casque sur 14 322 sont manquées**. L'accuracy (0,910) n'est pas meilleure que celle d'un classifieur répondant toujours « sans casque » (0,911).

### 4.2 Modèle pré-entraîné : ResNet-18

**Protocole.** Il est commun avec le CNN entraîné depuis zéro (même découpage, mêmes métriques via `src/classif/eval.py`) :

- les vignettes sont redimensionnées en 128 × 128 et normalisées comme ImageNet ;
- augmentation par retournement horizontal et variation de luminosité de ±15 % (la teinte n'est pas modifiée, car la couleur du casque est informative) ;
- perte d'entropie croisée pondérée par l'inverse de la fréquence des classes (7,15 pour helmet et 0,54 pour no_helmet) ;
- meilleur epoch retenu sur le F1 macro de validation, arrêt anticipé après 3 epochs sans progrès.

**Plan d'expériences.** Un seul facteur change à la fois par rapport à la référence E2 (30 000 vignettes de train, 5 epochs) :

| Run | Facteur | Réglage | F1 macro | Rappel no_helmet | Sans casque ratés |
|---|---|---|---|---|---|
| E1 | mode | extraction (1 026 paramètres) | 0,923 | 0,974 | 375 |
| E2 | référence | fine-tuning, Adam, lr 1e-4 | 0,971 | 0,992 | 120 |
| E3 | optimiseur | SGD (momentum 0,9) | 0,894 | 0,958 | 596 |
| E4 | taux d'apprentissage | 1e-3 | 0,946 | 0,985 | 221 |
| E5 | taux d'apprentissage | 1e-5 | 0,956 | 0,986 | 202 |
| E6 | régularisation | weight decay 1e-4 | 0,973 | 0,993 | 95 |
| E7 | régularisation | dropout 0,3 | 0,969 | 0,991 | 130 |

- **Extraction ou fine-tuning.** Adapter l'ensemble du réseau apporte le gain le plus important (+0,048 de F1 macro). Les caractéristiques apprises sur ImageNet ne sont pas faites pour des têtes de quelques dizaines de pixels.
- **Optimiseur.** À taux égal, SGD est encore en sous-apprentissage après 5 epochs (le meilleur epoch est le dernier, et les pertes baissent toujours), alors qu'Adam, qui adapte le pas à chaque paramètre, converge dès les premiers epochs.
- **Taux d'apprentissage.** À 1e-3, la validation est instable (le F1 chute de 0,946 à 0,844 entre les epochs 4 et 5) ; à 1e-5, la progression est régulière mais lente ; 1e-4 est le meilleur compromis.
- **Régularisation.** Le weight decay et le dropout ont un effet marginal (±0,002 de F1), du même ordre que la variabilité entre deux entraînements, car E2 ne présentait pas de sur-apprentissage marqué.

**Modèle final.** La configuration E6 a été entraînée sur l'ensemble du train (87 358 vignettes) pendant 10 epochs ; le meilleur epoch est le 9e. Le modèle a 11 177 538 paramètres, et le fichier de poids fait 44,8 Mo.

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| helmet | 0,937 | 0,980 | 0,958 |
| no_helmet | 0,998 | 0,994 | 0,996 |

Le F1 macro est de **0,977**, et **93 têtes sans casque sont manquées**, contre 1 033 pour la baseline. La perte d'entraînement continue de baisser après l'epoch 3, alors que celle de validation se stabilise en oscillant : c'est un léger sur-apprentissage, sans dégradation nette des métriques, et la sélection du meilleur epoch sur la validation s'en protège. Ce score de validation est légèrement optimiste, puisque l'epoch a été choisi sur cet ensemble ; la mesure de référence sera celle du test.

| Méthode | F1 macro | Rappel no_helmet | Sans casque ratés |
|---|---|---|---|
| Baseline HSV | 0,769 | 0,928 | 1 033 |
| ResNet-18, extraction | 0,923 | 0,974 | 375 |
| ResNet-18, fine-tuning final | **0,977** | **0,994** | **93** |
| CNN depuis zéro (C) | _[à compléter]_ | | |

---

## 6. Analyse des erreurs (partie classification)

### 6.1 Baseline

Ses erreurs viennent de sa nature purement colorimétrique : les fonds blancs ou surexposés, les murs et vêtements bleus, les cheveux blonds, les objets clairs et les têtes floues sont pris pour des casques. La règle ignore la forme du casque.

### 6.2 ResNet-18

**Robustesse selon la source et la taille (ENF4).**

| Source | Classe | Têtes | Taux d'erreur |
|---|---|---|---|
| chantier | helmet | 1 406 | 2,0 % |
| chantier | no_helmet | 284 | **12,0 %** |
| salle de classe | no_helmet | 14 038 | 0,4 % |

Le rappel « sans casque » global (0,994) masque une forte disparité : il est de 0,996 sur les salles de classe, mais **de seulement 0,88 sur les images de chantier**, qui sont pourtant le contexte réel du client. Comme 98 % des têtes sans casque de validation proviennent de SCUT-HEAD, le score global surestime la performance sur chantier. C'est la confirmation chiffrée du biais identifié en section 2. L'échantillon de chantier est petit (284 têtes), donc ce chiffre reste approximatif.

Selon la taille, les erreurs sur les casques augmentent quand la tête rétrécit (0,9 % au-delà de 64 px, contre 4,2 % sous 16 px). Pour les têtes sans casque, le taux est légèrement plus élevé sur les grandes têtes (1,0 %), où un chapeau ou une casquette est bien visible et trompe le modèle.

**Causes des 93 têtes sans casque classées « casque ».**

1. **Couvre-chefs qui ne sont pas des casques (cause majoritaire)** : chapeaux de paille, casquettes, bonnets, bobs, couronnes, visières. Le modèle a appris « objet sur la tête » plutôt que « casque de chantier ».
2. **Casque d'une personne voisine dans la vignette** : dans les scènes denses, la marge de 15 % fait entrer le casque du voisin. Quelques cas pourraient être des erreurs d'annotation.
3. **Têtes floues, sombres ou de moins de 16 px.**
4. **Cas atypiques** : costumes, têtes vues de dos.

Contrairement à la baseline, ces erreurs portent sur des cas réellement ambigus.

**Pistes d'amélioration (pour la section 7)** : rapporter systématiquement les résultats sur les seules images de chantier ; enrichir l'entraînement avec des têtes de chantier sans casque, notamment coiffées d'un chapeau ou d'une casquette ; abaisser le seuil de décision de la classe « sans casque » pour privilégier le rappel ; réduire la marge des vignettes dans les scènes denses.
