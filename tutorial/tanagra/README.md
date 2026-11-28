# Refaire le tutoriel Tanagra avec `ldapkg`

Oui : `ldapkg` permet de reprendre les étapes principales du tutoriel de Ricco
Rakotomalala consacré à `discriminR` : estimation d'une LDA, interprétation des
fonctions de classement, prédiction de nouveaux individus et sélection forward.
Ce dossier adapte le parcours à l'interface R6 de ton package.

Le package ajoute notamment des axes canoniques, des graphiques, une validation
croisée et une application Shiny. Ces compléments sont distingués du parcours
original dans les étapes ci-dessous.

## 1. Les données et leur rôle

Le classeur original `Data_LDA_R.xlsx` contient deux feuilles :

| Feuille | Contenu | Utilisation |
|---|---|---|
| `DATA_TRAIN` | 52 observations, 8 mesures chimiques et la cible `TYPE` | Apprendre et interpréter le modèle |
| `DATA_PREDICT` | 50 observations, les mêmes 8 mesures, sans cible | Prédire les classes et leurs probabilités |

Les explicatives sont `MEOH`, `ACET`, `BU1`, `BU2`, `ISOP`, `MEPR`, `PRO1`, `ACAL`.
La cible comporte trois classes : `KIRSCH`, `MIRAB`, `POIRE`, avec respectivement
17, 15 et 20 observations d'apprentissage.

Les versions préparées pour le parcours sont dans `data/` : `DATA_TRAIN.tsv`
et `DATA_PREDICT.tsv`. Elles évitent toute ambiguïté sur les feuilles Excel.
Le classeur a été copié depuis ton archive `lda_discriminR.zip` ; les TSV en
reprennent les valeurs et les noms de colonnes, sans modifier les données.
Le document de référence est le [tutoriel Tanagra du 2 décembre 2020](https://eric.univ-lyon2.fr/ricco/tanagra/fichiers/fr_Tanagra_demo_lda_r_discriminR.pdf).

**Important :** la feuille `DATA_PREDICT` n'a pas de classes observées. On peut
y compter les prédictions, mais pas y calculer une exactitude, un taux d'erreur
ou une matrice de confusion comparant des classes observées et prédites.

## 2. Lancer le parcours en R

Ouvre `ldapkg.Rproj` dans RStudio : le dossier courant doit être la racine du
package, celle qui contient `DESCRIPTION`.

Si le package et ses dépendances ne sont pas encore installés :

```r
install.packages(c("R6", "pkgload"))
install.packages(".", repos = NULL, type = "source")
```

Exécute ensuite le script depuis cette racine :

```r
source("tutorial/tanagra/tanagra_ldapkg.R", encoding = "UTF-8")
```

Le script conserve ses résultats dans `tutorial/tanagra/resultats/` : tableaux
CSV, graphiques PNG, résumés texte et modèle sélectionné au format RDS. Les
objets `mdl`, `mdl_sel`, `cv_complet`, `cv_selection` et `comparaison` restent
disponibles dans R pour poursuivre l'exploration.

Pour comprendre les opérations, voici les commandes essentielles. Elles
peuvent aussi être exécutées une à une dans la console :

```r
library(ldapkg)
train <- read.delim("tutorial/tanagra/data/DATA_TRAIN.tsv")
nouveaux <- read.delim("tutorial/tanagra/data/DATA_PREDICT.tsv")
X <- train[, setdiff(names(train), "TYPE"), drop = FALSE]
y <- factor(train$TYPE)

modele <- LDAClassifier$new(priors = NULL, selection = "none")
modele$fit(X, y)
print(modele)
summary(modele)
```

`priors = NULL` utilise les fréquences des classes de l'apprentissage, comme
dans le parcours du tutoriel. Ne standardise pas séparément les nouveaux
individus : le package restitue ses coefficients dans les unités originales.

## 3. Correspondance entre le tutoriel et ton package

| Étape ou résultat | Avec `ldapkg` |
|---|---|
| Construire la LDA sur les 8 mesures | `LDAClassifier$new()$fit(X, y)` |
| Lire les effectifs et les probabilités a priori | `$class_counts`, `$priors` |
| Lire les moyennes des groupes | `$means` |
| Lire les fonctions de classement | `$coefficients`, `$intercept` |
| Tester la séparation globale | `$wilks`, `$wilks_test` |
| Étudier l'apport conditionnel d'une mesure | `$var_importance` |
| Prédire les 50 nouveaux individus | `$predict(nouveaux)` |
| Obtenir les probabilités des trois classes | `$predict_proba(nouveaux)` |
| Faire une sélection forward au seuil de 1 % | `selection = "forward", alpha_enter = 0.01` |
| Lire les étapes de la sélection | `$selection_history`, `$variables` |
| Estimer la performance sur l'apprentissage | `$confusion`, `$accuracy`, `$class_metrics()` |

```r
rbind(modele$coefficients, "(Constante)" = modele$intercept)
modele$wilks_test
modele$var_importance
predictions <- modele$predict(nouveaux)
probabilites <- modele$predict_proba(nouveaux)
table(predictions)
head(data.frame(classe = predictions, probabilites))
```

La reproduction a été vérifiée avec les données originales : coefficients du
modèle complet et effectifs prédits **15 KIRSCH, 19 MIRAB et 16 POIRE** concordent
avec le PDF. Ces effectifs ne mesurent pas la performance sans étiquette.

## 4. Reprendre la sélection de variables

```r
selectionne <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)
selectionne$fit(X, y)
selectionne$selection_history
selectionne$variables
selectionne$wilks_test
selectionne$predict(nouveaux[, selectionne$variables, drop = FALSE])
```

La séquence **MEOH, BU1, MEPR**, les lambdas de Wilks successifs et les
coefficients du modèle réduit ont aussi été reproduits. Le package emploie
les p-values du F de Rao ; une autre méthode ou un autre seuil peut changer
la sélection.

`$selection_history` conserve les entrées et sorties retenues. Le package expose
aussi `$selection_trace` (tous les candidats), `$selection_elapsed` (secondes)
et `$selection_stop_reason`. Avec `verbose = TRUE`, les tableaux et le temps
s'affichent pendant la sélection. Le script reconstitue également les tableaux
de tous les candidats affichés dans le PDF,
dans `candidats_forward` et des CSV. Il réajuste les sous-modèles avec l'API
publique et calcule le R² partiel pour ces prédicteurs numériques.
`$var_importance` mesure la contribution conditionnelle dans le modèle final :
ce n'est pas le tableau des candidats à une étape antérieure.

Pour explorer les autres stratégies disponibles, remplace `"forward"` par
`"backward"` ou `"stepwise"`. Avec stepwise, règle aussi `alpha_stay`, par
exemple `alpha_enter = 0.01, alpha_stay = 0.05`. Si aucune variable ne passe
le seuil d'entrée, aucune n'est forcée dans le modèle : les prédictions
reposent alors uniquement sur les probabilités a priori, sans axe discriminant.

## 5. Exploiter les compléments de ton package

**Axes canoniques et graphiques.** Les fonctions de classement ont une colonne
par classe ; les axes canoniques ont ici au plus deux colonnes.
`$coefficients` sert à classer, `$axes` à projeter.

```r
modele$axes
modele$eigenvalues
modele$canonical_cor
head(modele$scores)
modele$centroids
head(modele$transform(nouveaux))
plot(modele, type = "axes")
plot(modele, type = "importance")
plot(modele, type = "confusion")
```

Les pourcentages des valeurs propres décrivent l'inertie discriminante, pas la
variance totale des mesures. Le signe d'un axe peut varier entre logiciels
sans changer la séparation représentée.

**Évaluation.** L'exactitude d'apprentissage est optimiste. Estime aussi la
performance par validation croisée sur les 52 observations étiquetées :

```r
modele$confusion
modele$accuracy
modele$class_metrics()
cv <- modele$cv(X, y, folds = 5, seed = 2026)
cv$confusion
cv$accuracy
stopifnot(cv$n == nrow(X), cv$coverage == 1)
cv_selection <- selectionne$cv(X, y, folds = 5, seed = 2026)
```

La sélection est refaite à l'intérieur de chaque pli. Ce calcul est une
validation croisée stratifiée en 5 plis, pas un leave-one-out. Le contrôle de
`cv$coverage` est utile : les prédictions `NA` comptent comme erreurs dans le
score global ; `cv$n_unclassified` en donne le nombre et
`cv$accuracy_classified` décrit uniquement les individus classés.
Ne confonds pas ces résultats avec une évaluation sur un jeu externe étiqueté.
Avec les 5 plis et la graine 2026 du script, le modèle complet classe correctement
47/52 observations (90,38 %), la procédure forward 37/52 (71,15 %). Ces résultats
portent sur un petit échantillon et un seul découpage ; ils ne prouvent pas une
supériorité générale du modèle complet.

**Probabilités a priori.** Compare à `LDAClassifier$new(priors = "equal")$fit(X, y)`
ou à un vecteur positif nommé par classe : les décisions peuvent changer.

**Traçabilité et réutilisation.** Consulte `$features`, `$variables`, `$dropped`,
`$rows_used`, `$n_obs` et `$describe_inputs()` pour savoir ce que le modèle
emploie. Les méthodes usuelles `predict(modele, nouveaux)` et
`predict(modele, nouveaux, type = "prob")` sont aussi disponibles. Un modèle
peut être conservé avec `saveRDS()` puis rechargé avec `readRDS()`.

## 6. Faire la démonstration dans Shiny

Installe au besoin avec `install.packages(c("shiny", "DT"))`, puis lance `ldapkg::run_app()`.

1. Dans **Data**, choisis **Upload a file** et importe `data/DATA_TRAIN.tsv`.
   L'import Excel de l'application lit par défaut la première feuille : utilise
   les TSV pour distinguer explicitement apprentissage et nouveaux individus.
2. Choisis **TYPE** comme cible et les huit mesures comme explicatives.
3. Pour reproduire le modèle complet : **Class frequencies**, sélection
   **None**, test **0 %**, validation croisée **0** ; clique **Fit the model**.
4. Explore **Model**, **Coefficients**, **Variables**, **Discriminant axes** et
   **Performance**. Les performances affichées sont celles de l'apprentissage.
5. Dans **Deploy > From a file**, importe `data/DATA_PREDICT.tsv`, puis télécharge
   les prédictions. **One individual** permet de saisir un individu manuellement.
6. Reviens aux options, choisis **Forward**, seuil **0.01**, puis réajuste pour
   reproduire la sélection. Les étapes apparaissent dans **Coefficients**.
7. Pour une extension d'évaluation, active 5 plis de validation croisée et la
   graine **2026**. La validation réajuste des modèles internes sans modifier
   les coefficients du modèle principal. Un échantillon test de 20 % est une
   autre possibilité : lui réduit l'apprentissage et peut donc changer les
   coefficients par rapport au tutoriel.

Pour illustrer une mesure sans l'utiliser pour apprendre, ajoute-la aux
illustratives : elle est automatiquement exclue des explicatives. Réajuste
ensuite. Après un changement de données, l'application efface les anciens
résultats ; après réajustement, la prédiction individuelle doit être relancée.

## 7. Montrer la gestion des variables catégorielles

Utilise le jeu synthétique `customers` pour démontrer les explicatives catégorielles :

```r
clients <- ldapkg_example("customers")
Xc <- clients[, setdiff(names(clients), "churn"), drop = FALSE]
mixte <- LDAClassifier$new(selection = "stepwise")$fit(Xc, clients$churn)
mixte$features
mixte$var_importance
mixte$selection_history
```

Les facteurs sont encodés automatiquement et sélectionnés par blocs. Les lignes
incomplètes sont omises à l'ajustement par défaut ; `na_action = "fail"` permet
de les refuser. À la prédiction, une valeur manquante ou une modalité inconnue
peut produire `NA`. Cet exemple est une extension distincte du cas Tanagra.

## 8. Lire le code avec les chapitres 1 et 4 du cours

Le script [cheminement_cours.R](../cheminement_cours.R) se lance par blocs dans
RStudio. Il reprend DATA 1 pour les coefficients, DATA 2 pour forward/backward,
puis BREAST pour retrouver l'exemple fourni dans `forward_lda.r`.

La référence est **Ricco Rakotomalala, Pratique de l'Analyse Discriminante
Linéaire, version 1.0, Université Lumière Lyon 2**. Le code est une adaptation
attribuée au cours, avec des contrôles et des protections numériques du projet.

| Passage du cours | Où le retrouver |
|---|---|
| Chapitre 1, p. 27-32 : `mb_k`, `invW`, coefficients et constantes | `R/core.R`, fonction `.lda_solve()` |
| Chapitre 1, p. 33-38 : scores, maximum et probabilités | `$predict()` et `$predict_proba()` |
| Chapitre 4, p. 89-93 : forward | Boucle d'entrée de `R/selection.R` |
| Chapitre 4, p. 95-102 : backward | Boucle de retrait de `R/selection.R` |
| Principe stepwise, p. 88 | Ajout suivi de retraits répétés, dans `R/selection.R` |
| Variables qualitatives, p. 103 | Test de blocs avec comparaison des p-values |
| Tableaux et chronométrage du script forward | `R/selection_trace.R` |

Dans la sélection, `curVars` contient les variables retenues, `candidatsVars`
les candidates et `curLambda` le lambda du modèle courant. Pour chaque `v`,
on forme `tmpVars`, `tmpW`, `tmpV`, puis on calcule `tmpLambda`, `tmpF` et
`tmpPValue`. Une variable entre si `p < alpha_enter` ; elle sort si
`p > alpha_stay`. Après chaque modification, les candidates sont réévaluées.

Pour les coefficients du chapitre 1, **W = E/(n-K)**. Pour le lambda de
sélection, **Wb = E/n et Vb = T/n** : le même facteur s'annule dans le rapport
des déterminants. Mélanger ces deux usages changerait les résultats.

Résultats de référence :

- DATA 2, forward à 1 % : `MEOH`, `BU1`, `MEPR`.
- DATA 2, backward à 1 % : retrait de `ISOP`, `ACET`, `ACAL` ; cinq variables restent.
- BREAST, forward à 0,1 % : `ucellsize`, `bnuclei`, `clump`, `normnucl`.

Le livre donne le principe stepwise, mais pas une fonction R détaillée analogue
à `sel.backward()`. Notre boucle explicite cette combinaison. Quelques valeurs
de la prose du livre comportent des coquilles : par exemple, la p-value du
retrait d'ACAL est **0,1714373** dans le tableau et le code p. 101-102 ; c'est
cette valeur reproductible qui est utilisée.
