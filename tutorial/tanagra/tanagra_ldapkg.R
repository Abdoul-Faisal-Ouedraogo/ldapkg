# Tutoriel Tanagra (02/12/2020) adapte a ldapkg.
# Ouvrir ldapkg.Rproj, puis : source("tutorial/tanagra/tanagra_ldapkg.R")
# Source des donnees : archive locale lda_discriminR.zip, Data_LDA_R.xlsx.
# Le code du package n'est pas modifie par ce script.

if (!file.exists("DESCRIPTION") ||
    read.dcf("DESCRIPTION")[1L, "Package"] != "ldapkg") {
  stop("Ouvrir ldapkg.Rproj et lancer le script depuis la racine du projet.")
}
if (!requireNamespace("pkgload", quietly = TRUE)) {
  stop("Installer pkgload avec install.packages('pkgload'), puis relancer.")
}
pkgload::load_all(".", quiet = TRUE)

dossier <- file.path("tutorial", "tanagra")
sorties <- file.path(dossier, "resultats")
dir.create(sorties, recursive = TRUE, showWarnings = FALSE)

# 1. Importation : les TSV sont les deux feuilles du classeur, sans changement.
# Pas de dependance Java ni readxl pour cette version.
D1 <- utils::read.delim(file.path(dossier, "data", "DATA_TRAIN.tsv"),
                       stringsAsFactors = FALSE, check.names = FALSE)
D2 <- utils::read.delim(file.path(dossier, "data", "DATA_PREDICT.tsv"),
                       stringsAsFactors = FALSE, check.names = FALSE)
# Autre possibilite, avec readxl installe :
# fichier <- file.path(dossier, "data", "Data_LDA_R.xlsx")
# D1 <- as.data.frame(readxl::read_excel(fichier, sheet = "DATA_TRAIN"))
# D2 <- as.data.frame(readxl::read_excel(fichier, sheet = "DATA_PREDICT"))

predicteurs <- c("MEOH", "ACET", "BU1", "BU2", "ISOP", "MEPR", "PRO1", "ACAL")
D1$TYPE <- factor(D1$TYPE, levels = c("KIRSCH", "MIRAB", "POIRE"))
X <- D1[, predicteurs, drop = FALSE]
y <- D1$TYPE
stopifnot(nrow(D1) == 52L, nrow(D2) == 50L,
          all(stats::complete.cases(D1)), all(stats::complete.cases(D2)))
str(D1)
print(table(y))

# 2. Modele complet : equivalent de stepdisc = FALSE.
# NULL signifie probabilites a priori egales aux frequences d'apprentissage.
mdl <- LDAClassifier$new(priors = NULL, selection = "none")
mdl$fit(X, y)
print(mdl)
summary(mdl)
fonctions_completes <- rbind("_CONST_" = mdl$intercept, mdl$coefficients)
print(fonctions_completes)

# 3. Predictions et probabilites des 50 individus, sans leur vraie classe.
pred <- mdl$predict(D2)
proba <- mdl$predict_proba(D2)
print(pred)
print(table(pred))
# Interface S3 equivalente : predict(mdl, D2) et predict(mdl, D2, type = "prob").
# Le compte 15/19/16 reproduit le PDF ; ce n'est PAS une mesure d'exactitude.
stopifnot(identical(as.integer(table(pred)), c(15L, 19L, 16L)))

# 4. Selection forward : equivalent de pval_cut = 0.01 dans le PDF.
mdl_sel <- LDAClassifier$new(priors = NULL, selection = "forward",
                             alpha_enter = 0.01, verbose = TRUE)
mdl_sel$fit(X, y)
print(mdl_sel$variables)
print(mdl_sel$selection_history)
print(mdl_sel$selection_trace)
cat("Temps de selection (secondes) :", mdl_sel$selection_elapsed, "\n")
fonctions_selection <- rbind("_CONST_" = mdl_sel$intercept, mdl_sel$coefficients)
print(fonctions_selection)
stopifnot(identical(mdl_sel$variables, c("MEOH", "BU1", "MEPR")))
stopifnot(isTRUE(all.equal(
  mdl_sel$selection_history$wilks,
  c(0.282628838672533, 0.192546939167529, 0.147786005256134),
  tolerance = 1e-10)))

# Comparaison au modele final imprime dans le PDF (precision de son affichage).
reference_selection <- matrix(c(
  -3.610716965, 0.006922254, -0.076617322, 0.086677674,
  -14.77537494, 0.02132093, 0.40104435, -0.03247434,
  -18.37109920, 0.02261872, 0.37352181, 0.04674687
), nrow = 4L, dimnames = dimnames(fonctions_selection))
ecart_reference <- max(abs(fonctions_selection - reference_selection))
stopifnot(ecart_reference < 1e-7)
cat("Ecart maximal aux coefficients arrondis du PDF :", ecart_reference, "\n")

# La selection a deja reajuste le modele : nul besoin de klaR pour l'utiliser.
pred_sel <- mdl_sel$predict(D2[, mdl_sel$variables, drop = FALSE])
proba_sel <- mdl_sel$predict_proba(D2)
print(table(pred_sel))

# Retrouver le partial R2 de l'historique du PDF pour ces entrees numeriques :
# partial R2 = 1 - lambda_partiel ; lambda_partiel = lambda_apres/lambda_avant.
historique <- mdl_sel$selection_history
lambda_avant <- c(1, utils::head(historique$wilks, -1L))
historique$partial_wilks <- historique$wilks / lambda_avant
historique$partial_R2 <- 1 - historique$partial_wilks
print(historique)
# $var_importance est conditionnel aux AUTRES variables du modele final ;
# il ne represente pas les tests d'entree des etapes precedentes.

# Le PDF affiche aussi TOUS les candidats a chaque etape. Le package ne
# conserve que les actions retenues dans selection_history. On peut retrouver
# les tableaux de candidats avec son API publique, en ajustant S puis S + v.
# La formule de F ci-dessous concerne l'ajout d'UNE variable numerique.
candidats_forward <- list()
ordre_entree <- historique$variable
for (etape in seq_len(length(ordre_entree) + 1L)) {
  S <- utils::head(ordre_entree, etape - 1L)
  candidats <- setdiff(predicteurs, S)
  lambda_S <- if (!length(S)) 1 else
    LDAClassifier$new()$fit(X[, S, drop = FALSE], y)$wilks
  tableau <- do.call(rbind, lapply(candidats, function(v) {
    temporaire <- LDAClassifier$new()$fit(X[, c(S, v), drop = FALSE], y)
    lambda_partiel <- temporaire$wilks / lambda_S
    df1 <- nlevels(y) - 1L
    df2 <- nrow(X) - nlevels(y) - length(S)
    Fval <- (1 / lambda_partiel - 1) * df2 / df1
    data.frame(variable = v, partial_R2 = 1 - lambda_partiel,
               F = Fval, p_value = stats::pf(Fval, df1, df2, lower.tail = FALSE))
  }))
  candidats_forward[[paste0("etape_", etape)]] <- tableau
}
print(candidats_forward)

# 5. Interpretation : separation globale, contributions, axes et individus.
print(mdl$wilks_test)
print(mdl$var_importance[order(-mdl$var_importance$F), ])
print(mdl_sel$var_importance)
axes <- data.frame(
  axe = colnames(mdl$axes), valeur_propre = mdl$eigenvalues,
  part_inertie_discriminante = mdl$eigenvalues / sum(mdl$eigenvalues),
  correlation_canonique = mdl$canonical_cor
)
print(axes)
print(mdl$axes)       # Deux axes au maximum pour trois classes.
print(mdl$centroids)
scores_nouveaux <- mdl$transform(D2)
# $coefficients (3 fonctions de classement) et $axes (2 axes) sont differents.
# Utiliser les donnees brutes : le package gere sa standardisation interne.

# 6. Evaluation : apprentissage puis validation croisee de toute la procedure.
print(mdl$confusion)
print(mdl$class_metrics())
print(mdl_sel$confusion)
print(mdl_sel$class_metrics())
cv_complet <- mdl$cv(X, y, folds = 5, seed = 2026)
cv_selection <- mdl_sel$cv(X, y, folds = 5, seed = 2026)
# La selection est REFAITE dans chaque pli, a partir des huit variables.
# Ne pas passer seulement X[, mdl_sel$variables] : cela utiliserait une
# selection ayant deja observe toutes les etiquettes avant la validation.
stopifnot(cv_complet$n == nrow(X), cv_selection$n == nrow(X),
          cv_complet$coverage == 1, cv_selection$coverage == 1)
# Les predictions NA comptent comme erreurs dans accuracy. Consulter coverage
# et n_unclassified pour distinguer les erreurs de classement des abstentions.
comparaison <- data.frame(
  modele = c("complet", "forward_0.01"),
  nb_variables_modele_final = c(length(mdl$variables), length(mdl_sel$variables)),
  accuracy_apprentissage = c(mdl$accuracy, mdl_sel$accuracy),
  accuracy_cv_5_plis = c(cv_complet$accuracy, cv_selection$accuracy),
  n_cv = c(cv_complet$n, cv_selection$n),
  taux_erreur_cv = c(cv_complet$error_rate, cv_selection$error_rate)
)
print(comparaison)
# Un seuil significatif ne garantit pas de meilleures predictions.
# Ces deux scores concernent un seul decoupage d'un petit echantillon.

# 7. Autres options du constructeur (extensions au tutoriel).
mdl_backward <- LDAClassifier$new(selection = "backward", alpha_stay = 0.01)$fit(X, y)
mdl_stepwise <- LDAClassifier$new(selection = "stepwise",
                                alpha_enter = 0.01, alpha_stay = 0.05)$fit(X, y)
print(mdl_backward$variables)
print(mdl_stepwise$selection_history)
mdl_equal <- LDAClassifier$new(priors = "equal")$fit(X, y)
mdl_priors <- LDAClassifier$new(priors = c(KIRSCH = 0.2, MIRAB = 0.3, POIRE = 0.5))$fit(X, y)
print(mdl_equal$priors)
print(mdl_priors$priors)
# Les autres priors peuvent modifier les predictions : garder NULL pour le PDF.

# 8. Predicteurs categoriels et valeurs manquantes : autre jeu, autre objectif.
# Les huit variables Tanagra sont numeriques ; customers demontre le codage.
clients <- ldapkg_example("customers")
Xc <- clients[, setdiff(names(clients), "churn"), drop = FALSE]
m_cat <- LDAClassifier$new(selection = "stepwise", na_action = "omit")
m_cat$fit(Xc, clients$churn)
print(m_cat$features)
print(m_cat$var_importance)      # Test par bloc de chaque variable categorielle.
print(m_cat$rows_used[1:5])      # Indices apres retrait des lignes incompletes.
# Avec na_action = "fail", le meme fit signale une erreur si des NA existent.

# 9. Robustesse aux colonnes constantes et redondantes.
Xr <- X
Xr$constante <- 1
Xr$copie_MEOH <- 2 * Xr$MEOH
mdl_robuste <- LDAClassifier$new()$fit(Xr, y)
print(mdl_robuste$dropped)
nd <- D2[1:3, , drop = FALSE]
nd$MEOH[2L] <- NA_real_
print(mdl$predict(nd))          # La deuxieme prediction est NA.

# 10. Exporter les tables, graphiques et modele pour le rapport/deploiement.
ecrire_csv <- function(objet, nom, row.names = FALSE) {
  utils::write.csv(objet, file.path(sorties, nom), row.names = row.names)
}
ecrire_csv(data.frame(D2, classe_complete = pred, classe_selection = pred_sel,
                     setNames(as.data.frame(proba), paste0("P_complet_", colnames(proba))),
                     setNames(as.data.frame(proba_sel), paste0("P_selection_", colnames(proba_sel)))),
           "predictions.csv")
ecrire_csv(comparaison, "comparaison_modeles.csv")
ecrire_csv(fonctions_completes, "coefficients_complets.csv", row.names = TRUE)
ecrire_csv(fonctions_selection, "coefficients_selection.csv", row.names = TRUE)
ecrire_csv(mdl$var_importance, "importance_complete.csv")
ecrire_csv(mdl_sel$var_importance, "importance_selection.csv")
ecrire_csv(historique, "historique_selection.csv")
ecrire_csv(mdl_sel$selection_trace, "trace_selection.csv")
ecrire_csv(data.frame(secondes = mdl_sel$selection_elapsed,
                      motif_arret = mdl_sel$selection_stop_reason), "temps_selection.csv")
for (nom in names(candidats_forward)) {
  ecrire_csv(candidats_forward[[nom]], paste0("candidats_forward_", nom, ".csv"))
}
ecrire_csv(axes, "axes.csv")
ecrire_csv(mdl$axes, "coefficients_axes.csv", row.names = TRUE)
ecrire_csv(mdl$scores, "scores_apprentissage.csv")
ecrire_csv(scores_nouveaux, "scores_nouveaux.csv")
ecrire_csv(cv_complet$confusion, "confusion_cv_complete.csv")
ecrire_csv(cv_selection$confusion, "confusion_cv_selection.csv")
ecrire_csv(cv_complet$per_class, "metriques_cv_complete.csv")
ecrire_csv(cv_selection$per_class, "metriques_cv_selection.csv")
ecrire_csv(m_cat$var_importance, "importance_clients.csv")

sauver_graphique <- function(modele, type, nom) {
  grDevices::png(file.path(sorties, nom), width = 1500, height = 1100, res = 160)
  on.exit(grDevices::dev.off(), add = TRUE)
  plot(modele, type = type)
}
for (type in c("axes", "importance", "confusion")) {
  sauver_graphique(mdl, type, paste0(type, "_complet.png"))
  sauver_graphique(mdl_sel, type, paste0(type, "_selection.png"))
}
utils::capture.output(summary(mdl), summary(mdl_sel), print(comparaison),
                      file = file.path(sorties, "synthese.txt"))
utils::capture.output(sessionInfo(), file = file.path(sorties, "sessionInfo.txt"))
saveRDS(mdl_sel, file.path(sorties, "modele_selection.rds"))
modele_recharge <- readRDS(file.path(sorties, "modele_selection.rds"))
stopifnot(identical(modele_recharge$predict(D2), pred_sel))
print(modele_recharge$describe_inputs())

# Dans RStudio, on peut aussi afficher directement :
# plot(mdl); plot(mdl, type = "importance"); plot(mdl, type = "confusion")
# Et lancer l'interface, separement (elle est bloquante) :
# ldapkg::run_app()
cat("\nTutoriel termine. Resultats :", normalizePath(sorties, winslash = "/"), "\n")
