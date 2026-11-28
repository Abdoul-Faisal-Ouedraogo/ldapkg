# CHEMINEMENT DU COURS : comprendre avant d'utiliser le package.
# Ouvrir ldapkg.Rproj dans RStudio, puis executer ce script par petits blocs.
# Reference : Ricco Rakotomalala, Pratique de l'Analyse Discriminante Lineaire,
# version 1.0, chapitre 1 (p. 27-38) et chapitre 4 (p. 88-103).
# Forward : adaptation du script forward_lda.r et de son schema algorithmique
# fournis par l'enseignant. Stepwise : combinaison decrite p. 88, code du projet.

if (file.exists("DESCRIPTION") && requireNamespace("pkgload", quietly = TRUE)) {
  pkgload::load_all(".", quiet = TRUE)
} else {
  library(ldapkg)
}

# 1. CHAPITRE 1 : estimer les fonctions de classement, comme dans DATA 1.
X <- data.frame(X1 = c(0, 2, 4, 6, 8, 5, 7, 9, 11, 13, 4),
                X2 = c(3, 1, 6, 9, 7, 2, 0, 4, 8, 6, 0))
y <- factor(c(rep("g1", 5), rep("g2", 6)))
n <- nrow(X)
K <- nlevels(y)
n_k <- table(y)
pi_k <- as.numeric(n_k) / n
mb_k <- as.matrix(aggregate(X, list(y), mean)[, -1, drop = FALSE])
V_k <- lapply(levels(y), function(k) cov(X[y == k, , drop = FALSE]))

# W estime la covariance commune : diviseur n-K pour les coefficients.
W <- Reduce("+", lapply(seq_len(K), function(k) (n_k[k] - 1) * V_k[[k]])) / (n - K)
invW <- solve(W)
coef_ <- t(mb_k %*% invW)
colnames(coef_) <- levels(y)
intercept_ <- log(pi_k) - 0.5 * diag(mb_k %*% invW %*% t(mb_k))
print(W)
print(round(coef_, 6))
print(round(intercept_, 6))

# Le package effectue les memes calculs mathematiques, avec des protections
# numeriques : Cholesky, standardisation et recentrage avant la prediction.
modele_data1 <- LDAClassifier$new()$fit(X, y)
stopifnot(isTRUE(all.equal(unname(modele_data1$coefficients), unname(coef_))))
stopifnot(isTRUE(all.equal(unname(modele_data1$intercept), unname(intercept_))))

# 2. CHAPITRE 1 : passer des coefficients aux scores, puis aux probabilites.
nouveau <- data.frame(X1 = 6, X2 = 7)
scores_ <- as.matrix(nouveau) %*% coef_
scores_ <- sweep(scores_, 2, intercept_, "+")
pred_ <- levels(y)[max.col(scores_, ties.method = "first")]
prob_ <- exp(scores_ - max(scores_))
prob_ <- prob_ / sum(prob_)
print(scores_)
print(pred_)
print(prob_)
print(modele_data1$predict(nouveau))
print(modele_data1$predict_proba(nouveau))

# 3. CHAPITRE 4 : preparer DATA 2 une seule fois pour la selection.
D <- ldapkg_example("eaux_de_vie")
X <- D[, setdiff(names(D), "TYPE"), drop = FALSE]
y <- D$TYPE
n <- nrow(X)
K <- nlevels(y)
n_k <- table(y)

# Wb et Vb ont le MEME diviseur n pour le lambda de Wilks (cours p. 101).
# Contrairement au W de classement, Wb est une covariance biaisee.
Wb <- Reduce("+", lapply(levels(y), function(k) {
  (n_k[k] - 1) * cov(X[y == k, , drop = FALSE])
})) / n
Vb <- (n - 1) / n * cov(X)
lambda_depart <- det(Wb) / det(Vb)
print(lambda_depart)             # 0.06671324 : modele complet.

# 4. FORWARD : partir de {}, tester toutes les candidates, accepter si p<0.01.
# Dans R/selection.R, retrouver curVars, candidatsVars, curLambda, q et curRes.
forward <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01, verbose = TRUE)
print(system.time(forward$fit(X, y))) # Temps de fit, preparation comprise.
print(forward$selection_elapsed)    # Temps de la recherche uniquement.
print(forward$variables)            # MEOH, BU1, MEPR (ordre d'entree).
print(forward$selection_history)
stopifnot(identical(forward$variables, c("MEOH", "BU1", "MEPR")))

# 5. BACKWARD : partir du modele complet, retirer la pire si p>0.01.
# Les candidates sont ici les variables ENCORE DANS le modele.
backward <- LDAClassifier$new(selection = "backward", alpha_stay = 0.01, verbose = TRUE)
backward$fit(X, y)
print(backward$selection_history)   # Retraits : ISOP, ACET, ACAL.
print(backward$variables)           # MEOH, BU1, BU2, MEPR, PRO1.
stopifnot(identical(backward$selection_history$variable, c("ISOP", "ACET", "ACAL")))

# 6. STEPWISE : une entree, puis reexaminer les retraits jusqu'a stabilite.
# Cette combinaison reprend la description de la p. 88. Le livre ne fournit
# pas une fonction R stepwise detaillee comparable a sel.backward().
stepwise <- LDAClassifier$new(selection = "stepwise", alpha_enter = 0.01,
                              alpha_stay = 0.05, verbose = TRUE)
stepwise$fit(X, y)
print(stepwise$selection_history)
print(stepwise$variables)

# 7. RETROUVER L'EXEMPLE BREAST DU SCRIPT DE L'ENSEIGNANT.
breast <- ldapkg_example("breast_forward")
Xb <- breast[, setdiff(names(breast), "classe"), drop = FALSE]
mb <- LDAClassifier$new(selection = "forward", alpha_enter = 0.001, verbose = TRUE)
mb$fit(Xb, breast$classe)
print(mb$variables)                 # ucellsize, bnuclei, clump, normnucl.
stopifnot(identical(mb$variables, c("ucellsize", "bnuclei", "clump", "normnucl")))

# 8. COMPRENDRE LA REGLE D'ARRET : aucune variable n'est forcement retenue.
sans_variable <- LDAClassifier$new(selection = "forward", alpha_enter = 1e-300)
sans_variable$fit(iris[, 1:4], iris$Species)
print(sans_variable$variables)     # character(0), comme le modele nul du cours.
print(sans_variable$predict_proba(data.frame(row.names = 1:2)))

# 9. VERIFIER LES MODELES : significativite ne signifie pas performance optimale.
cv_forward <- forward$cv(X, y, folds = 5, seed = 2026)
cv_backward <- backward$cv(X, y, folds = 5, seed = 2026)
print(data.frame(methode = c("forward", "backward"),
                 accuracy = c(cv_forward$accuracy, cv_backward$accuracy),
                 couverture = c(cv_forward$coverage, cv_backward$coverage)))

# Questions a expliquer avec tes propres mots :
# - Pourquoi curLambda vaut-il 1 quand curVars est vide ?
# - Pourquoi utilise-t-on n-K pour W, mais un meme n pour Wb et Vb ?
# - Pourquoi le seuil alpha intervient-il apres la comparaison des candidates ?
# - Pourquoi forward et backward peuvent-ils garder des variables differentes ?
# - Pourquoi le F d'entree differe-t-il du F partiel dans le modele final ?
# - Pour un facteur, pourquoi tester les indicatrices ensemble et comparer p ?
