# Selection pas a pas par le lambda de Wilks -------------------------------
# Adaptation pedagogique de Ricco Rakotomalala, Pratique de l'analyse
# discriminante lineaire, chapitre 4, pp. 88-102, et du script forward_lda.r.
# Les noms curVars, candidatsVars, curLambda, q et tmp* suivent le deroulement
# du cours ; il ne s'agit pas d'une copie litterale du programme fourni.
# La strategie stepwise combine ajout et retraits, comme decrit p. 88.
# Le test des blocs qualitatifs suit l'extension expliquee p. 103.

#' Lambda en logarithme, avec la convention du modele nul : Lambda_0 = 1.
#' @noRd
.selection_log_lambda <- function(W, V, variables, assign) {
  colonnes <- which(assign %in% variables)
  if (length(colonnes) == 0L) return(0)
  .logdet(W[colonnes, colonnes, drop = FALSE]) -
    .logdet(V[colonnes, colonnes, drop = FALSE])
}

#' Evaluer chaque ajout ou retrait a partir des determinants des sous-matrices.
#' @noRd
.selection_candidates <- function(curVars, candidatsVars, curLambda,
                                  W, V, assign, n, K, q, phase, journal) {
  # Pour une variable qualitative, q compte les colonnes indicatrices : ce
  # sont ces dimensions qui interviennent dans les degres de liberte.
  curLogLambda <- .selection_log_lambda(W, V, curVars, assign)
  curRes <- data.frame(variable = candidatsVars,
                       partial_wilks = rep(NA_real_, length(candidatsVars)),
                       wilks = NA_real_, F = NA_real_, p_value = NA_real_,
                       elapsed = NA_real_, stringsAsFactors = FALSE)
  tailles <- vapply(candidatsVars, function(v) sum(assign == v), integer(1L))
  logPValues <- rep(NA_real_, length(candidatsVars))

  for (v in candidatsVars) {
    # Former le modele candidat, puis ses matrices W et V.
    tmpVars <- if (phase == "enter") c(curVars, v) else setdiff(curVars, v)
    colonnes <- which(assign %in% tmpVars)
    tmpW <- W[colonnes, colonnes, drop = FALSE]
    tmpV <- V[colonnes, colonnes, drop = FALSE]
    tmpLogLambda <- if (length(colonnes) == 0L) 0 else .logdet(tmpW) - .logdet(tmpV)
    tmpLambda <- exp(tmpLogLambda)
    ligne <- match(v, candidatsVars)
    m <- unname(tailles[ligne])

    # Le lambda partiel mesure l'apport du candidat, conditionnellement aux
    # autres variables. Le lambda global tmpLambda est celui affiche en cours.
    logPartiel <- if (phase == "enter") tmpLogLambda - curLogLambda else {
      curLogLambda - tmpLogLambda
    }
    tmpPartiel <- exp(logPartiel)
    if (m == 1L) {
      # Formules scalaires du cours : F-to-Enter p. 90, F-to-Remove p. 96.
      ddlNum <- K - 1L
      if (phase == "enter") {
        ddlDenom <- n - K - q
        tmpF <- ddlDenom / ddlNum * (curLambda / tmpLambda - 1)
      } else {
        ddlDenom <- n - K - q + 1L
        tmpF <- ddlDenom / ddlNum * (tmpLambda / curLambda - 1)
      }
      # Si deux lambdas sont trop petits pour etre representes (0/0), leur
      # rapport reste calculable a partir de leurs logarithmes.
      if (is.na(tmpF)) tmpF <- ddlDenom / ddlNum * expm1(-logPartiel)
      tmpF <- max(0, tmpF)
      tmpPValue <- if (ddlDenom > 0) {
        stats::pf(tmpF, ddlNum, ddlDenom, lower.tail = FALSE)
      } else NA_real_
      if (ddlDenom <= 0) tmpF <- NA_real_
    } else {
      # Les indicatrices d'une meme variable sont traitees ensemble. Le test
      # de Rao generalise le F scalaire ; ses ddl dependent de la taille m.
      autres <- if (phase == "enter") q else q - m
      rf <- .rao_F(tmpPartiel, m, K - 1L, n - K - autres)
      tmpF <- rf[["F"]]
      tmpPValue <- rf[["p_value"]]
      ddlNum <- rf[["df1"]]
      ddlDenom <- rf[["df2"]]
    }
    curRes[ligne, c("partial_wilks", "wilks", "F", "p_value", "elapsed")] <-
      c(tmpPartiel, tmpLambda, tmpF, tmpPValue, journal$elapsed())
    if (is.finite(tmpPValue)) {
      logPValues[ligne] <- stats::pf(tmpF, ddlNum, ddlDenom,
                                    lower.tail = FALSE, log.p = TRUE)
    }
  }

  # Pour les variables scalaires : F decroissant a l'entree, croissant au
  # retrait. Avec des blocs de ddl differents, comparer les p-values (p. 103).
  # Leur logarithme evite des egalites artificielles par sous-debordement.
  ordre <- if (all(tailles == 1L)) {
    order(if (phase == "enter") -curRes$F else curRes$F, na.last = TRUE)
  } else {
    order(if (phase == "enter") logPValues else -logPValues, na.last = TRUE)
  }
  curRes[ordre, , drop = FALSE]
}

#' @param E,Tm Matrices intra-classes et totale de sommes de carres/produits.
#' @param assign Nom de la variable initiale de chaque colonne encodee.
#' @param method Methode : forward, backward ou stepwise.
#' @param verbose Afficher les candidats, les actions et la raison d'arret.
#' @return Variables selectionnees, historique, trace, duree et raison d'arret.
#' @noRd
.select_variables <- function(E, Tm, assign, n, K, method,
                              alpha_enter, alpha_stay, verbose = FALSE) {
  journal <- .selection_logger(verbose)
  # Matrices biaisees du cours, pp. 100-101 : W = E/n et V = T/n. Le facteur
  # commun 1/n s'annule dans chaque rapport de determinants. E et T peuvent
  # aussi avoir ete standardisees ensemble, ce qui laisse Lambda inchange.
  W <- E / n
  V <- Tm / n
  vars <- unique(assign)
  if (method == "backward") {
    curVars <- vars
    curLambda <- exp(.selection_log_lambda(W, V, curVars, assign))
    q <- length(assign)
  } else {
    curVars <- character(0L)
    curLambda <- 1.0
    q <- 0L
  }
  candidatsVars <- setdiff(vars, curVars)
  iteration <- 0L
  max_iter <- max(100L, 10L * length(vars))
  cle_modele <- function() paste(as.integer(vars %in% curVars), collapse = "")
  modeles_visites <- cle_modele()

  if (method %in% c("forward", "stepwise")) {
    repeat {
      if (length(candidatsVars) == 0L) {
        stop_reason <- "All variables are in the model."
        break
      }
      if (iteration >= max_iter) {
        stop_reason <- "Maximum iteration limit reached before convergence."
        warning(stop_reason, call. = FALSE)
        break
      }
      iteration <- iteration + 1L
      curRes <- .selection_candidates(curVars, candidatsVars, curLambda,
                                      W, V, assign, n, K, q, "enter", journal)
      journal$evaluate(iteration, "enter", curRes)
      if (!is.finite(curRes$p_value[1L])) {
        stop_reason <- "No candidate has a finite entry test."
        break
      }
      if (curRes$p_value[1L] >= alpha_enter) {
        stop_reason <- "No candidate meets alpha_enter."
        break
      }
      # La premiere ligne est la meilleure candidate. Ne jamais forcer son
      # entree si le seuil est manque : le cours autorise q* = 0 (p. 89).
      theBest <- curRes$variable[1L]
      curVars <- c(curVars, theBest)
      candidatsVars <- setdiff(vars, curVars)
      curLambda <- curRes$wilks[1L]
      q <- sum(assign %in% curVars)
      journal$action("enter", theBest, curRes$F[1L], curRes$p_value[1L], curLambda)

      if (method == "stepwise") {
        # Apres l'ajout, refaire les tests apres CHAQUE retrait : une variable
        # eliminee peut modifier la pertinence de celles qui restent.
        while (length(curVars) > 0L) {
          curRes <- .selection_candidates(curVars, curVars, curLambda,
                                          W, V, assign, n, K, q, "remove", journal)
          journal$evaluate(iteration, "remove", curRes)
          if (!is.finite(curRes$p_value[1L]) || curRes$p_value[1L] <= alpha_stay) break
          theWorst <- curRes$variable[1L]
          curVars <- setdiff(curVars, theWorst)
          candidatsVars <- setdiff(vars, curVars)
          curLambda <- curRes$wilks[1L]
          q <- sum(assign %in% curVars)
          journal$action("remove", theWorst, curRes$F[1L], curRes$p_value[1L], curLambda)
        }
      }
      # Une combinaison de seuils peut faire entrer puis ressortir la meme
      # variable. Signaler le cycle au lieu de boucler ou d'arreter en silence.
      modele <- cle_modele()
      if (modele %in% modeles_visites) {
        stop_reason <- "Repeated model detected; selection stopped to prevent cycling."
        warning(stop_reason, call. = FALSE)
        break
      }
      modeles_visites <- c(modeles_visites, modele)
    }
  } else {
    # Backward part du modele complet. Un retrait est definitif, et le dernier
    # predicteur peut etre retire lui aussi (regle d'arret du cours, p. 96).
    repeat {
      if (length(curVars) == 0L) {
        stop_reason <- "All variables have been removed."
        break
      }
      iteration <- iteration + 1L
      candidatsVars <- curVars
      curRes <- .selection_candidates(curVars, candidatsVars, curLambda,
                                      W, V, assign, n, K, q, "remove", journal)
      journal$evaluate(iteration, "remove", curRes)
      if (!is.finite(curRes$p_value[1L])) {
        stop_reason <- "No variable has a finite removal test."
        break
      }
      if (curRes$p_value[1L] <= alpha_stay) {
        stop_reason <- "All remaining variables meet alpha_stay."
        break
      }
      theWorst <- curRes$variable[1L]
      curVars <- setdiff(curVars, theWorst)
      curLambda <- curRes$wilks[1L]
      q <- sum(assign %in% curVars)
      journal$action("remove", theWorst, curRes$F[1L], curRes$p_value[1L], curLambda)
    }
  }
  journal$finish(curVars, stop_reason)
}
