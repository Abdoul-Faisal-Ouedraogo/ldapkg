# Journal de selection : affichage, trace et chronometrage sont separes des
# boucles statistiques afin de laisser leur deroulement lisible.

#' @noRd
.selection_logger <- function(verbose = FALSE) {
  started <- proc.time()[["elapsed"]]
  elapsed <- function() max(0, proc.time()[["elapsed"]] - started)
  history <- list()
  trace <- list()

  evaluate <- function(iteration, phase, curRes) {
    chronological <- curRes[order(curRes$elapsed), , drop = FALSE]
    trace[[length(trace) + 1L]] <<- data.frame(
      iteration = rep(iteration, nrow(chronological)), phase = phase,
      action = "candidate", chronological, stringsAsFactors = FALSE)
    if (isTRUE(verbose)) {
      cat(sprintf("\nEtape %d - %s\n", iteration,
                  if (phase == "enter") "entree" else "retrait"))
      # Presentation du support du cours : lambda global du modele candidat,
      # F differentiel et p-value ; le lambda partiel reste dans la trace.
      affichage <- data.frame(Lambda = curRes$wilks, F = curRes$F,
                              "p-value" = curRes$p_value,
                              row.names = curRes$variable, check.names = FALSE)
      print(affichage, digits = 6)
    }
    invisible(NULL)
  }

  record_action <- function(action, variable, F, p_value, wilks) {
    tab <- trace[[length(trace)]]
    tab$action[tab$variable == variable] <- action
    trace[[length(trace)]] <<- tab
    history[[length(history) + 1L]] <<- data.frame(
      step = length(history) + 1L, action = action, variable = variable,
      F = F, p_value = p_value, wilks = wilks, elapsed = elapsed(),
      stringsAsFactors = FALSE)
    if (isTRUE(verbose)) {
      cat(sprintf("==> Variable %s dans le modele : %s\n",
                  if (action == "enter") "introduite" else "retiree", variable))
    }
    invisible(NULL)
  }

  finish <- function(selected, stop_reason) {
    history_df <- if (length(history)) do.call(rbind, history) else {
      data.frame(step = integer(0), action = character(0), variable = character(0),
                 F = numeric(0), p_value = numeric(0), wilks = numeric(0),
                 elapsed = numeric(0), stringsAsFactors = FALSE)
    }
    trace_df <- if (length(trace)) do.call(rbind, trace) else {
      data.frame(iteration = integer(0), phase = character(0), action = character(0),
                 variable = character(0), partial_wilks = numeric(0),
                 wilks = numeric(0), F = numeric(0), p_value = numeric(0),
                 elapsed = numeric(0), stringsAsFactors = FALSE)
    }
    rownames(history_df) <- NULL
    rownames(trace_df) <- NULL
    total <- elapsed()
    if (isTRUE(verbose)) {
      cat(sprintf("Fin du processus : %s\nTemps total : %.3f s\n", stop_reason, total))
    }
    list(selected = selected, history = history_df, trace = trace_df,
         elapsed = total, stop_reason = stop_reason)
  }

  list(elapsed = elapsed, evaluate = evaluate, action = record_action, finish = finish)
}
