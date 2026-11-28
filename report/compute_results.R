# Reproduce the numerical tables and figures used by report.tex.
# Run from the project root: Rscript --vanilla report/compute_results.R
# Requires R6 and pkgload; no package source or installed library is modified.

args <- commandArgs(trailingOnly = FALSE)
script_arg <- args[startsWith(args, "--file=")]
extra_lib <- Sys.getenv("LDAPKG_R_LIBRARY")
if (nzchar(extra_lib)) .libPaths(c(extra_lib, .libPaths()))
if (length(script_arg) && basename(sub("^--file=", "", script_arg[1L])) == "compute_results.R") {
  script <- normalizePath(sub("^--file=", "", script_arg[1L]), winslash = "/")
  root <- dirname(dirname(script))
} else if (file.exists("DESCRIPTION")) {
  root <- normalizePath(".", winslash = "/")
} else if (file.exists("../DESCRIPTION")) {
  root <- normalizePath("..", winslash = "/")
} else {
  stop("Open ldapkg.Rproj or run this script with Rscript.")
}
if (!requireNamespace("pkgload", quietly = TRUE)) stop("Install pkgload before running this script.")
pkgload::load_all(root, quiet = TRUE)
out <- file.path(root, "report", "results")
fig <- file.path(root, "report", "figures")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(fig, recursive = TRUE, showWarnings = FALSE)
csv <- function(x, file, row.names = FALSE) {
  utils::write.csv(x, file.path(out, file), row.names = row.names)
}
fmt <- function(x, digits = 2) formatC(x, format = "f", digits = digits, decimal.mark = ",")
tex_escape <- function(x) gsub("_", "\\_", x, fixed = TRUE)
write_tex <- function(lines, file) writeLines(lines, file.path(out, file), useBytes = TRUE)

# DATA 2 / TRAIN: the fixed reference example from the instructor's book.
D <- ldapkg_example("eaux_de_vie")
X <- D[, setdiff(names(D), "TYPE"), drop = FALSE]
y <- D$TYPE
settings <- list(
  complet = list(selection = "none"),
  forward = list(selection = "forward", alpha_enter = 0.01),
  backward = list(selection = "backward", alpha_stay = 0.01),
  stepwise = list(selection = "stepwise", alpha_enter = 0.01, alpha_stay = 0.05)
)
models <- lapply(settings, function(parameters) {
  model <- do.call(LDAClassifier$new, parameters)
  model$fit(X, y)
  model$cv(X, y, folds = 5, seed = 2026)
  model
})
stopifnot(identical(models$forward$variables, c("MEOH", "BU1", "MEPR")))
stopifnot(identical(models$backward$selection_history$variable, c("ISOP", "ACET", "ACAL")))
comparison <- do.call(rbind, lapply(names(models), function(name) {
  model <- models[[name]]
  data.frame(modele = name, variables = length(model$variables), wilks = model$wilks,
             F = unname(model$wilks_test["F"]),
             p_value = unname(model$wilks_test["p_value"]),
             accuracy_apprentissage = model$accuracy,
             exacts_apprentissage = sum(diag(model$confusion)),
             accuracy_cv5 = model$cv_results$accuracy,
             exacts_cv5 = sum(diag(model$cv_results$confusion)),
             couverture_cv5 = model$cv_results$coverage,
             n = model$n_obs,
             variables_retenues = paste(model$variables, collapse = ", "),
             stringsAsFactors = FALSE)
}))
rownames(comparison) <- NULL
csv(comparison, "comparaison_modeles.csv")
for (name in names(models)) {
  model <- models[[name]]
  csv(as.data.frame(model$confusion), paste0("confusion_apprentissage_", name, ".csv"))
  csv(as.data.frame(model$cv_results$confusion), paste0("confusion_cv5_", name, ".csv"))
  csv(model$class_metrics(), paste0("metriques_apprentissage_", name, ".csv"))
  csv(model$cv_results$per_class, paste0("metriques_cv5_", name, ".csv"))
  csv(model$var_importance, paste0("importance_", name, ".csv"))
  csv(rbind(`(Constante)` = model$intercept, model$coefficients),
      paste0("coefficients_", name, ".csv"), row.names = TRUE)
  if (!is.null(model$selection_history)) {
    csv(model$selection_history, paste0("selection_historique_", name, ".csv"))
    csv(model$selection_trace, paste0("selection_candidats_", name, ".csv"))
  }
}
csv(data.frame(classe = models$complet$classes,
                effectif = as.integer(models$complet$class_counts),
                prior = as.numeric(models$complet$priors)), "classes.csv")
axes <- data.frame(axe = colnames(models$complet$axes),
                   valeur_propre = models$complet$eigenvalues,
                   inertie_discriminante = models$complet$eigenvalues / sum(models$complet$eigenvalues),
                   correlation_canonique = models$complet$canonical_cor)
csv(axes, "axes.csv")

# The tutorial supplies 50 new rows without a response: deployment can be
# checked, but their classification accuracy cannot be measured.
new_file <- file.path(root, "tutorial", "tanagra", "data", "DATA_PREDICT.tsv")
if (file.exists(new_file)) {
  new_X <- utils::read.delim(new_file, stringsAsFactors = FALSE)
  deployed <- lapply(models, function(m) {
    predicted <- m$predict(new_X)
    proba <- m$predict_proba(new_X)
    stopifnot(nrow(new_X) == 50L, sum(!is.na(predicted)) == 50L,
              max(abs(rowSums(proba) - 1)) < 1e-12)
    list(predicted = predicted, proba = proba)
  })
  for (name in names(deployed)) {
    csv(data.frame(individu = seq_len(nrow(new_X)),
                   classe_predite = deployed[[name]]$predicted,
                   deployed[[name]]$proba), paste0("predictions_50_", name, ".csv"))
  }
  csv(do.call(rbind, lapply(names(deployed), function(name) {
    data.frame(modele = name, classe = models[[name]]$classes,
               effectif_predit = as.integer(table(deployed[[name]]$predicted)))
  })), "deploiement_50.csv")
}

confusion_tex <- function(m, title) {
  rows <- vapply(seq_len(nrow(m)), function(i) {
    paste0(rownames(m)[i], " & ", paste(m[i, ], collapse = " & "), " \\\\")
  }, character(1L))
  c("\\begin{tabular}{lrrr}", "\\toprule",
    paste0("\\multicolumn{4}{c}{", title, "} \\\\") ,
    paste0("Observ\u00e9e / pr\u00e9dite & ", paste(colnames(m), collapse = " & "), " \\\\") ,
    "\\midrule", rows, "\\bottomrule", "\\end{tabular}")
}
write_tex(c(confusion_tex(models$complet$confusion, "Apprentissage"),
            "\\hfill", confusion_tex(models$complet$cv_results$confusion, "Validation crois\u00e9e")),
          "confusions_complet.tex")
stopifnot(sum(models$complet$confusion) == 52,
          sum(models$complet$cv_results$confusion) == 52,
          models$complet$cv_results$coverage == 1)

labels <- c(complet = "Complet", forward = "Forward", backward = "Backward", stepwise = "Stepwise")
rows <- vapply(seq_len(nrow(comparison)), function(i) {
  z <- comparison[i, ]
  sprintf("%s & %d & %s & %s & %s & %d/%d \\\\",
          labels[z$modele], z$variables, fmt(z$wilks, 4),
          fmt(100 * z$accuracy_apprentissage), fmt(100 * z$accuracy_cv5), z$exacts_cv5, z$n)
}, character(1L))
write_tex(c("\\begin{tabular}{lrrrrr}", "\\toprule",
            "Mod\u00e8le & $p$ & $\\Lambda$ & App. (\\%) & CV (\\%) & Corrects CV \\\\",
            "\\midrule", rows, "\\bottomrule", "\\end{tabular}"), "comparaison_modeles.tex")

h <- models$forward$selection_history
forward_rows <- vapply(seq_len(nrow(h)), function(i) {
  sprintf("%d & %s & %s & %s & %s \\\\", h$step[i], tex_escape(h$variable[i]),
          fmt(h$wilks[i], 6), fmt(h$F[i], 3), formatC(h$p_value[i], format = "e", digits = 2))
}, character(1L))
write_tex(c("\\begin{tabular}{rlrrr}", "\\toprule",
            "\u00c9tape & Variable entr\u00e9e & $\\Lambda$ global & $F$ d'entr\u00e9e & $p$ \\\\",
            "\\midrule", forward_rows, "\\bottomrule", "\\end{tabular}"), "historique_forward.tex")

# French-labelled vector graphics: reusable at publication resolution.
grDevices::pdf(file.path(fig, "lambda_forward.pdf"), width = 6.1, height = 3.2,
               family = "Helvetica", useDingbats = FALSE)
graphics::par(mar = c(4, 4.4, 1.0, 1.0), las = 1)
graphics::plot(0:nrow(h), c(1, h$wilks), type = "b", pch = 19, col = "#245b78", lwd = 2,
               xlab = "Nombre de variables retenues", ylab = "Lambda de Wilks",
               xaxt = "n", xlim = c(-0.1, nrow(h) + 0.25), ylim = c(0, 1.03))
graphics::axis(1, at = 0:nrow(h))
graphics::abline(h = tail(h$wilks, 1L), lty = 3, col = "grey65")
graphics::text(1:nrow(h), h$wilks, labels = h$variable, pos = 3, cex = 0.8)
invisible(grDevices::dev.off())

model <- models$complet
grDevices::pdf(file.path(fig, "axes_data2.pdf"), width = 6.1, height = 3.7,
               family = "Helvetica", useDingbats = FALSE)
graphics::par(mar = c(4, 4.4, 1.0, 1.0), las = 1)
colors <- c("#235f8d", "#cb7634", "#478267")
graphics::plot(model$scores[, 1], model$scores[, 2], pch = 19,
               col = grDevices::adjustcolor(colors[as.integer(y)], alpha.f = 0.72), cex = 0.8,
               xlab = paste0("LD1 (", fmt(100 * axes$inertie_discriminante[1]),
                             " % de l'inertie discriminante)"),
               ylab = paste0("LD2 (", fmt(100 * axes$inertie_discriminante[2]), " %)"))
graphics::abline(h = 0, v = 0, lty = 3, col = "grey80")
graphics::points(model$centroids[, 1], model$centroids[, 2], pch = 23, cex = 1.6,
                 bg = colors, col = "black")
graphics::legend("bottomleft", legend = c("Kirsch", "Mirabelle", "Poire"), col = colors, pch = 19,
                 bty = "n", cex = 0.8)
invisible(grDevices::dev.off())

# Mixed data: retain the missing-value and factor-block evidence.
customers <- ldapkg_example("customers")
Xc <- customers[, setdiff(names(customers), "churn"), drop = FALSE]
mixed <- suppressMessages(LDAClassifier$new(selection = "stepwise")$fit(Xc, customers$churn))
csv(mixed$var_importance, "importance_clients.csv")
csv(data.frame(observations_initiales = nrow(customers), observations_utilisees = mixed$n_obs,
                observations_omises = nrow(customers) - mixed$n_obs,
                variables_retenues = length(mixed$variables),
                colonnes_encodees = length(mixed$features)), "clients_resume.csv")
csv(mixed$selection_history, "clients_selection.csv")

# Direct checks against the course examples.
X1 <- data.frame(X1 = c(0, 2, 4, 6, 8, 5, 7, 9, 11, 13, 4),
                 X2 = c(3, 1, 6, 9, 7, 2, 0, 4, 8, 6, 0))
y1 <- factor(c(rep("g1", 5), rep("g2", 6)))
m1 <- LDAClassifier$new()$fit(X1, y1)
stopifnot(isTRUE(all.equal(round(unname(m1$coefficients), 6),
                           matrix(c(-0.129462, 0.608108, 1.507304, -0.972973), 2))))
csv(rbind(`(Constante)` = m1$intercept, m1$coefficients), "coefficients_data1.csv", row.names = TRUE)
coef1 <- rbind(`Constante` = m1$intercept, m1$coefficients)
coef_rows <- vapply(seq_len(nrow(coef1)), function(i) {
  paste0(rownames(coef1)[i], " & ", fmt(coef1[i, 1], 6), " & ", fmt(coef1[i, 2], 6), " \\\\")
}, character(1L))
write_tex(c("\\begin{tabular}{lrr}", "\\toprule", "Terme & $g_1$ & $g_2$ \\\\",
            "\\midrule", coef_rows, "\\bottomrule", "\\end{tabular}"), "coefficients_data1.tex")
breast <- ldapkg_example("breast_forward")
mb <- LDAClassifier$new(selection = "forward", alpha_enter = 0.001)$fit(
  breast[, setdiff(names(breast), "classe"), drop = FALSE], breast$classe)
stopifnot(identical(mb$variables, c("ucellsize", "bnuclei", "clump", "normnucl")))
csv(mb$selection_history, "historique_breast.csv")

# Small local benchmark: full fit including preparation, no variable selection.
# It is a machine-specific measurement, not a claim of optimal performance.
scenarios <- data.frame(n = c(1000L, 10000L, 50000L), p = c(10L, 10L, 20L))
bench <- do.call(rbind, lapply(seq_len(nrow(scenarios)), function(i) {
  n <- scenarios$n[i]
  p <- scenarios$p[i]
  set.seed(1000L + n + p)
  yy <- factor(rep_len(c("a", "b", "c"), n))
  xx <- matrix(stats::rnorm(n * p), n, p)
  xx[, 1:3] <- xx[, 1:3] + as.integer(yy)
  xx <- as.data.frame(xx)
  invisible(LDAClassifier$new()$fit(xx, yy)) # untimed warm-up
  times <- vapply(seq_len(3L), function(j) {
    invisible(gc())
    start <- Sys.time()
    invisible(LDAClassifier$new()$fit(xx, yy))
    as.numeric(difftime(Sys.time(), start, units = "secs"))
  }, numeric(1L))
  data.frame(n = n, p = p, K = 3L, repetitions = 3L,
             secondes_mediane = stats::median(times), secondes_min = min(times),
             secondes_max = max(times), R = as.character(getRversion()),
             plateforme = R.version$platform, horloge = "Sys.time; difftime (seconds)",
             graine = 1000L + n + p)
}))
csv(bench, "benchmark.csv")
bench_rows <- vapply(seq_len(nrow(bench)), function(i) {
  sprintf("%s & %d & %s & %s--%s \\\\", as.character(bench$n[i]),
          bench$p[i], fmt(bench$secondes_mediane[i], 3), fmt(bench$secondes_min[i], 3),
          fmt(bench$secondes_max[i], 3))
}, character(1L))
write_tex(c("\\begin{tabular}{rrrr}", "\\toprule",
            "$n$ & $p$ & M\u00e9diane (s) & Min--max (s) \\\\", "\\midrule",
            bench_rows, "\\bottomrule", "\\end{tabular}"), "benchmark.tex")
utils::capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
csv(data.frame(package_version = as.character(utils::packageVersion("ldapkg")),
                date_calcul = as.character(Sys.Date()), plis = 5L, graine_cv = 2026L,
                systeme = Sys.info()[["sysname"]], R = as.character(getRversion())), "protocole.csv")
print(comparison)
print(bench)
cat("Generated report tables and figures in:", out, "\n")
