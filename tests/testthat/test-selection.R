w <- ldapkg_example("wine")
Xw <- w[, setdiff(names(w), "cultivar")]
yw <- w$cultivar

test_that("the first forward step picks the variable with the smallest Wilks lambda", {
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)$fit(Xw, yw)
  uni <- vapply(Xw, function(v) sum((v - stats::ave(v, yw))^2) / sum((v - mean(v))^2), numeric(1))
  expect_equal(m$selection_history$variable[1], names(which.min(uni)))
  expect_true(length(m$variables) >= 1L && length(m$variables) <= ncol(Xw))
  expect_true(all(m$selection_history$p_value[m$selection_history$action == "enter"] < 0.01))
})

test_that("backward elimination stops when every remaining variable is significant", {
  m <- LDAClassifier$new(selection = "backward", alpha_stay = 0.05)$fit(Xw, yw)
  expect_true(all(m$var_importance$p_value <= 0.05 + 1e-12))
  expect_true(all(m$selection_history$action == "remove"))
})

test_that("stepwise selection runs and the final model only needs the selected variables", {
  m <- LDAClassifier$new(selection = "stepwise", alpha_enter = 0.05, alpha_stay = 0.10)$fit(Xw, yw)
  expect_true(length(m$variables) < ncol(Xw))
  expect_s3_class(m$predict(Xw[, m$variables, drop = FALSE]), "factor")
  # the reduced model equals an unselected model fitted on the same variables
  m0 <- LDAClassifier$new()$fit(Xw[, m$variables, drop = FALSE], yw)
  expect_equal(m$predict_proba(Xw), m0$predict_proba(Xw), tolerance = 1e-8, ignore_attr = TRUE)
})

test_that("selection treats categorical variables as blocks", {
  d <- ldapkg_example("customers")
  d <- d[stats::complete.cases(d), ]
  Xc <- d[, setdiff(names(d), "churn")]
  m <- LDAClassifier$new(selection = "stepwise")$fit(Xc, d$churn)
  expect_true(all(m$variables %in% names(Xc)))
  # each selected factor keeps all its dummy columns
  for (v in intersect(m$variables, c("region", "contract", "payment", "has_options"))) {
    nlev <- nlevels(Xc[[v]])
    expect_equal(sum(startsWith(m$features, paste0(v, "="))), nlev - 1L)
  }
})

test_that("forward honors an empty selection when no variable passes the threshold", {
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 1e-300)$fit(Xw, yw)
  expect_length(m$variables, 0L)
  expect_equal(nrow(m$selection_history), 0L)
  expect_true(all(m$selection_trace$action == "candidate"))
  expect_match(m$selection_stop_reason, "No candidate meets alpha_enter")
})

test_that("collinear data (breast cancer, 30 variables) can be fitted and selected", {
  bc <- ldapkg_example("breast_cancer")
  Xb <- bc[, setdiff(names(bc), "diagnosis")]
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)$fit(Xb, bc$diagnosis)
  expect_gt(m$accuracy, 0.9)
  expect_lt(length(m$variables), ncol(Xb))
})

test_that("stepwise repeats removal tests after deleting a variable", {
  # Removing x5 makes x7 non-significant. The old procedure returned early
  # with x7 still present (p = 0.13146, above alpha_stay = 0.1).
  set.seed(65)
  n <- 70L
  p <- 12L
  A <- matrix(rnorm(p * p), p, p)
  Z <- matrix(rnorm(n * p), n, p) %*% A
  colnames(Z) <- paste0("x", seq_len(p))
  y <- factor(ifelse(Z[, 1] + Z[, 2] + rnorm(n, sd = 4) > 0, "a", "b"))
  m <- LDAClassifier$new(selection = "stepwise", alpha_enter = 0.05,
                         alpha_stay = 0.1)$fit(as.data.frame(Z), y)
  expect_setequal(m$variables, c("x1", "x2"))
  expect_true(all(m$var_importance$p_value <= 0.1))
  removed <- m$selection_history$variable[m$selection_history$action == "remove"]
  expect_identical(removed, c("x5", "x7"))
})

test_that("selection trace distinguishes candidate and partial Wilks lambdas", {
  X <- as.matrix(iris[, 1:4])
  st <- ldapkg:::.suff_stats(X, iris$Species)
  st <- ldapkg:::.scale_stats(st, sqrt(diag(st$E)))
  sel <- ldapkg:::.select_variables(st$E, st$T, colnames(X), st$n, st$K,
                                   "forward", 0.01, 0.05)
  trace <- sel$trace
  expect_named(trace, c("iteration", "phase", "action", "variable",
                        "partial_wilks", "wilks", "F", "p_value", "elapsed"))
  expect_true(all(is.finite(trace$elapsed) & trace$elapsed >= 0))
  expect_true(all(diff(trace$elapsed) >= 0))
  expect_true(is.finite(sel$elapsed) && sel$elapsed >= max(trace$elapsed))
  expect_true(all(sel$history$elapsed >= 0))
  expect_true(all(diff(sel$history$elapsed) >= 0))
  expect_true(is.character(sel$stop_reason) && nzchar(sel$stop_reason))
  expect_equal(sum(trace$action == "enter"), nrow(sel$history))

  # At the first step the global and partial lambdas coincide.
  first <- trace[trace$iteration == 1L, ]
  expect_setequal(first$variable, colnames(X))
  expect_equal(first$wilks, first$partial_wilks, tolerance = 1e-10)
  # Later the displayed global lambda is that of the enlarged model,
  # whereas the partial lambda divides out the model already selected.
  entered <- sel$history$variable[1L]
  idx <- match(entered, colnames(X))
  current_lambda <- st$E[idx, idx] / st$T[idx, idx]
  second <- trace[trace$iteration == 2L, ]
  expect_gt(nrow(second), 0L)
  for (i in seq_len(nrow(second))) {
    S <- match(c(entered, second$variable[i]), colnames(X))
    expected <- det(st$E[S, S, drop = FALSE]) / det(st$T[S, S, drop = FALSE])
    expect_equal(second$wilks[i], unname(expected), tolerance = 1e-10)
    expect_equal(second$partial_wilks[i], unname(expected / current_lambda),
                 tolerance = 1e-10)
  }
})

test_that("backward trace reports the global lambda after each candidate removal", {
  st <- ldapkg:::.suff_stats(as.matrix(iris[, 1:4]), iris$Species)
  st <- ldapkg:::.scale_stats(st, sqrt(diag(st$E)))
  sel <- ldapkg:::.select_variables(st$E, st$T, colnames(st$E), st$n, st$K,
                                   "backward", 0.05, 0.05)
  first <- sel$trace[sel$trace$iteration == 1L, ]
  expect_true(all(first$phase == "remove"))
  expect_setequal(first$variable, colnames(st$E))
  for (i in seq_len(nrow(first))) {
    S <- which(colnames(st$E) != first$variable[i])
    expected <- det(st$E[S, S, drop = FALSE]) / det(st$T[S, S, drop = FALSE])
    expect_equal(first$wilks[i], unname(expected), tolerance = 1e-10)
  }
  expect_true(all(sel$history$elapsed >= 0))
  expect_true(is.finite(sel$elapsed) && sel$elapsed >= 0)
})

test_that("verbose selection reports candidates, actions and the stop reason", {
  st <- ldapkg:::.suff_stats(as.matrix(iris[, 1:4]), iris$Species)
  st <- ldapkg:::.scale_stats(st, sqrt(diag(st$E)))
  # Suppress the returned list when checking console output, as fit() does.
  quiet <- capture.output(invisible(ldapkg:::.select_variables(
    st$E, st$T, colnames(st$E), st$n, st$K, "forward", 0.01, 0.05)))
  expect_length(quiet, 0L)
  shown <- capture.output(invisible(ldapkg:::.select_variables(
    st$E, st$T, colnames(st$E), st$n, st$K, "forward", 0.01, 0.05,
    verbose = TRUE)))
  expect_match(paste(shown, collapse = "\n"), "Etape 1 - entree")
  expect_match(paste(shown, collapse = "\n"), "Lambda.*F.*p-value")
  expect_match(paste(shown, collapse = "\n"), "Variable introduite dans le modele")
  expect_match(paste(shown, collapse = "\n"), "Fin du processus")
  expect_match(paste(shown, collapse = "\n"), "Temps total")
})

test_that("stepwise warns if incompatible thresholds cause a repeated model", {
  st <- ldapkg:::.suff_stats(as.matrix(iris[, 1:4]), iris$Species)
  st <- ldapkg:::.scale_stats(st, sqrt(diag(st$E)))
  expect_warning(sel <- ldapkg:::.select_variables(
    st$E, st$T, colnames(st$E), st$n, st$K, "stepwise", 1, 1e-300),
    "Repeated model")
  expect_match(sel$stop_reason, "prevent cycling")
  expect_length(sel$selected, 0L)
  expect_true(all(sel$history$elapsed >= 0))
})

test_that("forward follows the teacher's iris sequence and returns entry order", {
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)$fit(
    iris[, 1:4], iris$Species)
  expect_identical(m$variables, c("Petal.Length", "Sepal.Width", "Petal.Width"))
  expect_identical(m$selection_history$variable, m$variables)
})

test_that("forward reproduces DATA 2 results from chapter 4", {
  d <- ldapkg_example("eaux_de_vie")
  X <- d[, setdiff(names(d), "TYPE"), drop = FALSE]
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)$fit(X, d$TYPE)
  expect_identical(m$variables, c("MEOH", "BU1", "MEPR"))
  expect_equal(m$selection_history$wilks,
               c(0.282628838672533, 0.192546939167529, 0.147786005256134),
               tolerance = 1e-10)
  expect_equal(m$selection_history$F,
               c(62.1861291122058, 11.2282521730405, 7.11760186693394),
               tolerance = 1e-8)
  rejected <- subset(m$selection_trace, iteration == 4L & variable == "ACAL")
  expect_equal(rejected$F, 3.687719, tolerance = 1e-6)
  expect_equal(rejected$p_value, 0.03270218, tolerance = 1e-7)
  expect_identical(rejected$action, "candidate")
})

test_that("backward reproduces DATA 2 removals from chapter 4", {
  d <- ldapkg_example("eaux_de_vie")
  X <- d[, setdiff(names(d), "TYPE"), drop = FALSE]
  m <- LDAClassifier$new(selection = "backward", alpha_stay = 0.01)$fit(X, d$TYPE)
  expect_identical(m$selection_history$variable, c("ISOP", "ACET", "ACAL"))
  expect_identical(m$variables, c("MEOH", "BU1", "BU2", "MEPR", "PRO1"))
  expect_equal(m$selection_history$wilks,
               c(0.07231005, 0.07982573, 0.08648809), tolerance = 1e-7)
  expect_equal(m$selection_history$p_value,
               c(0.1841962, 0.1193160, 0.1714373), tolerance = 1e-6)
  expect_equal(m$wilks, 0.08648809, tolerance = 1e-7)
})

test_that("backward can remove the final non-significant variable", {
  st <- ldapkg:::.suff_stats(as.matrix(iris[, 1:4]), iris$Species)
  st <- ldapkg:::.scale_stats(st, sqrt(diag(st$E)))
  sel <- ldapkg:::.select_variables(st$E, st$T, colnames(st$E), st$n, st$K,
                                   "backward", 0.05, 1e-300)
  expect_length(sel$selected, 0L)
  expect_equal(nrow(sel$history), 4L)
  expect_equal(tail(sel$history$wilks, 1L), 1)
  expect_match(sel$stop_reason, "All variables have been removed")
})

test_that("mixed-size candidate blocks are ranked by p-value rather than F", {
  # A two-column block can have a smaller F and a smaller p-value than a
  # scalar predictor, because their numerator degrees of freedom differ.
  E <- diag(3L)
  Tm <- diag(c(1 + 10 / 97, 1 + 16 / 192, 1 + 16 / 192))
  sel <- ldapkg:::.select_variables(E, Tm, c("numeric", "group", "group"),
                                   100L, 3L, "forward", 0.05, 0.05)
  first <- subset(sel$trace, iteration == 1L)
  scalar <- first[first$variable == "numeric", ]
  block <- first[first$variable == "group", ]
  expect_equal(scalar$F, 5, tolerance = 1e-10)
  expect_equal(block$F, 4, tolerance = 1e-10)
  expect_lt(block$p_value, scalar$p_value)
  expect_identical(sel$history$variable[1L], "group")
})

test_that("selection returns the null model when no finite entry test exists", {
  sel <- ldapkg:::.select_variables(diag(2L), 2 * diag(2L), c("g", "g"),
                                   4L, 3L, "forward", 0.05, 0.05)
  expect_length(sel$selected, 0L)
  expect_equal(nrow(sel$history), 0L)
  expect_true(all(is.na(sel$trace$p_value)))
  expect_match(sel$stop_reason, "No candidate has a finite entry test")
})
