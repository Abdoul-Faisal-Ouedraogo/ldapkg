test_that("chapter 1 DATA1 reproduces the book's classification functions", {
  X <- data.frame(X1 = c(0, 2, 4, 6, 8, 5, 7, 9, 11, 13, 4),
                  X2 = c(3, 1, 6, 9, 7, 2, 0, 4, 8, 6, 0))
  y <- factor(c(rep("g1", 5), rep("g2", 6)))
  n <- nrow(X)
  K <- nlevels(y)
  n_k <- table(y)
  mb_k <- as.matrix(stats::aggregate(X, list(y), mean)[, -1L])
  V_k <- lapply(levels(y), function(k) stats::cov(X[y == k, , drop = FALSE]))
  W <- Reduce("+", lapply(seq_len(K), function(k) (n_k[k] - 1) * V_k[[k]])) / (n - K)
  invW <- solve(W)
  coef_ <- t(mb_k %*% invW)
  intercept_ <- log(as.numeric(n_k) / n) - 0.5 * diag(mb_k %*% invW %*% t(mb_k))
  model <- LDAClassifier$new()$fit(X, y)
  expect_equal(unname(model$coefficients), unname(coef_), tolerance = 1e-10)
  expect_equal(unname(model$intercept), unname(intercept_), tolerance = 1e-10)
  expect_equal(round(unname(model$coefficients), 6),
               matrix(c(-0.129462, 0.608108, 1.507304, -0.972973), 2))
  expect_equal(round(unname(model$intercept), 6), c(-2.110615, -5.139339))
  scores_ <- sweep(as.matrix(X) %*% coef_, 2L, intercept_, "+")
  probs <- exp(scores_ - apply(scores_, 1L, max))
  probs <- probs / rowSums(probs)
  expect_equal(model$predict_proba(X), probs, tolerance = 1e-10, ignore_attr = TRUE)
})

test_that("the teacher's BREAST example keeps variables in entry order", {
  data <- ldapkg_example("breast_forward")
  X <- data[, setdiff(names(data), "classe"), drop = FALSE]
  model <- LDAClassifier$new(selection = "forward", alpha_enter = 0.001)$fit(X, data$classe)
  expect_identical(model$variables, c("ucellsize", "bnuclei", "clump", "normnucl"))
  expect_identical(model$selection_history$variable, model$variables)
  last <- subset(model$selection_trace, iteration == max(iteration) & phase == "enter")
  expect_true(all(last$p_value >= 0.001))
  expect_equal(last$p_value[last$variable == "ucellshape"], 0.003789728, tolerance = 1e-7)
})

test_that("empty forward and stepwise selections yield a usable prior-only classifier", {
  X <- iris[, 1:4]
  priors <- c(setosa = 0.2, versicolor = 0.3, virginica = 0.5)
  for (method in c("forward", "stepwise")) {
    model <- LDAClassifier$new(selection = method, alpha_enter = 1e-300,
                               priors = priors)$fit(X, iris$Species)
    expect_identical(model$variables, character(0))
    expect_identical(model$features, character(0))
    expect_equal(dim(model$coefficients), c(0L, 3L))
    expect_equal(dim(model$scores), c(150L, 0L))
    expect_equal(nrow(model$var_importance), 0L)
    newdata <- data.frame(row.names = seq_len(3))
    expect_equal(model$predict_proba(newdata),
                 matrix(rep(priors, each = 3), 3, dimnames = list(NULL, names(priors))))
    expect_identical(as.character(model$predict(newdata)), rep("virginica", 3))
    expect_equal(dim(model$transform(newdata)), c(3L, 0L))
    expect_equal(model$wilks, 1)
    expect_equal(sum(model$confusion), 150L)
    expect_output(model$print(), "Prior-only")
    expect_output(model$summary(), "SUMMARY")
    expect_length(model$describe_inputs(), 0L)
    path <- tempfile(fileext = ".rds")
    saveRDS(model, path)
    expect_identical(readRDS(path)$predict(newdata), model$predict(newdata))
  }
})

test_that("backward can remove the final uninformative variable", {
  X <- data.frame(x = rep(seq_len(10), 4))
  y <- factor(rep(c("a", "b"), each = 20))
  model <- LDAClassifier$new(selection = "backward", alpha_stay = 0.05)$fit(X, y)
  expect_identical(model$variables, character(0))
  expect_identical(model$selection_history$variable, "x")
  expect_equal(model$selection_history$p_value, 1)
  cv <- model$cv(X, y, folds = 5, seed = 1)
  expect_equal(cv$n, 40L)
  expect_equal(cv$coverage, 1)
})

test_that("plots remain available when no variable was selected", {
  model <- LDAClassifier$new(selection = "forward", alpha_enter = 1e-300)$fit(
    iris[, 1:4], iris$Species)
  grDevices::pdf(tempfile(fileext = ".pdf"))
  tryCatch({
    expect_identical(model$plot("axes"), model)
    expect_identical(model$plot("importance"), model)
    expect_identical(model$plot("confusion"), model)
  }, finally = grDevices::dev.off())
})
