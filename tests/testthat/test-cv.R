test_that("cross-validation returns sensible, reproducible results", {
  X <- iris[, 1:4]; y <- iris$Species
  m <- LDAClassifier$new()$fit(X, y)
  r1 <- m$cv(X, y, folds = 5, seed = 1)
  r2 <- m$cv(X, y, folds = 5, seed = 1)
  expect_equal(r1$accuracy, r2$accuracy)
  expect_gt(r1$accuracy, 0.9)
  expect_equal(sum(r1$confusion), 150)
  expect_equal(m$cv_results$folds, 5L)
  expect_error(m$cv(X, y, folds = 1), "folds")
})

test_that("cross-validation re-runs variable selection inside each fold", {
  w <- ldapkg_example("wine")
  Xw <- w[, setdiff(names(w), "cultivar")]
  m <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)$fit(Xw, w$cultivar)
  r <- m$cv(Xw, w$cultivar, folds = 5, seed = 2)
  expect_gt(r$accuracy, 0.9)
  expect_equal(nrow(r$per_class), 3L)
})

test_that("CV reports abstentions and includes them in accuracy and class recall", {
  set.seed(1)
  yy <- factor(rep(c("A", "B"), each = 30))
  dat <- data.frame(x = rnorm(60) + as.integer(yy),
                    f = rep(c("a", "b"), 30))
  dat$f[1L] <- "rare"
  dat$f <- factor(dat$f)
  expect_warning(res <- LDAClassifier$new()$cv(dat, yy, folds = 5, seed = 1), "not seen")
  expect_equal(res$n, 60L)
  expect_equal(res$classified, 59L)
  expect_equal(res$n_unclassified, 1L)
  expect_equal(res$coverage, 59 / 60)
  expect_equal(sum(res$confusion), res$classified)
  expect_equal(res$accuracy, sum(res$predictions == yy, na.rm = TRUE) / 60)
  expect_equal(res$accuracy_classified,
               sum(res$predictions == yy, na.rm = TRUE) / 59)
  expect_equal(res$error_rate, 1 - res$accuracy)
  expect_equal(res$per_class$n, c(30L, 30L))
  expect_equal(res$per_class$recall, as.numeric(diag(res$confusion) / table(yy)))
  expect_equal(sum(res$unclassified_by_class), 1L)
  expect_length(res$fold_id, 60L)
})
