d <- ldapkg_example("customers")
d <- d[stats::complete.cases(d), ]
Xc <- d[, setdiff(names(d), "churn")]

test_that("dummy coding gives the same model as MASS::lda on model.matrix", {
  skip_if_not_installed("MASS")
  m <- LDAClassifier$new()$fit(Xc, d$churn)
  Xd <- stats::model.matrix(~ ., data = Xc)[, -1, drop = FALSE]
  ref <- MASS::lda(Xd, grouping = d$churn)
  expect_equal(m$predict_proba(Xc), predict(ref, Xd)$posterior, tolerance = 1e-6, ignore_attr = TRUE)
})

test_that("categorical variables are tested as blocks", {
  m <- LDAClassifier$new()$fit(Xc, d$churn)
  vi <- m$var_importance
  expect_setequal(vi$variable, names(Xc))
  # contract has 3 levels -> 2 dummy columns, region 4 levels -> 3
  expect_equal(vi$n_columns[vi$variable == "contract"], 2)
  expect_equal(vi$n_columns[vi$variable == "region"], 3)
  expect_equal(vi$df1[vi$variable == "region"], 3 * (2 - 1))
  expect_true(all(vi$p_value >= 0 & vi$p_value <= 1))
})

test_that("character and logical columns are supported", {
  Xch <- Xc
  Xch$region <- as.character(Xch$region)
  Xch$flag <- Xch$age > 45
  m <- LDAClassifier$new()$fit(Xch, as.character(d$churn))
  expect_s3_class(m$predict(Xch), "factor")
  expect_equal(m$classes, c("No", "Yes"))
})

test_that("describe_inputs lists the variables needed for deployment", {
  m <- LDAClassifier$new()$fit(Xc, d$churn)
  info <- m$describe_inputs()
  nm <- vapply(info, function(s) s$name, character(1))
  expect_setequal(nm, names(Xc))
  tp <- vapply(info, function(s) s$type, character(1))
  expect_equal(unname(tp[nm == "region"]), "factor")
})

test_that("encoded names stay unique and preserve prediction with colliding inputs", {
  set.seed(11)
  yy <- factor(rep(c("A", "B"), each = 20))
  dat <- data.frame(z = rnorm(40) + 0.2 * (yy == "B"),
                    f = factor(c(rep("a", 18), rep("b", 2),
                                 rep("b", 18), rep("a", 2))))
  reference <- LDAClassifier$new()$fit(dat, yy)
  names(dat)[1L] <- "f=b"
  for (order in list(1:2, 2:1)) {
    dat_ordered <- dat[, order, drop = FALSE]
    model <- LDAClassifier$new()$fit(dat_ordered, yy)
    expect_equal(anyDuplicated(model$features), 0L)
    expect_equal(model$accuracy, mean(model$predict(dat_ordered) == yy))
    expect_equal(model$predict_proba(dat_ordered), reference$predict_proba(
      stats::setNames(dat, c("z", "f"))), tolerance = 1e-10)
    info <- model$describe_inputs()
    numeric_input <- Filter(function(s) s$type == "numeric", info)[[1L]]
    expect_true(is.finite(numeric_input$default))
  }
})

test_that("stored encoded names survive dropping the colliding original column", {
  dat <- data.frame(f = factor(rep(c("a", "b", "b", "a"), 10)))
  dat[["f=b"]] <- 1
  dat <- dat[, c("f=b", "f"), drop = FALSE]
  yy <- factor(rep(c("A", "A", "B", "B"), 10))
  expect_warning(model <- LDAClassifier$new()$fit(dat, yy), "Dropped")
  expect_identical(model$variables, "f")
  expect_identical(model$predict(dat[, "f", drop = FALSE]), model$predict(dat))
})
