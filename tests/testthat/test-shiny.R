# Exercise the actual server without launching a browser. Fixtures use the
# package's public data so these checks also run against a built package.
shiny_test_app <- function() {
  skip_if_not_installed("shiny")
  skip_if_not_installed("DT")
  path <- system.file("shiny", "ldaapp", "app.R", package = "ldapkg")
  if (!nzchar(path)) path <- test_path("..", "..", "inst", "shiny", "ldaapp", "app.R")
  env <- new.env(parent = globalenv())
  sys.source(path, envir = env)
  env
}

shiny_test_file <- function(data) {
  path <- tempfile(fileext = ".tsv")
  utils::write.table(data, path, sep = "\t", quote = FALSE, row.names = FALSE)
  list(datapath = path, name = "data.tsv")
}

shiny_test_inputs <- function(session, file, xvars, ivars = character(), selection = "none", cv_folds = 0) {
  session$setInputs(src = "file", file = file, sep = "\t", dec = ".",
                    target = "Species", xvars = xvars, ivars = ivars,
                    priors = "emp", selection = selection, alpha_enter = 0.05,
                    alpha_stay = 0.05, test_pct = 0, cv_folds = cv_folds, seed = 42)
}

test_that("illustrative choices take precedence over explanatory choices", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[1:4], "Sepal.Width")
    session$setInputs(run = 1)
    expect_identical(res()$ivars, "Sepal.Width")
    expect_false("Sepal.Width" %in% model()$variables)
    expect_equal(ill_data()$Sepal.Width, iris$Sepal.Width)
    expect_equal(model()$n_obs, 150L)
  })
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, "Sepal.Width", "Sepal.Width")
    session$setInputs(run = 1)
    expect_null(res())
  })
})

test_that("changing the input data clears fitted results and preserves the fit snapshot", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  changed <- iris
  changed$Sepal.Width <- -changed$Sepal.Width
  file_changed <- shiny_test_file(changed)
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[c(1, 3, 4)], "Sepal.Width")
    session$setInputs(run = 1)
    fitted <- res()
    expect_equal(fitted$illustrative_data$Sepal.Width, iris$Sepal.Width)
    session$setInputs(file = file_changed)
    expect_null(res())
    expect_null(one_result())
    expect_equal(fitted$illustrative_data$Sepal.Width, iris$Sepal.Width)
    session$setInputs(run = 2)
    expect_equal(ill_data()$Sepal.Width, -iris$Sepal.Width)
  })
})

test_that("individual predictions work and are cleared when the model is refitted", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[1:4])
    session$setInputs(run = 1)
    vals <- as.list(iris[1, 1:4])
    names(vals) <- paste0("ind_", seq_along(vals))
    do.call(session$setInputs, vals)
    session$setInputs(predict_one = 1)
    expect_identical(one_pred()$class, "setosa")
    expect_equal(sum(one_pred()$prob), 1, tolerance = 1e-12)
    session$setInputs(priors = "equal", run = 2)
    expect_null(one_result())
    session$setInputs(predict_one = 2)
    expect_identical(one_pred()$class, "setosa")
    session$setInputs(ind_1 = NULL, predict_one = 3)
    expect_null(one_result())
    session$setInputs(ind_1 = iris$Sepal.Length[1], predict_one = 4)
    expect_identical(one_pred()$class, "setosa")
  })
})

test_that("batch predictions distinguish successful and unclassifiable rows", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  newdata <- iris[1:3, 1:4]
  newdata$Sepal.Length[2] <- NA_real_
  newfile <- shiny_test_file(newdata)
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[1:4])
    session$setInputs(run = 1, newfile = newfile, sep_new = "\t", dec_new = ".")
    result <- batch_pred()$result
    expect_equal(nrow(result), 3L)
    expect_true(is.na(result$predicted_class[2]))
    expect_false(anyNA(result$predicted_class[c(1, 3)]))
    expect_match(output$batch_info, "2 individual(s) classified; 1 could not be classified", fixed = TRUE)
  })
})

test_that("selection trace, timing and cross-validation coverage are presented", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[1:4], selection = "forward", cv_folds = 5)
    session$setInputs(run = 1)
    expect_true(nrow(model()$selection_trace) > 0L)
    expect_true(is.finite(model()$selection_elapsed))
    expect_true(nzchar(model()$selection_stop_reason))
    expect_true(nzchar(output$selection_stop))
    expect_match(output$kpis$html, "Selection time", fixed = TRUE)
    expect_match(output$kpis$html, "CV coverage", fixed = TRUE)
    expect_match(output$cv_ui$html, "Classified: 150/150", fixed = TRUE)
    expect_equal(model()$cv_results$coverage, 1)
  })
})

test_that("a prior-only model has usable individual and batch deployment", {
  app <- shiny_test_app()
  file <- shiny_test_file(iris)
  newfile <- shiny_test_file(iris[1:3, 1:4])
  shiny::testServer(app$server, {
    shiny_test_inputs(session, file, names(iris)[c(1, 3, 4)], "Sepal.Width", selection = "forward")
    session$setInputs(alpha_enter = 1e-300, run = 1)
    expect_length(model()$variables, 0L)
    expect_equal(ncol(model()$axes), 0L)
    expect_match(output$kpis$html, "Prior probabilities only", fixed = TRUE)
    expect_match(output$indiv_ui$html, "Predictions use prior probabilities only", fixed = TRUE)
    expect_match(output$eig_tbl, "No discriminant axes", fixed = TRUE)
    expect_match(output$ill_msg$html, "No discriminant axes", fixed = TRUE)
    session$setInputs(predict_one = 1)
    expect_length(one_pred()$class, 1L)
    expect_equal(unname(one_pred()$prob), unname(model()$priors))
    session$setInputs(newfile = newfile, sep_new = "\t", dec_new = ".")
    batch <- batch_pred()$result
    expect_equal(nrow(batch), 3L)
    expect_false(anyNA(batch$predicted_class))
    probability_columns <- paste0("P(", model()$classes, ")")
    expect_equal(unname(as.matrix(batch[, probability_columns])),
                 unname(matrix(rep(round(model()$priors, 5), each = 3L), nrow = 3L)))
  })
})
