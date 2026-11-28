# ldapkg: predictive linear discriminant analysis in R

[![R-CMD-check](https://github.com/Abdoul-Faisal-Ouedraogo/ldapkg/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/Abdoul-Faisal-Ouedraogo/ldapkg/actions/workflows/R-CMD-check.yaml)

`ldapkg` implements linear discriminant analysis (LDA) through an **R6 class**
with `fit()`, `predict()` and `predict_proba()`. It includes interpretable
statistics, forward/backward/stepwise variable selection and a Shiny application.
The numerical model is implemented in this package; MASS is used for testing.

| Start here | Contents |
|---|---|
| **[English tutorial](tutorial/tutorial.md)** | Reproducible examples, actual outputs, all main methods and a Shiny walkthrough. |
| [Interactive app](#shiny-application) | Start Shiny and classify new individuals. |
| [Plan B archive](delivery/README.md) | Download an installable `.tar.gz` and install it locally. |
| [French report](report/report.pdf) | Formulas, six pseudo-codes, architecture, results and references. |
| [LaTeX source](report/report.tex) | Editable report; tables/figure are included under `report/`. |
| [Package help](man/LDAClassifier.Rd) | English API reference, also available as `?LDAClassifier` in R. |

## Install directly from GitHub

Requires R >= 4.0.0. Run in R or RStudio:

```r
install.packages("remotes")           # only once
remotes::install_github("Abdoul-Faisal-Ouedraogo/ldapkg", upgrade = "never")
library(ldapkg)
packageVersion("ldapkg")
```

The computational core requires only `R6` and standard R libraries. Install
the application dependencies separately if you want the interactive interface:

```r
install.packages(c("shiny", "DT"))
# Optional: Excel uploads and faster text-file imports, respectively.
install.packages(c("readxl", "data.table"))
```

### Plan B: install the supplied archive

Download **[delivery/ldapkg_0.2.0.tar.gz](delivery/ldapkg_0.2.0.tar.gz)**, or use the
copy supplied with the project. Select that archive in R:

```r
install.packages("R6")                # if not already installed
archive <- file.choose()
install.packages(archive, repos = NULL, type = "source")
library(ldapkg)
```

The archive contains the package source, English help, five example datasets
and the application. It does not bundle dependencies: `R6` must already be
available for a fully offline installation; Shiny also needs `shiny` and `DT`.
Use the `.tar.gz` above for this command, rather than GitHub's **Download ZIP**.

## Quick start: fit and inspect a model

```r
library(ldapkg)
data <- ldapkg_example("wine")
X <- data[, setdiff(names(data), "cultivar"), drop = FALSE]
y <- data$cultivar

model <- LDAClassifier$new()
model$fit(X, y)
model$print()                         # concise description
model$summary()                       # detailed results
model$predict(X[c(1, 70, 150), , drop = FALSE])
model$predict_proba(X[c(1, 70, 150), , drop = FALSE])
```

`X` is a data frame; `y` is a factor with at least two classes. Explanatory
columns may be numeric, logical, factors or characters. A factor is encoded
as dummy columns using the schema learned during `fit()`.

| Object / method | How to use it |
|---|---|
| `$coefficients`, `$intercept` | Reconstruct the linear classification functions in the original units. |
| `$priors`, `$class_counts`, `$means` | Inspect the class probabilities, counts and means. |
| `$wilks_test`, `$var_importance` | Examine separation, conditional contributions, block sizes and tolerance. |
| `$variables`, `$features`, `$dropped` | Distinguish original variables, encoded columns and columns excluded before selection. |
| `$axes`, `$eigenvalues`, `$canonical_cor` | Interpret canonical discriminant axes. |
| `$transform(X)`, `$plot()` | Project and visualise observations. |
| `$confusion`, `$accuracy`, `$class_metrics()` | Read training performance; these are resubstitution results. |
| `$cv(X, y, folds, seed)` | Evaluate on held-out folds, relearning selection inside every fold. |

The [tutorial](tutorial/tutorial.md) explains the dimensions and interpretation
of these outputs, including the distinction between training and validation.

## Variable selection, timing and validation

```r
selected <- LDAClassifier$new(
  selection = "forward", alpha_enter = 0.01, verbose = TRUE
)
system.time(selected$fit(X, y))        # total time for fit()
selected$selection_history            # accepted entries/removals
selected$selection_trace              # all evaluated candidates
selected$selection_elapsed            # selection time only, in seconds
selected$selection_stop_reason

cv <- selected$cv(X, y, folds = 5, seed = 2026)
cv$accuracy
cv$coverage
cv$n_unclassified
```

`selection` also accepts `"none"`, `"backward"` and `"stepwise"`.
`alpha_stay` controls removal; categorical variables are tested as blocks.
The `elapsed` columns in selection traces contain cumulative elapsed times.
No predictor is forced into the model: an empty selection predicts from priors.

The implementation follows Ricco Rakotomalala's teaching sequence: prepare
within/total matrices, evaluate candidates, choose a variable, update and
repeat. See the [course walkthrough](tutorial/cheminement_cours.R) and
[reference book](https://eric.univ-lyon2.fr/ricco/cours/cours/Pratique_Analyse_Discriminante_Lineaire.pdf),
chapters 1 and 4. Stepwise combines entry and repeated removal as described
on page 88; numerical protections and categorical-block tests are extensions.

Cross-validated `accuracy` uses all complete observations: an unclassified row
counts as incorrect. Read it together with `coverage` and
`accuracy_classified`. Selection may simplify the model without improving
prediction; the tutorial shows an example where the full model performs better.

## Shiny application

```r
library(ldapkg)
run_app()
```

The app runs locally in your browser. Stop it with **Stop** in RStudio or
**Esc**. It is distributed inside the package, so no separate download is needed.

1. Select an example dataset or upload CSV / TSV / TXT / XLS / XLSX data.
   Tab separators are supported; Excel needs `readxl` and reads the first sheet.
2. Choose the target, explanatory variables and illustrative variables.
   Illustrative variables describe the fitted axes and do not enter the model.
3. Set priors, selection thresholds, test size, cross-validation and the seed;
   click **Fit the model**.
4. Inspect classification coefficients, variable contributions, selection
   tables, axes and performance. Compare accuracy with coverage.
5. Open **Deploy** to enter one individual or upload a file of new individuals.
   Inspect predicted classes/probabilities and download the results.

A ready-to-upload file is provided at
[`tutorial/data/wine_new_individuals.tsv`](tutorial/data/wine_new_individuals.tsv).
Use it after fitting the app's default `wine` example. The
[English tutorial](tutorial/tutorial.md#9-the-shiny-application) gives the complete
walkthrough with expected results.

## Included example datasets

```r
ldapkg_example()                       # dataset names
ldapkg_example("wine")                 # data frame, with factor target
ldapkg_example("wine", path = TRUE)    # TSV path for the Shiny uploader
```

| Name | Rows | Explanatory variables | Target | Provenance |
|---|---:|---:|---|---|
| `wine` | 178 | 13 | `cultivar` | UCI Wine, via scikit-learn |
| `breast_cancer` | 569 | 30 | `diagnosis` | UCI Wisconsin Diagnostic, via scikit-learn |
| `customers` | 1500 | 8 | `churn` | Synthetic mixed data; 15 missing income values |
| `eaux_de_vie` | 52 | 8 | `TYPE` | DATA 2 / TRAIN from the course book |
| `breast_forward` | 400 | 9 | `classe` | BREAST from the instructor's forward example |

The two breast datasets are different. The original course values and class
labels are retained. See `?ldapkg_example` and [`data-raw/`](data-raw/) for provenance.

## Numerical behaviour and limits

The core uses grouped sufficient statistics, `crossprod()`, Cholesky
factorisations and internal scaling. It avoids fitting a separate LDA for each
selection candidate. It still stores a dense encoded matrix: memory grows with
rows and encoded columns; selection and cross-validation add computation.

Missing training rows are omitted by default (or rejected with
`na_action = "fail"`). Constant/collinear columns are reported and removed;
training fails clearly if no usable predictor remains before selection.
Unseen factor levels or invalid prediction rows produce warnings and `NA`
outputs while preserving row order. Missing required columns cause an explicit
error. This does not implement imputation, covariance regularisation,
parallelisation, ROC analysis or probability calibration.

## Source layout and reproducibility

```text
R/                    R6 class, numerical core, encoding, selection and S3 methods
man/                  English R help pages, generated from roxygen comments
inst/extdata/         five packaged example datasets
inst/shiny/ldaapp/    complete Shiny application
tests/testthat/       numerical, selection, prediction and Shiny server checks
tutorial/             English Rmd, rendered Markdown/HTML, figures and upload example
report/               French PDF, LaTeX source and reproducible numerical results
data-raw/             example-data provenance and preparation
delivery/             installable source archive (Plan B)
tools/                delivery build script
.github/workflows/    package checks and online-install/tutorial verification
```

To work from the downloaded sources, open `ldapkg.Rproj` in RStudio:

```r
install.packages(c("pkgload", "testthat", "MASS", "knitr", "rmarkdown"))
pkgload::load_all(".")
testthat::test_local(".")
source("tutorial/render_tutorial.R")   # uses the installed package
# In a terminal, to use local sources and rebuild the tutorial:
# Rscript tutorial/render_tutorial.R --source
# Rscript tools/build_delivery.R
```

RStudio supplies Pandoc for the tutorial. CI checks release R on Linux,
Windows and macOS and separately installs the exact GitHub commit, checks
the Plan B archive and renders the English tutorial. Inspect the
[Actions logs](https://github.com/Abdoul-Faisal-Ouedraogo/ldapkg/actions)
for the actual status of each run.

The [French report](report/report.pdf) contains the numerical comparisons,
timing protocol, limitations and precise bibliography. Its source bundle
[`report/rapport_sources.zip`](report/rapport_sources.zip) can be compiled independently.

## License

MIT for the package code; see [LICENSE](LICENSE). Example-data sources and
teaching references are credited in the help pages and tutorial.
