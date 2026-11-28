ldapkg tutorial: predictive linear discriminant analysis
================

- [Installation and reproducibility](#installation-and-reproducibility)
- [1. Fitting a model with `$fit()`](#1-fitting-a-model-with-fit)
- [2. Reading the outputs](#2-reading-the-outputs)
  - [Classification functions](#classification-functions)
  - [Global quality: Wilks’ lambda](#global-quality-wilks-lambda)
  - [Contribution of each variable](#contribution-of-each-variable)
  - [Discriminant axes, confusion matrix,
    metrics](#discriminant-axes-confusion-matrix-metrics)
  - [Detailed report](#detailed-report)
- [3. Predicting with `$predict()` and
  `$predict_proba()`](#3-predicting-with-predict-and-predict_proba)
- [4. Cross-validation](#4-cross-validation)
- [5. Categorical predictors](#5-categorical-predictors)
- [6. Variable selection](#6-variable-selection)
  - [Reproduce the instructor’s forward
    example](#reproduce-the-instructors-forward-example)
  - [Compare all three selection
    strategies](#compare-all-three-selection-strategies)
- [7. Plots](#7-plots)
- [8. Robustness](#8-robustness)
- [9. The Shiny application](#9-the-shiny-application)
  - [Fit and inspect a model in the
    browser](#fit-and-inspect-a-model-in-the-browser)
  - [Classify one individual](#classify-one-individual)
  - [Classify a file and download the
    predictions](#classify-a-file-and-download-the-predictions)
- [10. References and reproducible
  session](#10-references-and-reproducible-session)

This tutorial demonstrates the complete workflow of `ldapkg`: fit a
linear discriminant model, interpret its outputs, select variables,
assess predictive performance, and deploy the result from R or the
included Shiny application. All evaluated examples use datasets
distributed inside the package; no data download is required.
Installation and the interactive application are shown in unevaluated
chunks so that rebuilding this document never starts a server.

# Installation and reproducibility

Use R 4.0 or later. Install the package from the project repository (the
repository must be available to your GitHub account):

``` r
install.packages("remotes")
remotes::install_github("Abdoul-Faisal-Ouedraogo/ldapkg", dependencies = NA)
```

`dependencies = NA` installs the required dependencies without
installing all development and application tools. The computational core
needs only R6 and R’s standard libraries. Install Shiny dependencies
separately when using the application:

``` r
install.packages(c("shiny", "DT"))
# Optional: Excel import and faster delimited-file import.
install.packages(c("readxl", "data.table"))
```

**Fallback installation.** An installable source archive is supplied
under [`delivery/ldapkg_0.2.0.tar.gz`](../delivery/ldapkg_0.2.0.tar.gz).
From the project root, install that local file as follows. R6 must
already be installed if you are completely offline.

``` r
install.packages("R6")  # once, while an internet connection is available
install.packages("delivery/ldapkg_0.2.0.tar.gz", repos = NULL, type = "source")
```

If GitHub is accessible but the `remotes` installation fails, download
the prepared archive directly and then install it. If no network is
available, use the local copy from the delivered project instead. Adapt
the local path when installing a file downloaded elsewhere.

``` r
archive_file <- file.path(tempdir(), "ldapkg_0.2.0.tar.gz")
download.file(
  "https://github.com/Abdoul-Faisal-Ouedraogo/ldapkg/raw/refs/heads/main/delivery/ldapkg_0.2.0.tar.gz",
  destfile = archive_file, mode = "wb"
)
install.packages(archive_file, repos = NULL, type = "source")
```

The package contains no C/C++ code. Installation from its source archive
does not require a compiler. Get English reference documentation with
`help(package = "ldapkg")`, `?LDAClassifier`, `?ldapkg_example`, and
`?run_app`.

``` r
# From the project root, after installing ldapkg:
install.packages(c("knitr", "rmarkdown"))
source("tutorial/render_tutorial.R")
# Command-line alternative: Rscript tutorial/render_tutorial.R
```

Rendering also requires Pandoc (included in RStudio). The rendered
Markdown contains the actual output of the evaluated chunks. Execution
times can vary by machine; all random splits below specify their seed.

``` r
library(ldapkg)
packageVersion("ldapkg")
#> [1] '0.2.0'
ldapkg_example()          # datasets available in the package
#> [1] "breast_cancer"  "breast_forward" "customers"      "eaux_de_vie"   
#> [5] "wine"
```

| Dataset | Rows | Predictors | Target | Purpose |
|:---|---:|---:|:---|:---|
| `wine` | 178 | 13 numeric | `cultivar` (3 classes) | Main fit, prediction, and Shiny example |
| `breast_cancer` | 569 | 30 numeric | `diagnosis` (2 classes) | Correlated measurements |
| `customers` | 1500 | 4 numeric + 4 categorical | `churn` (2 classes) | Factor blocks and missing values |
| `eaux_de_vie` | 52 | 8 numeric | `TYPE` (3 classes) | Instructor’s DATA 2 example |
| `breast_forward` | 400 | 9 numeric | `classe` (2 classes) | Instructor’s forward-selection example |

The last dataset preserves the original label `begnin`. It is different
from the 569-row Wisconsin Diagnostic `breast_cancer` dataset. Use
`ldapkg_example("wine", path = TRUE)` to locate the installed
tab-delimited file, for example when testing Shiny’s upload control.

# 1. Fitting a model with `$fit()`

The `wine` data contain 13 chemical measurements for 178 wines of 3
cultivars.

``` r
wine <- ldapkg_example("wine")
X <- wine[, setdiff(names(wine), "cultivar"), drop = FALSE]
y <- wine$cultivar                              # factor with the classes
table(y)
#> y
#> cultivar_1 cultivar_2 cultivar_3 
#>         59         71         48
stopifnot(is.data.frame(X), is.factor(y), nrow(X) == length(y))
```

The workflow follows scikit-learn: create the object, then call
`$fit(X, y)`.

``` r
model <- LDAClassifier$new()
model$fit(X, y)
model$print()
#> <LDAClassifier> Linear Discriminant Analysis
#>   Observations : 178 | Classes : 3 (cultivar_1, cultivar_2, cultivar_3)
#>   Predictors   : 13 variable(s), 13 encoded column(s)
#>   Priors       : cultivar_1=0.331  cultivar_2=0.399  cultivar_3=0.270
#>   Wilks' lambda: 0.01934 (Rao F = 77.62 on 26 and 326 df, p <1e-16)
#>   Resubstitution accuracy: 1.0000
```

The constructor accepts the priors (`NULL` = class frequencies,
`"equal"`, or a positive named vector), the variable `selection` method
and its thresholds (`alpha_enter`, `alpha_stay`), `na_action = "omit"`
or `"fail"`, and `verbose = TRUE` for selection tables; see
`?LDAClassifier`. `fit()` modifies the R6 object and returns it
invisibly. At least two classes and more complete observations than
classes are required.

# 2. Reading the outputs

## Classification functions

`$coefficients` has one column per class and `$intercept` holds the
constants. The score of class *k* for an observation *x* is
`sum(coefficients[, k] * x) + intercept[k]`; the observation is assigned
to the class with the highest score.

This direct expression is for the numeric or already encoded predictors.
Categorical inputs must use the encoding learned by the model; use
`predict()` instead of manually multiplying the original factor columns.
The prediction method also uses centered calculations for numerical
stability.

``` r
round(model$coefficients[1:5, ], 4)
#>                   cultivar_1 cultivar_2 cultivar_3
#> alcohol              57.3514    52.3725    54.1272
#> malic_acid            0.8535     0.1342     2.0991
#> ash                  39.0314    28.0288    35.9057
#> alcalinity_of_ash    -0.6621     0.4649     0.5537
#> magnesium             0.5015     0.4962     0.4848
round(model$intercept, 3)
#> cultivar_1 cultivar_2 cultivar_3 
#>   -523.443   -427.199   -453.783
```

## Global quality: Wilks’ lambda

`$wilks_test` contains Wilks’ lambda and Rao’s F approximation of the
test of equality of the class means. A smaller lambda indicates stronger
separation in the training sample; lambda 1 corresponds to no
between-class separation. This statistic is not a measure of predictive
accuracy on new observations.

``` r
model$wilks_test
#>         wilks             F           df1           df2       p_value 
#>  1.934091e-02  7.761987e+01  2.600000e+01  3.260000e+02 4.377637e-123
```

## Contribution of each variable

`$var_importance` gives, for each variable, its *partial* Wilks’ lambda
(given all the other variables), the corresponding F statistic and
p-value, and the tolerance (1 minus the squared multiple correlation
with the other columns, within classes). For a factor block, the
reported tolerance is the minimum of its columns’ tolerances. Values
close to zero indicate possible redundancy. These contributions are
conditional on the other variables, not causal effects.

``` r
model$var_importance[order(-model$var_importance$F), ]
#>                variable n_columns partial_wilks           F df1 df2
#> 13              proline         1     0.6828424 37.85403344   2 163
#> 7            flavanoids         1     0.7221068 31.36418799   2 163
#> 10      color_intensity         1     0.7711874 24.18118468   2 163
#> 1               alcohol         1     0.8295453 16.74658934   2 163
#> 4     alcalinity_of_ash         1     0.8363482 15.94744622   2 163
#> 12          od280_od315         1     0.8599532 13.27259612   2 163
#> 3                   ash         1     0.8631242 12.92441440   2 163
#> 2            malic_acid         1     0.9294150  6.18956350   2 163
#> 11                  hue         1     0.9516711  4.13882641   2 163
#> 8  nonflavanoid_phenols         1     0.9650174  2.95443680   2 163
#> 6         total_phenols         1     0.9694372  2.56939354   2 163
#> 9       proanthocyanins         1     0.9847871  1.25900847   2 163
#> 5             magnesium         1     0.9993618  0.05204956   2 163
#>         p_value tolerance
#> 13 3.141387e-14 0.8164158
#> 7  2.992388e-12 0.3773628
#> 10 6.361137e-10 0.6062406
#> 1  2.429239e-07 0.8576555
#> 4  4.726639e-07 0.5263082
#> 12 4.567712e-06 0.7203876
#> 3  6.165590e-06 0.4550309
#> 2  2.565019e-03 0.7978909
#> 11 1.764747e-02 0.8048833
#> 8  5.490524e-02 0.7064989
#> 6  7.968106e-02 0.4632422
#> 9  2.866816e-01 0.6708984
#> 5  9.492976e-01 0.8049651
```

## Discriminant axes, confusion matrix, metrics

``` r
data.frame(axis = colnames(model$axes), eigenvalue = model$eigenvalues,
           canonical_cor = model$canonical_cor)
#>   axis eigenvalue canonical_cor
#> 1  LD1   9.081739     0.9491105
#> 2  LD2   4.128469     0.8972235
model$confusion
#>             Predicted
#> Observed     cultivar_1 cultivar_2 cultivar_3
#>   cultivar_1         59          0          0
#>   cultivar_2          0         71          0
#>   cultivar_3          0          0         48
model$accuracy
#> [1] 1
model$class_metrics()
#>        class  n recall precision f1
#> 1 cultivar_1 59      1         1  1
#> 2 cultivar_2 71      1         1  1
#> 3 cultivar_3 48      1         1  1
head(model$transform(X), 3)
#>           LD1      LD2
#> [1,] 4.700244 1.979138
#> [2,] 4.301958 1.170413
#> [3,] 3.420720 1.429101
```

`axes` contains projection coefficients, `scores` contains the centered
training projections, and `centroids` contains the projected class
means. The ratio `eigenvalues / sum(eigenvalues)` measures the share of
*discriminant* inertia, not the share of total predictor variance. The
confusion matrix uses observed classes in rows and predicted classes in
columns. `accuracy` here is a training/resubstitution accuracy.

| Property | Shape / meaning |
|:---|:---|
| `coefficients`, `intercept` | `p x K` coefficients and `K` class constants |
| `classes`, `priors`, `class_counts` | Class order, probabilities, and training counts |
| `variables`, `features` | Original retained variables; retained encoded columns |
| `n_obs`, `rows_used`, `dropped` | Used observations, original row indices, discarded columns |
| `wilks_test`, `var_importance` | Global test and conditional variable/block tests |
| `axes`, `scores`, `centroids` | `p x r`, `n x r`, and `K x r` canonical coordinates |
| `selection_history`, `selection_trace` | Accepted actions; all candidate evaluations |
| `cv_results` | Cross-validated predictions, metrics, and coverage |

Here `n` counts used training rows, `K` counts classes, `p` counts
retained encoded columns, and `r` is at most `min(p, K - 1)`. An
original factor can contribute several encoded columns.

## Detailed report

``` r
summary(model)
#> LINEAR DISCRIMINANT ANALYSIS - SUMMARY
#> Observations: 178 | Classes: 3 | Variables: 13 (13 encoded columns)
#> 
#> Classes
#> -------
#>       class count  prior
#>  cultivar_1    59 0.3315
#>  cultivar_2    71 0.3989
#>  cultivar_3    48 0.2697
#> 
#> Global test of class separation (Wilks' lambda, Rao's F)
#> --------------------------------------------------------
#> Lambda = 0.01934 | F(26, 326) = 77.62 | p-value <1e-16
#> 
#> Classification functions (score_k = intercept_k + sum_j coef_jk * x_j)
#> ----------------------------------------------------------------------
#>                      cultivar_1 cultivar_2 cultivar_3
#> alcohol                 57.3514    52.3725    54.1272
#> malic_acid               0.8535     0.1342     2.0991
#> ash                     39.0314    28.0288    35.9057
#> alcalinity_of_ash       -0.6621     0.4649     0.5537
#> magnesium                0.5015     0.4962     0.4848
#> total_phenols           -3.2608    -1.0607     1.5310
#> flavanoids               3.5787     0.0746    -9.2350
#> nonflavanoid_phenols    39.6262    41.4179    28.2230
#> proanthocyanins          1.2430     2.9701     2.3167
#> color_intensity         -3.9880    -3.8556    -1.2660
#> hue                     27.5995    31.1766    21.4341
#> od280_od315             22.5273    18.4447    13.5536
#> proline                  0.0207    -0.0002    -0.0005
#> (Constant)            -523.4431  -427.1993  -453.7831
#> 
#> Variable importance (partial Wilks' lambda given the other variables)
#> ---------------------------------------------------------------------
#>              variable n_columns partial_wilks        F df1 df2  p_value
#>               alcohol         1        0.8295 16.74659   2 163 2.43e-07
#>            malic_acid         1        0.9294  6.18956   2 163  0.00257
#>                   ash         1        0.8631 12.92441   2 163 6.17e-06
#>     alcalinity_of_ash         1        0.8363 15.94745   2 163 4.73e-07
#>             magnesium         1        0.9994  0.05205   2 163  0.94930
#>         total_phenols         1        0.9694  2.56939   2 163  0.07968
#>            flavanoids         1        0.7221 31.36419   2 163 2.99e-12
#>  nonflavanoid_phenols         1        0.9650  2.95444   2 163  0.05491
#>       proanthocyanins         1        0.9848  1.25901   2 163  0.28668
#>       color_intensity         1        0.7712 24.18118   2 163 6.36e-10
#>                   hue         1        0.9517  4.13883   2 163  0.01765
#>           od280_od315         1        0.8600 13.27260   2 163 4.57e-06
#>               proline         1        0.6828 37.85403   2 163 3.14e-14
#>  tolerance
#>     0.8577
#>     0.7979
#>     0.4550
#>     0.5263
#>     0.8050
#>     0.4632
#>     0.3774
#>     0.7065
#>     0.6709
#>     0.6062
#>     0.8049
#>     0.7204
#>     0.8164
#> 
#> Canonical discriminant axes
#> ---------------------------
#>  axis eigenvalue pct_variance cum_pct canonical_cor
#>   LD1      9.082        68.75   68.75        0.9491
#>   LD2      4.128        31.25  100.00        0.8972
#> 
#> Resubstitution confusion matrix (observed in rows)
#> --------------------------------------------------
#>             Predicted
#> Observed     cultivar_1 cultivar_2 cultivar_3
#>   cultivar_1         59          0          0
#>   cultivar_2          0         71          0
#>   cultivar_3          0          0         48
#> Accuracy: 1.0000 | Error rate: 0.0000
#>       class  n recall precision f1
#>  cultivar_1 59      1         1  1
#>  cultivar_2 71      1         1  1
#>  cultivar_3 48      1         1  1
```

`model$summary()` is the equivalent R6 call. Its returned `coefficients`
table includes the intercept row; its `axes` table describes the axes,
whereas the property `model$axes` stores the projection coefficients
themselves.

# 3. Predicting with `$predict()` and `$predict_proba()`

New data must contain the explanatory variables used by the model (the
order of the columns and additional columns are irrelevant).

``` r
new_wines <- X[c(1, 70, 150), , drop = FALSE]
model$predict(new_wines)
#> [1] cultivar_1 cultivar_2 cultivar_3
#> Levels: cultivar_1 cultivar_2 cultivar_3
probabilities <- model$predict_proba(new_wines)
round(probabilities, 4)
#>      cultivar_1 cultivar_2 cultivar_3
#> [1,]          1          0          0
#> [2,]          0          1          0
#> [3,]          0          0          1
predict(model, new_wines)        # S3 interface
#> [1] cultivar_1 cultivar_2 cultivar_3
#> Levels: cultivar_1 cultivar_2 cultivar_3
stopifnot(nrow(probabilities) == 3L,
          max(abs(rowSums(probabilities) - 1)) < 1e-12)
```

Rows with missing values, or with a factor level unseen during training,
are kept in their original positions with `NA` outputs (and a warning
for an unseen level). Missing required columns instead produce an
explicit error. The three wines below are existing training rows used
only to demonstrate the API; their predictions do not constitute an
independent test set.

``` r
bad <- new_wines
bad[2, "alcohol"] <- NA
model$predict(bad)
#> [1] cultivar_1 <NA>       cultivar_3
#> Levels: cultivar_1 cultivar_2 cultivar_3
stopifnot(is.na(model$predict(bad)[2L]))
```

# 4. Cross-validation

The resubstitution accuracy is optimistic. `$cv()` runs a stratified
k-fold cross-validation, refitting the whole procedure (including
variable selection) in each fold.

``` r
cv <- model$cv(X, y, folds = 10, seed = 123)
cv$accuracy
#> [1] 0.9775281
cv$confusion
#>             Predicted
#> Observed     cultivar_1 cultivar_2 cultivar_3
#>   cultivar_1         59          0          0
#>   cultivar_2          1         68          2
#>   cultivar_3          0          1         47
cv$coverage
#> [1] 1
cv$n_unclassified
#> [1] 0
stopifnot(cv$n == 178L, cv$coverage == 1,
          sum(cv$confusion) == cv$classified)
```

`accuracy` uses all complete observations, counting unavailable
predictions as incorrect. `coverage` is the proportion with a
prediction; `accuracy_classified` is the conditional accuracy among
those rows. `n` is the total number evaluated, and `classified` is the
number represented in the square confusion matrix. Rows initially
incomplete in the required training inputs are omitted before
cross-validation. The number of folds is capped at the smallest class
count; each class must have at least two observations. Validation also
learns the encoding from each training fold, so an unseen category in a
held-out fold can produce an unclassified observation.

# 5. Categorical predictors

Factor and character columns are dummy-coded automatically (L - 1
columns, the first level being the reference). The `customers` data are
synthetic and mix numeric and categorical predictors, with a few missing
values (the incomplete rows are removed with a message).

``` r
cust <- ldapkg_example("customers")
str(cust)
#> 'data.frame':    1500 obs. of  9 variables:
#>  $ age            : num  35 48 20 63 53 41 41 49 42 42 ...
#>  $ income         : num  32900 56000 39400 46800 21300 43000 59400 56400 19400 52600 ...
#>  $ tenure_months  : num  65 51 64 43 52 41 15 29 17 67 ...
#>  $ monthly_charges: num  41.1 44.5 42.5 56.4 40.7 ...
#>  $ region         : Factor w/ 4 levels "East","North",..: 1 2 1 4 4 2 2 2 3 2 ...
#>  $ contract       : Factor w/ 3 levels "Annual","Monthly",..: 3 2 2 2 2 1 2 2 3 2 ...
#>  $ payment        : Factor w/ 3 levels "Card","Cash",..: 1 1 1 3 3 2 3 2 2 3 ...
#>  $ has_options    : Factor w/ 2 levels "No","Yes": 1 1 1 2 1 1 2 2 1 1 ...
#>  $ churn          : Factor w/ 2 levels "No","Yes": 1 1 1 1 1 1 1 1 1 1 ...
Xc <- cust[, setdiff(names(cust), "churn"), drop = FALSE]
m_cat <- LDAClassifier$new()
m_cat$fit(Xc, cust$churn)
#> 15 observation(s) with missing values removed.
m_cat$features             # encoded columns
#>  [1] "age"              "income"           "tenure_months"    "monthly_charges" 
#>  [5] "region=North"     "region=South"     "region=West"      "contract=Monthly"
#>  [9] "contract=TwoYear" "payment=Cash"     "payment=Transfer" "has_options=Yes"
m_cat$var_importance       # categorical variables are tested as blocks
#>          variable n_columns partial_wilks            F df1  df2      p_value
#> 1             age         1     0.9990214  1.441874777   1 1472 2.300294e-01
#> 2          income         1     0.9999978  0.003197871   1 1472 9.549116e-01
#> 3   tenure_months         1     0.9640359 54.914144332   1 1472 2.113484e-13
#> 4 monthly_charges         1     0.9989800  1.502963079   1 1472 2.204121e-01
#> 5          region         3     0.9994479  0.271065762   3 1472 8.462955e-01
#> 6        contract         2     0.9429705 44.512215560   2 1472 1.700626e-19
#> 7         payment         2     0.9903751  7.152781769   2 1472 8.101847e-04
#> 8     has_options         1     0.9999956  0.006412325   1 1472 9.361869e-01
#>   tolerance
#> 1 0.9340274
#> 2 0.9932005
#> 3 0.9917037
#> 4 0.2929525
#> 5 0.6420076
#> 6 0.7349865
#> 7 0.8825896
#> 8 0.3003155
c(initial = nrow(cust), used = m_cat$n_obs,
  omitted = nrow(cust) - m_cat$n_obs)
#> initial    used omitted 
#>    1500    1485      15
stopifnot(m_cat$n_obs == 1485L)
```

Here `L` is the number of levels, and the first level is the reference.
Notice the degrees of freedom (`df1`) of `region` (3 dummy columns)
versus a numeric variable (1 column). With `na_action = "fail"`, fitting
these incomplete data would stop with a clear error instead of omitting
rows.

# 6. Variable selection

`selection` can be `"forward"`, `"backward"` or `"stepwise"`. A
categorical variable enters or leaves the model as a whole.

``` r
m_sel <- LDAClassifier$new(selection = "stepwise", alpha_enter = 0.05, alpha_stay = 0.10)
m_sel$fit(Xc, cust$churn)
#> 15 observation(s) with missing values removed.
m_sel$variables
#> [1] "contract"        "tenure_months"   "payment"         "monthly_charges"
m_sel$selection_history
#>   step action        variable         F      p_value     wilks elapsed
#> 1    1  enter        contract 46.071567 3.879292e-20 0.9414646    0.00
#> 2    2  enter   tenure_months 56.638727 9.047288e-14 0.9067858    0.03
#> 3    3  enter         payment  7.596823 5.218826e-04 0.8975652    0.05
#> 4    4  enter monthly_charges  5.040173 2.491338e-02 0.8945148    0.05
head(m_sel$selection_trace, 8)
#>   iteration phase    action        variable partial_wilks     wilks          F
#> 1         1 enter     enter        contract     0.9414646 0.9414646 46.0715667
#> 2         1 enter candidate   tenure_months     0.9620497 0.9620497 58.5004792
#> 3         1 enter candidate         payment     0.9891078 0.9891078  8.1600054
#> 4         1 enter candidate monthly_charges     0.9963737 0.9963737  5.3973247
#> 5         1 enter candidate     has_options     0.9973533 0.9973533  3.9354782
#> 6         1 enter candidate             age     0.9991791 0.9991791  1.2184454
#> 7         1 enter candidate          income     0.9998380 0.9998380  0.2403258
#> 8         1 enter candidate          region     0.9991900 0.9991900  0.4001894
#>        p_value elapsed
#> 1 3.879292e-20       0
#> 2 3.634991e-14       0
#> 3 2.988996e-04       0
#> 4 2.030231e-02       0
#> 5 4.746182e-02       0
#> 6 2.698450e-01       0
#> 7 6.240434e-01       0
#> 8 7.528876e-01       0
m_sel$selection_elapsed
#> [1] 0.05
m_sel$selection_stop_reason
#> [1] "No candidate meets alpha_enter."
```

With `verbose = TRUE`, each candidate table and the chosen entry/removal
are printed during selection, followed by its stopping reason and total
elapsed seconds. Both `elapsed` columns record **cumulative** seconds
since selection started, not the duration of each individual step.
`selection_elapsed` excludes data encoding and final model estimation.
To time the entire fit, use `system.time(m_sel$fit(Xc, cust$churn))`.
Stepwise removal tests are recomputed after each deletion until the stay
criterion is met. Following the course’s null-model rule, no predictor
is forced into the model. If selection retains none, predictions equal
the class priors, and there is no discriminant axis. Forward/stepwise
`$variables` follows entry order.

The scalar entry/removal formulas and the readable loops in
`R/selection.R` follow chapter 4 of Ricco Rakotomalala’s *Pratique de
l’Analyse Discriminante Lineaire* and the instructor’s `forward_lda.r`.
Categorical blocks are compared by p-value because their degrees of
freedom may differ (book p. 103).

Prediction then only needs the selected variables:

``` r
head(m_sel$predict(Xc[, m_sel$variables, drop = FALSE]))
#> [1] No No No No No No
#> Levels: No Yes
```

## Reproduce the instructor’s forward example

The `eaux_de_vie` example follows the chapter 4 calculation on DATA 2.
With a 1% entry threshold, the selected variables are `MEOH`, `BU1`,
`MEPR` in this order. `verbose = TRUE` displays each candidate table;
the console messages retain the course’s French step labels.

``` r
spirits <- ldapkg_example("eaux_de_vie")
Xs <- spirits[, setdiff(names(spirits), "TYPE"), drop = FALSE]
ys <- spirits$TYPE
forward <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01,
                             verbose = TRUE)
forward$fit(Xs, ys)
#> 
#> Etape 1 - entree
#>        Lambda         F     p-value
#> MEOH 0.282629 62.186129 3.58760e-14
#> BU1  0.286173 61.112585 4.86853e-14
#> MEPR 0.691854 10.912106 1.20324e-04
#> PRO1 0.835465  4.824978 1.22249e-02
#> ISOP 0.887731  3.098457 5.40619e-02
#> BU2  0.914588  2.288014 1.12209e-01
#> ACET 0.971855  0.709531 4.96858e-01
#> ACAL 0.979642  0.509127 6.04164e-01
#> ==> Variable introduite dans le modele : MEOH
#> 
#> Etape 2 - entree
#>        Lambda        F     p-value
#> BU1  0.192547 11.22825 9.99271e-05
#> MEPR 0.221217  6.66257 2.79553e-03
#> ACAL 0.235697  4.77885 1.28028e-02
#> BU2  0.244101  3.78807 2.96803e-02
#> ACET 0.253614  2.74571 7.42970e-02
#> PRO1 0.255676  2.53004 9.02321e-02
#> ISOP 0.264061  1.68760 1.95751e-01
#> ==> Variable introduite dans le modele : BU1
#> 
#> Etape 3 - entree
#>        Lambda       F    p-value
#> MEPR 0.147786 7.11760 0.00199422
#> BU2  0.170291 3.07124 0.05577229
#> ACAL 0.173496 2.58049 0.08643177
#> ISOP 0.174351 2.45258 0.09701768
#> PRO1 0.176100 2.19482 0.12266577
#> ACET 0.178725 1.81745 0.17367109
#> ==> Variable introduite dans le modele : MEPR
#> 
#> Etape 4 - entree
#>        Lambda       F   p-value
#> ACAL 0.127365 3.68772 0.0327022
#> ISOP 0.129820 3.18308 0.0507297
#> BU2  0.131479 2.85258 0.0679438
#> PRO1 0.136572 1.88851 0.1628422
#> ACET 0.138022 1.62709 0.2076060
#> Fin du processus : No candidate meets alpha_enter.
#> Temps total : 0.010 s
forward$variables
#> [1] "MEOH" "BU1"  "MEPR"
forward$selection_history
#>   step action variable         F      p_value     wilks elapsed
#> 1    1  enter     MEOH 62.186129 3.587597e-14 0.2826288    0.00
#> 2    2  enter      BU1 11.228252 9.992715e-05 0.1925469    0.00
#> 3    3  enter     MEPR  7.117602 1.994216e-03 0.1477860    0.01
stopifnot(identical(forward$variables, c("MEOH", "BU1", "MEPR")))
```

## Compare all three selection strategies

Each cross-validation fold repeats its own selection, rather than
reusing the subset selected on all observations. This evaluates the
complete procedure and avoids selecting variables using the validation
labels.

``` r
settings <- list(
  complete = list(selection = "none"),
  forward = list(selection = "forward", alpha_enter = 0.01),
  backward = list(selection = "backward", alpha_stay = 0.01),
  stepwise = list(selection = "stepwise", alpha_enter = 0.01, alpha_stay = 0.05)
)
comparison <- do.call(rbind, lapply(names(settings), function(method) {
  fitted <- do.call(LDAClassifier$new, settings[[method]])
  fitted$fit(Xs, ys)
  validated <- fitted$cv(Xs, ys, folds = 5, seed = 2026)
  data.frame(method = method, predictors = length(fitted$variables),
             lambda = fitted$wilks, training_accuracy = fitted$accuracy,
             cv_accuracy = validated$accuracy, coverage = validated$coverage)
}))
comparison
#>     method predictors     lambda training_accuracy cv_accuracy coverage
#> 1 complete          8 0.06671324         0.9423077   0.9038462        1
#> 2  forward          3 0.14778601         0.8653846   0.7115385        1
#> 3 backward          5 0.08648809         0.9423077   0.8461538        1
#> 4 stepwise          3 0.14778601         0.8653846   0.7115385        1
stopifnot(all(comparison$coverage == 1),
          identical(round(52 * comparison$cv_accuracy), c(47, 37, 44, 37)))
```

On this small sample and this fixed fold assignment, the complete model
predicts better than the selected alternatives. A lower-dimensional
model is easier to inspect, but a significant entry test does not
guarantee better out-of-sample accuracy. The backward and forward paths
need not end with the same variables.

With highly correlated variables (`breast_cancer`, 30 measurements),
forward selection can provide a smaller subset to inspect. Predictive
performance still needs separate validation:

``` r
bc <- ldapkg_example("breast_cancer")
Xb <- bc[, setdiff(names(bc), "diagnosis"), drop = FALSE]
m_bc <- LDAClassifier$new(selection = "forward", alpha_enter = 0.01)
m_bc$fit(Xb, bc$diagnosis)
m_bc$variables
#>  [1] "worst_concave_points"    "worst_radius"           
#>  [3] "worst_texture"           "worst_area"             
#>  [5] "smoothness_error"        "worst_symmetry"         
#>  [7] "compactness_error"       "radius_error"           
#>  [9] "worst_fractal_dimension" "mean_compactness"       
#> [11] "mean_concave_points"
m_bc$accuracy
#> [1] 0.9666081
```

# 7. Plots

``` r
plot(model)                        # observations and centroids on LD1-LD2
```

![](figures/plot-axes-1.png)<!-- -->

``` r
plot(model, type = "importance")   # partial F of each variable
```

![](figures/plot-importance-1.png)<!-- -->

``` r
plot(model, type = "confusion")
```

![](figures/plot-confusion-1.png)<!-- -->

# 8. Robustness

Constant and linearly dependent columns are dropped with a warning and
listed in `$dropped`, provided usable explanatory information remains.
If every explanatory column is unusable, fitting stops explicitly. The
numerical protections do not implement covariance regularization and do
not guarantee that an arbitrary high-dimensional dataset can be fitted.

``` r
Xr <- X
Xr$constant <- 1
Xr$redundant <- Xr$alcohol * 2 + Xr$proline / 100
m_r <- LDAClassifier$new()
m_r$fit(Xr, y)
#> Warning: Dropped constant or collinear column(s): constant, redundant
m_r$dropped
#> [1] "constant"  "redundant"
stopifnot(length(m_r$dropped) == 2L,
          identical(m_r$predict(X), model$predict(X)))
```

The covariance is estimated without shrinkage; the
linear/Gaussian/common covariance assumptions remain relevant. Missing
values are omitted at fit time, not imputed. Predictions from a
prior-only model have no canonical axes. Large plots limit the displayed
points (the default is 5000); fitting and cross-validation still use the
eligible observations. The Shiny upload limit is a file-size limit, not
a guarantee that every file below it fits in memory.

# 9. The Shiny application

``` r
ldapkg::run_app()
# Optional fixed local port:
# ldapkg::run_app(port = 3838, launch.browser = TRUE)
```

Run this chunk interactively in RStudio. Keep the R session running
while using the browser, and use RStudio’s **Stop** button or Escape to
close the server. The app runs locally; running it does not publish the
app to the web. The steps below describe the interactive browser
workflow. Rebuilding this document executes the R examples and prepares
the deployment inputs; it does not start the server or operate the
browser controls.

## Fit and inspect a model in the browser

1.  **Data**: choose an example dataset or upload a file (csv / tsv /
    txt / xlsx; the separator is detected automatically). To try the
    upload, use the file returned by
    `ldapkg_example("wine", path = TRUE)`.
2.  **Variables**: choose the target, the explanatory variables and,
    optionally, *illustrative* variables (not used to fit the model,
    related afterwards to the discriminant axes).
3.  **Options**: start with class-frequency priors, selection **None**,
    a hold-out test sample of **0%**, **5** cross-validation folds and
    seed **42**.
4.  Click **Fit the model**. The tabs show the overview, the
    classification functions, the variable importance, the discriminant
    axes, the performance (training, hold-out sample, cross-validation)
    and the illustrative variables.

For this first run, select `wine`, target `cultivar`, and all 13
explanatory variables. Leave illustrative variables empty. The training
sample contains 178 observations and the resubstitution accuracy is
100%; use the **Performance** tab’s cross-validation results for an
out-of-sample estimate. The **Model**, **Coefficients**, **Variables**,
and **Discriminant axes** tabs provide the same model outputs
illustrated above in R.

To demonstrate selection, choose `eaux_de_vie`, target `TYPE`, selection
**Forward**, and **alpha to enter = 0.01**, then click **Fit the model**
again. **Coefficients** shows the accepted steps, all candidates,
elapsed selection time, and stopping reason. To illustrate supplementary
variables, choose a numeric measurement under **Illustrative variables**
and fit again: it is excluded from the explanatory inputs and related to
the axes only after fitting. That changes the active-variable set, so
the fitted result can differ from the all-variable example.

## Classify one individual

Return to the `wine` example with all explanatory variables and refit.
Open **Deploy \> One individual**. The form is generated from the fitted
inputs (`model$describe_inputs()` in R). Enter the values from a row of
`wine`, then click **Classify**. The page displays a predicted class, a
probability chart, and the numerical probabilities. Editing the form
alone does not classify until **Classify** is clicked.

## Classify a file and download the predictions

The following chunk creates a small tab-delimited file in a temporary
directory; the printed path can be selected in the upload dialog. These
three rows are reused from training only to test the deployment
interface, not to estimate generalization performance.

The same rows are also provided as
[wine_new_individuals.tsv](data/wine_new_individuals.tsv) in this
repository. Download that file with GitHub’s raw-file download control
if you want to test the upload before executing the chunk below.

``` r
batch_file <- file.path(tempdir(), "wine_new_individuals.tsv")
utils::write.table(new_wines, batch_file, sep = "\t", row.names = FALSE,
                   quote = FALSE)
normalizePath(batch_file, winslash = "/")
#> [1] "C:/Users/hp/AppData/Local/Packages/OpenAI.Codex_2p2nqsd0c76g0/AC/#!sandbox.{4fc8cae9-3371-4a1c-8ab2-459a78fa3a75}/Temp/RtmpYzUb7i/wine_new_individuals.tsv"
expected_batch <- data.frame(predicted_class = model$predict(new_wines),
                             model$predict_proba(new_wines))
expected_batch
#>   predicted_class   cultivar_1   cultivar_2   cultivar_3
#> 1      cultivar_1 1.000000e+00 3.261633e-09 3.641123e-18
#> 2      cultivar_2 2.880586e-07 9.999997e-01 1.710365e-09
#> 3      cultivar_3 1.704439e-15 8.851366e-10 1.000000e+00
```

Open **Deploy \> From a file**, upload the file, keep separator **Auto**
(or select **Tab**) and decimal **.**, and inspect the classes and
probabilities. Use **Download predictions (csv)** to export them. All
three rows should be classified, with the same predictions as
`expected_batch`. The target is optional in a deployment file. If a true
target is present, the displayed accuracy uses rows with both a known
target and a prediction; the classified/unclassified counts must be
considered alongside it.

Changing the training source invalidates the previous model; refitting
also clears previous individual predictions. After changing variables or
options, click **Fit the model** to create a model with the new choices.
Unknown categories and missing required values produce unclassified rows
instead of silently dropping their positions from the downloadable
result.

# 10. References and reproducible session

- Ricco Rakotomalala, *Pratique de l’Analyse Discriminante Lineaire*,
  version 1.0, Universite Lumiere Lyon 2: chapter 1, pp. 27-38
  (classification); chapter 2, pp. 62-63 and 68-70 (global and block
  tests); chapter 4, pp. 88-103 (selection). [Public teaching
  document](https://eric.univ-lyon2.fr/ricco/cours/cours/Pratique_Analyse_Discriminante_Lineaire.pdf).
- The instructor-supplied `forward_lda.r` and
  `Algorithme_Forward_ADL.pdf` guide the forward loop. The package
  adapts these steps and implements the stepwise combination described
  on p. 88.
- `wine` and `breast_cancer` originate from the [UCI
  Wine](https://archive.ics.uci.edu/dataset/109/wine) and [UCI Wisconsin
  Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
  datasets, imported through scikit-learn. `customers` is synthetic.

``` r
sessionInfo()
#> R version 4.6.1 (2026-06-24 ucrt)
#> Platform: x86_64-w64-mingw32/x64
#> Running under: Windows 11 x64 (build 26300)
#> 
#> Matrix products: default
#>   LAPACK version 3.12.1
#> 
#> locale:
#> [1] C
#> system code page: 65001
#> 
#> time zone: Europe/Paris
#> tzcode source: internal
#> 
#> attached base packages:
#> [1] stats     graphics  grDevices utils     datasets  methods   base     
#> 
#> other attached packages:
#> [1] ldapkg_0.2.0   testthat_3.3.2
#> 
#> loaded via a namespace (and not attached):
#>  [1] digest_0.6.39   desc_1.4.3      R6_2.6.1        fastmap_1.2.0  
#>  [5] xfun_0.60       magrittr_2.0.5  knitr_1.52      htmltools_0.5.9
#>  [9] rmarkdown_2.32  lifecycle_1.0.5 cli_3.6.6       pkgload_1.5.3  
#> [13] compiler_4.6.1  rprojroot_2.1.1 tools_4.6.1     pkgbuild_1.4.8 
#> [17] brio_1.1.5      evaluate_1.0.5  yaml_2.3.12     otel_0.2.0     
#> [21] rlang_1.3.0
```
