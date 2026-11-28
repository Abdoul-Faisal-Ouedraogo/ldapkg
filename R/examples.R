#' Example datasets shipped with the package
#'
#' Tab-separated files stored in `inst/extdata`.
#'
#' @details
#' * `"wine"`: 178 wines, 13 numeric chemical measurements, target `cultivar`
#'   (3 classes). UCI Wine data.
#' * `"breast_cancer"`: 569 tumours, 30 numeric (strongly correlated) image
#'   features, target `diagnosis` (malignant / benign). UCI Wisconsin
#'   Diagnostic Breast Cancer data.
#' * `"customers"`: 1500 **synthetic** customers with numeric (`age`, `income`,
#'   `tenure_months`, `monthly_charges`) and categorical (`region`, `contract`,
#'   `payment`, `has_options`) predictors, a few missing values in `income`,
#'   target `churn` (Yes / No).
#' * `"eaux_de_vie"`: 52 training observations, 8 numeric chemical
#'   measurements, target `TYPE` (KIRSCH / MIRAB / POIRE). DATA 2 / TRAIN
#'   from Ricco Rakotomalala's \emph{Pratique de l'Analyse Discriminante
#'   Lineaire}, chapters 1 and 4.
#' * `"breast_forward"`: 400 observations, 9 numeric predictors, target
#'   `classe`. The BREAST sheet of the instructor-supplied
#'   `data_lda_forward.xlsx`; used by `forward_lda.r`. Original class labels
#'   (`begnin`, `malignant`) are preserved verbatim.
#'
#' @param name Name of a dataset; `NULL` (default) returns the available names.
#' @param path Logical. With a supplied `name`, `TRUE` returns the path of the
#'   file instead of its data (useful for file upload in the Shiny application).
#'   If `name = NULL`, the available names are returned regardless of `path`.
#' @return A character vector of names, a data frame (character columns are
#'   converted to factors) or a file path.
#' @examples
#' ldapkg_example()
#' wine <- ldapkg_example("wine")
#' str(wine)
#' ldapkg_example("wine", path = TRUE)
#' @export
ldapkg_example <- function(name = NULL, path = FALSE) {
  dir <- system.file("extdata", package = "ldapkg")
  avail <- sub("\\.tsv$", "", list.files(dir, pattern = "\\.tsv$"))
  if (is.null(name)) return(avail)
  name <- match.arg(name, avail)
  f <- file.path(dir, paste0(name, ".tsv"))
  if (isTRUE(path)) return(f)
  utils::read.delim(f, stringsAsFactors = TRUE, na.strings = "NA")
}
