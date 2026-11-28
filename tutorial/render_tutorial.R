# Rebuild the English GitHub tutorial and its HTML companion.
# From the project root: Rscript tutorial/render_tutorial.R
# Add --source to use local package sources through pkgload::load_all().
# Without --source, the installed ldapkg package is used (as in CI).

args <- commandArgs(trailingOnly = TRUE)
extra_library <- Sys.getenv("LDAPKG_R_LIBRARY")
if (nzchar(extra_library)) .libPaths(c(extra_library, .libPaths()))

script_args <- commandArgs(trailingOnly = FALSE)
script_file <- script_args[startsWith(script_args, "--file=")]
if (file.exists("tutorial/tutorial.Rmd")) {
  tutorial_dir <- normalizePath("tutorial", winslash = "/")
} else if (file.exists("tutorial.Rmd")) {
  tutorial_dir <- normalizePath(".", winslash = "/")
} else if (length(script_file)) {
  tutorial_dir <- dirname(normalizePath(sub("^--file=", "", script_file[1L]),
                                        winslash = "/"))
} else {
  stop("Run from the project root or the tutorial directory.")
}
root <- dirname(tutorial_dir)
if (!file.exists(file.path(tutorial_dir, "tutorial.Rmd"))) {
  stop("Cannot locate tutorial/tutorial.Rmd.")
}

for (pkg in c("knitr", "rmarkdown")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop("Install '", pkg, "' before rendering the tutorial.")
  }
}
if ("--source" %in% args) {
  if (!requireNamespace("pkgload", quietly = TRUE)) stop("Install pkgload for --source mode.")
  pkgload::load_all(root, quiet = TRUE)
} else if (!requireNamespace("ldapkg", quietly = TRUE)) {
  stop("Install ldapkg first, or use --source to load the project sources.")
}

# RStudio normally sets RSTUDIO_PANDOC. A Windows terminal may need to locate
# the same bundled executable explicitly; no software download is attempted.
if (!nzchar(Sys.getenv("RSTUDIO_PANDOC")) && .Platform$OS.type == "windows") {
  candidate <- file.path(Sys.getenv("ProgramFiles"), "RStudio", "resources",
                         "app", "bin", "quarto", "bin", "tools", "pandoc.exe")
  if (file.exists(candidate)) Sys.setenv(RSTUDIO_PANDOC = dirname(candidate))
}
if (!rmarkdown::pandoc_available()) {
  stop("Pandoc is required. Render in RStudio or set RSTUDIO_PANDOC to its directory.")
}

render_english_tutorial <- function() {
  previous_dir <- setwd(tutorial_dir)
  on.exit(setwd(previous_dir), add = TRUE)
  rmarkdown::render("tutorial.Rmd", output_format = "github_document",
                    envir = new.env(parent = globalenv()), quiet = TRUE,
                    clean = TRUE)
  rmarkdown::render("tutorial.Rmd",
                    output_format = rmarkdown::html_document(toc = TRUE,
                      toc_depth = 2, self_contained = TRUE),
                    output_file = "tutorial.html",
                    envir = new.env(parent = globalenv()), quiet = TRUE,
                    clean = TRUE)
}
render_english_tutorial()
cat("English tutorial rebuilt: tutorial/tutorial.md and tutorial/tutorial.html\n")
