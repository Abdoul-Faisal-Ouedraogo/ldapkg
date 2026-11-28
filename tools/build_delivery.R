# Build the installable Plan B archive using R itself, without devtools.
# From the repository root: Rscript tools/build_delivery.R
# The package source contains R code only; no compiler is needed for ldapkg.

extra_library <- Sys.getenv("LDAPKG_R_LIBRARY")
if (nzchar(extra_library)) .libPaths(c(extra_library, .libPaths()))
args <- commandArgs(trailingOnly = FALSE)
script <- args[startsWith(args, "--file=")]
root <- if (file.exists("DESCRIPTION")) {
  normalizePath(".", winslash = "/")
} else if (length(script)) {
  dirname(dirname(normalizePath(sub("^--file=", "", script[1L]), winslash = "/")))
} else {
  stop("Run from the ldapkg project root.")
}
description <- read.dcf(file.path(root, "DESCRIPTION"))
if (!identical(unname(description[1L, "Package"]), "ldapkg")) {
  stop("The selected directory does not contain the ldapkg package.")
}
archive_name <- sprintf("ldapkg_%s.tar.gz", description[1L, "Version"])
build_dir <- tempfile("ldapkg-build-")
dir.create(build_dir)
old_dir <- setwd(build_dir)
r_exe <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
status <- tryCatch(
  system2(r_exe, c("CMD", "build", "--no-build-vignettes", "--no-manual", shQuote(root))),
  finally = setwd(old_dir)
)
archive <- file.path(build_dir, archive_name)
if (!identical(status, 0L) || !file.exists(archive)) stop("R CMD build failed.")
delivery <- file.path(root, "delivery")
dir.create(delivery, showWarnings = FALSE)
if (!file.copy(archive, file.path(delivery, archive_name), overwrite = TRUE)) {
  stop("Cannot write the delivery archive.")
}
cat("Plan B archive:", file.path(delivery, archive_name), "\n")
cat("Install with install.packages(path, repos = NULL, type = 'source').\n")
