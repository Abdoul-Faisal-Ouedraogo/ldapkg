# Plan B: local installation

Download **[ldapkg_0.2.0.tar.gz](ldapkg_0.2.0.tar.gz)** using GitHub's **Raw / Download**
button, or use the copy supplied with the project. This is an R source package,
not GitHub's automatically generated repository ZIP.

In R, choose the downloaded file:

```r
# Run this beforehand if R6 is not already installed.
install.packages("R6")
archive <- file.choose()
install.packages(archive, repos = NULL, type = "source")
library(ldapkg)
packageVersion("ldapkg")
ldapkg_example()
```

The package contains R code only, its English help pages, five example datasets
and the Shiny application. The archive does not bundle its dependencies. If the
computer is fully offline, `R6` must already be installed. The Shiny application
also needs `shiny` and `DT`:

```r
install.packages(c("shiny", "DT"))
ldapkg::run_app()
```

`readxl` is optional for Excel uploads, and `data.table` is optional for faster
text-file imports. Tab-separated/CSV inputs work without those two packages.
The English tutorial and French report are available in the repository's
[`tutorial/`](../tutorial/tutorial.md) and [`report/`](../report/report.pdf)
directories; they are distributed separately from the installable archive.

Maintainers can rebuild the archive from the current sources:

```sh
Rscript tools/build_delivery.R
```

The CI workflow builds and tests the package, tests the supplied archive and
installs the exact repository commit through `remotes::install_github()`.
Its status and logs are available in the repository's **Actions** tab.
