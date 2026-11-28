test_that("F1 is zero for classes present but always misclassified", {
  confusion <- matrix(c(0, 2, 2, 0), nrow = 2,
                      dimnames = list(c("A", "B"), c("A", "B")))
  metrics <- .class_metrics(confusion)
  expect_equal(metrics$recall, c(0, 0))
  expect_equal(metrics$precision, c(0, 0))
  expect_equal(metrics$f1, c(0, 0))
})

test_that("F1 distinguishes unpredicted classes from entirely absent classes", {
  confusion <- matrix(c(2, 3, 0, 0), nrow = 2,
                      dimnames = list(c("A", "B"), c("A", "B")))
  metrics <- .class_metrics(confusion)
  expect_equal(metrics$f1[2L], 0)
  expect_true(is.na(metrics$precision[2L]))
  empty <- .class_metrics(matrix(0, 2, 2, dimnames = dimnames(confusion)))
  expect_true(all(is.na(empty$f1)))
})
