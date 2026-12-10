## Compute_Cn1n2_cumsum must give exactly the same result as Compute_Cn1n2,
## and MuChPoint(cumsum = TRUE) the same result as MuChPoint(cumsum = FALSE).

# MuChPoint() fails with verbose = FALSE or Lmax = 1 (pre-existing bugs,
# independent of cumsum): run it with verbose = TRUE and hide the output.
run_muchpoint <- function(...) {
  res <- NULL
  utils::capture.output(res <- MuChPoint(..., verbose = TRUE))
  res
}

rank_matrix <- function(Y) {
  n <- nrow(Y)
  matrix(unlist(lapply(1:n, function(i) rank(Y[i, ]))), n, byrow = TRUE)
}

sym <- function(Y) as.matrix(Matrix::forceSymmetric(Y))

# Block matrix of the package example (3 x 2 blocks of 25)
block_matrix <- function(n_rep = 3, size = 25, sd = 5) {
  mu <- c(rep(c(rep(1, size), rep(0, size)), n_rep)) %*%
    t(rep(c(rep(0, size), rep(1, size)), n_rep))
  n <- 2 * size * n_rep
  sym(matrix(rnorm(n^2, 0, sd), n) + mu + t(mu))
}

# Sparse count matrix, as single-cell Hi-C (many ties in the ranks)
sparse_counts <- function(n = 80, p = 0.03) {
  sym(matrix(rbinom(n^2, 3, p), n))
}

test_that("Compute_Cn1n2_cumsum is identical to Compute_Cn1n2", {
  set.seed(1)
  cases <- list(
    gaussian = sym(matrix(rnorm(40^2), 40)),
    blocks   = block_matrix(n_rep = 1),
    sparse   = sparse_counts(),
    all_zero = matrix(0, 20, 20),
    small    = sym(matrix(rnorm(9), 3))
  )
  for (name in names(cases)) {
    R <- rank_matrix(cases[[name]])
    expect_identical(Compute_Cn1n2_cumsum(R), Compute_Cn1n2(R), info = name)
  }
})

test_that("Compute_Cn1n2_cumsum works on a non-rank matrix and on 1 x 1", {
  set.seed(2)
  X <- matrix(runif(30^2), 30)
  expect_identical(Compute_Cn1n2_cumsum(X), Compute_Cn1n2(X))
  expect_identical(Compute_Cn1n2_cumsum(matrix(1)), Compute_Cn1n2(matrix(1)))
})

test_that("MuChPoint gives the same result with and without cumsum", {
  set.seed(3)
  cases <- list(blocks = block_matrix(), sparse = sparse_counts(n = 100))
  for (name in names(cases)) {
    Y <- cases[[name]]
    for (Lmax in c(2, 10)) {
      fast <- run_muchpoint(Y, Lmax = Lmax, cumsum = TRUE)
      slow <- run_muchpoint(Y, Lmax = Lmax, cumsum = FALSE)
      info <- paste(name, "Lmax =", Lmax)
      expect_identical(fast@S, slow@S, info = info)
      expect_identical(fast@N, slow@N, info = info)
      expect_identical(fast@bt, slow@bt, info = info)
    }
  }
})

test_that("the default (cumsum = TRUE) finds the true block boundaries", {
  set.seed(4)
  Y <- block_matrix(n_rep = 3, size = 25, sd = 1)
  res <- run_muchpoint(Y, Lmax = 10)
  expect_equal(sort(res@bt[5, 1:5]), c(25, 50, 75, 100, 125))
})
