"""Tests of muchpoint.py (Python port of the R package MuChPoint).

Run from the python/ directory of MuChPoint:
    python -m unittest tests/test_muchpoint.py -v      (or: pytest tests/)

The comparison with the R package is skipped if Rscript or the MuChPoint R
package is not available (install it with: R CMD INSTALL . from MuChPoint/). To use a MuChPoint installed in a specific R
library: MUCHPOINT_R_LIB=/path/to/Rlib python -m unittest ...
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from muchpoint import change_points, compute_cn1n2, muchpoint, row_ranks  # noqa: E402


# --------------------------------------------------------------------------- #
# Test matrices
# --------------------------------------------------------------------------- #

def sym(Y):
    """Symmetric matrix from the upper triangle (as Matrix::forceSymmetric)."""
    U = np.triu(Y)
    return U + np.triu(U, 1).T


def block_matrix(rng, n_rep=3, size=25, sd=5.0):
    """Example of the R package: alternating blocks of size `size`."""
    v1 = np.tile(np.r_[np.ones(size), np.zeros(size)], n_rep)
    v2 = np.tile(np.r_[np.zeros(size), np.ones(size)], n_rep)
    mu = np.outer(v1, v2)
    n = 2 * size * n_rep
    return sym(rng.normal(0, sd, (n, n)) + mu + mu.T)


def sparse_counts(rng, n=80, p=0.03):
    """Sparse count matrix, as single-cell Hi-C (many ties in the ranks)."""
    return sym(rng.binomial(3, p, (n, n)).astype(float))


def cn1n2_naive(R):
    """Direct transcription of the original C++ Compute_Cn1n2 (O(n^4))."""
    n = R.shape[0]
    C = np.zeros((n, n))
    for n1 in range(n):
        C[n1, n1] = sum((R[j, n1] / (2 * n + 2)) ** 2 for j in range(n))
        for n2 in range(n1 + 1, n):
            length = n2 + 1 - n1
            C[n1, n2] = sum((R[i, n1:n2 + 1].sum() / length - (n + 1) / 2) ** 2 * length
                            for i in range(n))
    return C


# --------------------------------------------------------------------------- #
# Python-only tests
# --------------------------------------------------------------------------- #

class TestPython(unittest.TestCase):

    def test_ranks_like_r(self):
        # R: rank(c(3, 1, 3, 2)) = 3.5 1.0 3.5 2.0
        np.testing.assert_array_equal(row_ranks(np.array([[3, 1, 3, 2]])),
                                      [[3.5, 1, 3.5, 2]])

    def test_cn1n2_cumsum_equals_naive(self):
        rng = np.random.default_rng(1)
        for name, Y in [('gaussian', sym(rng.normal(size=(25, 25)))),
                        ('sparse', sparse_counts(rng, n=30)),
                        ('zero', np.zeros((10, 10))),
                        ('small', sym(rng.normal(size=(3, 3))))]:
            with self.subTest(name):
                R = row_ranks(Y)
                np.testing.assert_allclose(compute_cn1n2(R), cn1n2_naive(R),
                                           rtol=1e-12, atol=1e-12)

    def test_finds_true_blocks(self):
        rng = np.random.default_rng(4)
        res = muchpoint(block_matrix(rng, sd=1.0), Lmax=10)
        np.testing.assert_array_equal(change_points(res, 5), [25, 50, 75, 100, 125])

    def test_output_shapes(self):
        rng = np.random.default_rng(5)
        res = muchpoint(sym(rng.normal(size=(40, 40))), Lmax=6)
        self.assertEqual(res['S'].shape, (6,))
        self.assertEqual(res['bt'].shape, (6, 6))
        np.testing.assert_array_equal(res['N'], res['bt'][5])
        for l in range(1, 7):
            cps = change_points(res, l)
            self.assertEqual(len(np.unique(cps)), l)
            self.assertTrue(((cps >= 1) & (cps < 40)).all())
            self.assertTrue((res['bt'][l - 1, l:] == 0).all())

    def test_invalid_lmax(self):
        Y = np.zeros((10, 10))
        for Lmax in (1, 10, 2.5):
            with self.assertRaises(ValueError):
                muchpoint(Y, Lmax=Lmax)


# --------------------------------------------------------------------------- #
# Comparison with the R package
# --------------------------------------------------------------------------- #

R_SCRIPT = r"""
args <- commandArgs(TRUE)
lib <- Sys.getenv("MUCHPOINT_R_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages(library(MuChPoint))
Y <- as.matrix(read.csv(args[1], header = FALSE))
dimnames(Y) <- NULL
utils::capture.output(res <- MuChPoint(Y, Lmax = as.integer(args[2]), verbose = TRUE))
write.table(Compute_Cn1n2(matrix(unlist(lapply(1:nrow(Y), function(i) rank(Y[i, ]))),
                                 nrow(Y), byrow = TRUE)),
            args[3], sep = ",", row.names = FALSE, col.names = FALSE)
write.table(matrix(res@S, nrow = 1), args[4], sep = ",", row.names = FALSE, col.names = FALSE)
write.table(res@bt, args[5], sep = ",", row.names = FALSE, col.names = FALSE)
"""


def r_available():
    if shutil.which('Rscript') is None:
        return False
    code = ('lib <- Sys.getenv("MUCHPOINT_R_LIB"); if (nzchar(lib)) .libPaths(c(lib, .libPaths())); '
            'quit(status = !requireNamespace("MuChPoint", quietly = TRUE))')
    return subprocess.run(['Rscript', '-e', code], capture_output=True).returncode == 0


@unittest.skipUnless(r_available(), 'Rscript or the MuChPoint R package not available')
class TestAgainstR(unittest.TestCase):

    def run_r(self, Y, Lmax):
        with tempfile.TemporaryDirectory() as d:
            f = {k: os.path.join(d, k + '.csv') for k in ('Y', 'C', 'S', 'bt', 'script')}
            np.savetxt(f['Y'], Y, delimiter=',', fmt='%.17g')
            with open(f['script'], 'w') as fh:
                fh.write(R_SCRIPT)
            subprocess.run(['Rscript', f['script'], f['Y'], str(Lmax), f['C'], f['S'], f['bt']],
                           check=True, capture_output=True)
            load = lambda k: np.atleast_2d(np.loadtxt(f[k], delimiter=','))  # noqa: E731
            return load('C'), load('S')[0], load('bt').astype(int)

    def test_same_result_as_r(self):
        rng = np.random.default_rng(3)
        cases = [('blocks', block_matrix(rng), 10),
                 ('blocks_lmax2', block_matrix(rng, n_rep=1), 2),
                 ('sparse', sparse_counts(rng, n=100), 10),
                 ('very_sparse', sparse_counts(rng, n=60, p=0.005), 8),
                 ('gaussian', sym(rng.normal(size=(50, 50))), 15)]
        for name, Y, Lmax in cases:
            with self.subTest(name):
                C_r, S_r, bt_r = self.run_r(Y, Lmax)
                res = muchpoint(Y, Lmax=Lmax)
                np.testing.assert_allclose(compute_cn1n2(row_ranks(Y)), C_r, rtol=1e-12)
                np.testing.assert_allclose(res['S'], S_r, rtol=1e-12)
                np.testing.assert_array_equal(res['bt'], bt_r)


if __name__ == '__main__':
    unittest.main()
