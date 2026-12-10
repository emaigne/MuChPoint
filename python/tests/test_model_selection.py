"""Tests of model_selection.py (choice of the number of change points).

Run from the python/ directory of MuChPoint:
    python -m unittest tests/test_model_selection.py -v

The comparison with R (MASS::rlm, capushe::DDSE, capushe::Djump) is skipped
if Rscript or the R packages MASS and capushe are not available.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from model_selection import ddse, djump, rlm_bisquare, select_n_change_points  # noqa: E402
from muchpoint import muchpoint  # noqa: E402


def sym(Y):
    U = np.triu(Y)
    return U + np.triu(U, 1).T


def block_matrix(rng, n_blocks=6, size=20, sd=1.0):
    n = n_blocks * size
    labels = np.repeat(np.arange(n_blocks), size)
    means = sym(rng.normal(0, 1, (n_blocks, n_blocks)))
    return sym(means[labels][:, labels] + rng.normal(0, sd, (n, n)))


def concave_stat(rng, Lmax=60, noise=2.0):
    """A statistic increasing with L, with a change of slope (a 'true' L)."""
    L = np.arange(1, Lmax + 1)
    return np.cumsum(np.where(L <= 12, 50.0, 3.0)) + rng.normal(0, noise, Lmax)


# --------------------------------------------------------------------------- #
# Python-only tests
# --------------------------------------------------------------------------- #

class TestPython(unittest.TestCase):

    def test_rlm_exact_line(self):
        x = np.arange(10.0)
        np.testing.assert_allclose(rlm_bisquare(x, 3 + 2 * x), [3, 2])

    def test_rlm_ignores_outlier(self):
        rng = np.random.default_rng(0)
        x = np.arange(30.0)
        y = 1 + 0.5 * x + rng.normal(0, 0.1, 30)
        y[5] += 100
        self.assertAlmostEqual(rlm_bisquare(x, y)[1], 0.5, delta=0.02)

    def test_finds_slope_change(self):
        rng = np.random.default_rng(1)
        S = concave_stat(rng)
        res = select_n_change_points(S, n=200)
        self.assertEqual(res['DDSE'], 12)
        self.assertEqual(res['Djump'], 12)

    def test_too_few_models(self):
        res = select_n_change_points(np.arange(1.0, 6.0), n=100)
        self.assertIsNone(res['DDSE'])
        self.assertIsNone(res['Djump'])
        self.assertIsInstance(res['AIC'], int)


# --------------------------------------------------------------------------- #
# Comparison with R
# --------------------------------------------------------------------------- #

R_SCRIPT = r"""
args <- commandArgs(TRUE)
suppressMessages({library(MASS); library(capushe)})
S <- scan(args[1], quiet = TRUE)
n <- as.numeric(args[2]); pct <- as.numeric(args[3])
Lsel <- min(length(S), max(1, floor(n * 0.45)))
data <- data.frame(1:Lsel, 1:Lsel, 1:Lsel, -S[1:Lsel])
nn <- n * (n + 1)
K <- (2:(length(S) + 1)) * (3:(length(S) + 2))
dd <- suppressWarnings(DDSE(data, pct = pct))
dj <- suppressWarnings(Djump(data, Careajump = sqrt(log(nn) / nn)))
fit <- suppressWarnings(rlm(S ~ seq_along(S), psi = psi.bisquare))
cat(which.max(S - K), which.max(S - K / 2 * nn), dd@model, dj@model,
    sprintf("%.17g", coef(fit)), sep = "\n")
"""


def r_available():
    if shutil.which('Rscript') is None:
        return False
    code = 'quit(status = !all(sapply(c("MASS", "capushe"), requireNamespace, quietly = TRUE)))'
    return subprocess.run(['Rscript', '-e', code], capture_output=True).returncode == 0


@unittest.skipUnless(r_available(), 'Rscript or the R packages MASS/capushe not available')
class TestAgainstR(unittest.TestCase):

    def run_r(self, S, n, pct):
        with tempfile.TemporaryDirectory() as d:
            fS, fscript = os.path.join(d, 'S.txt'), os.path.join(d, 'script.R')
            np.savetxt(fS, S, fmt='%.17g')
            with open(fscript, 'w') as fh:
                fh.write(R_SCRIPT)
            out = subprocess.run(['Rscript', fscript, fS, str(n), str(pct)],
                                 check=True, capture_output=True, text=True).stdout.split()
        crit = dict(zip(['AIC', 'BIC', 'DDSE', 'Djump'], map(int, out[:4])))
        return crit, np.array(out[4:6], dtype=float)

    def test_same_choice_as_r(self):
        rng = np.random.default_rng(2)
        cases = [('concave', concave_stat(rng), 200, 0.1),
                 ('concave_noisy', concave_stat(rng, noise=20.0), 200, 0.1),
                 ('concave_pct', concave_stat(rng, Lmax=40), 100, 0.3)]
        for i, (n_blocks, size) in enumerate([(6, 20), (10, 12), (4, 30)]):
            Y = block_matrix(rng, n_blocks=n_blocks, size=size)
            cases.append((f'muchpoint_{i}', muchpoint(Y, Lmax=40)['S'], Y.shape[0], 0.1))
        for name, S, n, pct in cases:
            with self.subTest(name):
                crit_r, coef_r = self.run_r(S, n, pct)
                self.assertEqual(select_n_change_points(S, n, pct=pct), crit_r)
                np.testing.assert_allclose(rlm_bisquare(np.arange(1, len(S) + 1), S),
                                           coef_r, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
