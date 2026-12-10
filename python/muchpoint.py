"""Python port of MuChPoint (multiple change-point detection in a symmetric
matrix), from the R package MuChPoint 0.6.3:

    BRAULT V., OUADAH S., SANSONNET L. and LEVY-LEDUC C. (2017). Nonparametric
    homogeneity tests and multiple change-point estimation for analyzing large
    Hi-C data matrices. Journal of Multivariate Analysis.

Only the change-point search is ported (MuChPoint(Y, Lmax), N = NULL), with
the Cn[n1, n2] matrix computed by cumulative sums (Compute_Cn1n2_cumsum).

The result is the same as the R package: change points are block ends,
counted from 1 (block l is (N[l-1], N[l]]). In 0-based Python indexing, a
value c is the start of the next block (same convention as the change points
of the MCMC of scDIAGRAM).

Dependencies: numpy, scipy.

The R code relies on R indexing (1-based, a:b counting down when a > b);
this port reproduces it exactly, on arrays padded with an unused index 0.
"""

import numpy as np
from scipy.stats import rankdata


def row_ranks(Y):
    """Rank of each value within its row (ties get the average rank, as R rank())."""
    return rankdata(Y, axis=1, method='average')


def compute_cn1n2(R):
    """Cn[n1, n2] matrix of MuChPoint (0-based, upper triangle; lower triangle is 0).

    For n2 > n1:   sum_i len * (mean(R[i, n1:n2+1]) - (n+1)/2)^2,  len = n2 - n1 + 1
    On the diagonal: sum_j (R[j, i] / (2n+2))^2   (as in the R package)
    """
    R = np.asarray(R, dtype=float)
    n = R.shape[0]
    C = np.zeros((n, n))
    C[np.diag_indices(n)] = ((R / (2 * n + 2)) ** 2).sum(axis=0)
    centre = (n + 1) / 2.0
    for n1 in range(n - 1):
        rowsum = np.cumsum(R[:, n1:], axis=1)        # (n, n - n1): sums of R[i, n1:n2+1]
        length = np.arange(1, n - n1 + 1)
        val = (((rowsum / length - centre) ** 2) * length).sum(axis=0)
        C[n1, n1 + 1:] = val[1:]
    return C


def _r_range(a, b):
    """R's a:b (counts down when a > b)."""
    return np.arange(a, b + 1) if a <= b else np.arange(a, b - 1, -1)


def muchpoint(Y, Lmax=None):
    """Change points of the symmetric matrix Y for 1 to Lmax change points.

    Returns a dict:
      - 'S'  : (Lmax,) statistic for l = 1..Lmax change points (R: res@S)
      - 'bt' : (Lmax, Lmax) row l-1 holds the l change points in its first
               l columns, 0 elsewhere (R: res@bt)
      - 'N'  : (Lmax,) change points for Lmax change points (R: res@N)
    Change points are block ends counted from 1, as in R.
    """
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[0]
    if Y.ndim != 2 or Y.shape[1] != n:
        raise ValueError('Y must be a square matrix')
    if Lmax is None:
        Lmax = n // 2
    if int(Lmax) != Lmax or Lmax < 2 or Lmax >= n:
        # Lmax = 1 also fails in the R package (bt[-1, -1] becomes a scalar)
        raise ValueError('Lmax must be an integer between 2 and n - 1')
    Lmax = int(Lmax)

    # 1-based arrays (index 0 unused) to follow the R code line by line
    # Padded beyond n: for n0 = L, R reads up to Cn1n2[L + 2, L] and IL[L - 1, L + 1]
    # (lower triangle, = 0)
    C = np.zeros((n + 3, n + 3))
    C[1:n + 1, 1:n + 1] = compute_cn1n2(row_ranks(Y))
    IL = np.zeros((Lmax + 2, n + 2))
    ind = np.zeros((Lmax + 2, n + 2), dtype=int)
    IL[1, 1:n + 1] = C[1, 1:n + 1]

    for L in range(2, Lmax + 2):
        for n0 in range(L, n + 1):
            cand = _r_range(L, n0 - 1)                      # IL[L-1, L:(n0-1)]
            vals = IL[L - 1, cand] + C[_r_range(L + 1, n0), n0]
            ind[L, n0] = int(np.argmax(vals)) + L           # which.max(...) + L - 1
            IL[L, n0] = IL[L - 1, ind[L, n0]] + C[ind[L, n0] + 1, n0]

    bt = np.zeros((Lmax + 2, Lmax + 2), dtype=int)
    for L in range(1, Lmax + 2):
        bt[L, L] = ind[L, n]
        for k in range(L - 1, 0, -1):
            bt[L, k] = ind[k, bt[L, k + 1]]

    S = IL[2:Lmax + 2, n] * 4 / n ** 2     # IL[-1, n] * 4 / n^2
    bt = bt[2:Lmax + 2, 2:Lmax + 2]        # bt[-1, -1]
    return {'S': S, 'bt': bt, 'N': bt[Lmax - 1].copy()}


def change_points(res, l):
    """The l change points (sorted, 0-based start of the next block = 1-based block end)."""
    return np.sort(res['bt'][l - 1, :l])
