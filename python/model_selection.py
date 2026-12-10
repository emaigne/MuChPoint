"""Choice of the number of change points for MuChPoint (python port).

Ports of the criteria offered by the R package MuChPoint (plot(..., shiny=TRUE)):
  - AIC and BIC, as computed in MuChPoint (R/MuChPoint_Class.R)
  - DDSE and Djump (slope heuristics) of the R package capushe 1.1.3, with the
    data built by MuChPoint: model = penalty = complexity = L, contrast = -S[L]
    for L in 1..Lsel, Lsel = min(Lmax, floor(0.45 n)) by default.
DDSE uses a robust regression: port of MASS::rlm (method "M", psi.bisquare,
scale "MAD", init "ls", maxit 20, acc 1e-4).

The R code is followed step by step (including its quirks, commented below),
so that the selected number of change points is the same as in R.

Dependencies: numpy.
"""

import warnings

import numpy as np


# --------------------------------------------------------------------------- #
# MASS::rlm (bisquare) for a simple regression y ~ x
# --------------------------------------------------------------------------- #

def _wls(X, y, w):
    """Weighted least squares (lm.wfit): coefficients and residuals y - X b."""
    sw = np.sqrt(w)
    keep = w > 0
    coef = np.linalg.lstsq(X[keep] * sw[keep, None], y[keep] * sw[keep], rcond=None)[0]
    return coef, y - X @ coef


def rlm_bisquare(x, y, c=4.685, maxit=20, acc=1e-4):
    """Coefficients (intercept, slope) of MASS::rlm(y ~ x, psi = psi.bisquare)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    coef, resid = _wls(X, y, np.ones_like(y))
    for _ in range(maxit):
        old = resid
        scale = np.median(np.abs(resid)) / 0.6745
        if scale == 0:
            break
        w = (1 - np.minimum(1, np.abs(resid / scale / c)) ** 2) ** 2
        coef, resid = _wls(X, y, w)
        if np.sqrt(np.sum((old - resid) ** 2) / max(1e-20, np.sum(old ** 2))) <= acc:
            break
    return coef


# --------------------------------------------------------------------------- #
# capushe::DDSE and capushe::Djump
# --------------------------------------------------------------------------- #

def _sort_data(model, pen, complexity, contrast):
    """data[order(data$pen, data$contrast), ] (stable, as R order)."""
    order = np.lexsort((contrast, pen))
    return (np.asarray(model)[order], np.asarray(pen, float)[order],
            np.asarray(complexity, float)[order], np.asarray(contrast, float)[order])


def ddse(model, pen, complexity, contrast, pct=0.15, scoef=2):
    """capushe::DDSE: selected model (point = 0, psi.rlm = psi.bisquare)."""
    if len(model) < 10:
        raise ValueError('At least 10 observations are needed')
    model, pen, complexity, contrast = _sort_data(model, pen, complexity, contrast)
    # remove models with the same penalty (keeps the first, lowest contrast)
    keep = np.r_[True, pen[1:] != pen[:-1]]
    model, pen, complexity, contrast = model[keep], pen[keep], complexity[keep], contrast[keep]
    if np.any(np.diff(pen[np.argsort(complexity, kind='stable')]) <= 0):
        raise ValueError('Penshape should be an increasing function of the complexity')

    plength = len(pen) - 1
    gamma = -contrast
    # kappa[p]: slope of the robust regression on models p, ..., last
    kappa = np.array([rlm_bisquare(pen[p:], gamma[p:])[1] for p in range(plength)])
    if not np.all(kappa > 0):
        warnings.warn('Some elements in Kappa are negative')
    mhat = np.array([np.argmin(contrast + scoef * k * pen) for k in kappa])

    # plateaus of mhat (R code, 1-based positions in kappa / mhat)
    Pi, N, number = [1], [], 1
    for p in range(2, plength + 1):
        if mhat[p - 1] != mhat[p - 2]:
            Pi.append(p)
            N.append(number)
            number = 0
        number += 1
    N.append(number)
    Pi.append(plength)
    Imax = len(N)
    const = pct * sum(N)
    while N[Imax - 1] < const:
        Imax -= 1
        if Imax == 0:
            raise ValueError('pct is too high')
    p = Pi[Imax - 1] + N[Imax - 1] // 2
    return model[mhat[p - 1]]


def djump(model, pen, complexity, contrast, scoef=2):
    """capushe::Djump: selected model (Ctresh = 0).

    Careajump only changes the 'area' output of capushe, not the selected
    model, so it is not needed here.
    """
    if len(model) <= 10:
        raise ValueError('At least 10 observations are needed')
    model, pen, complexity, contrast = _sort_data(model, pen, complexity, contrast)

    kappa = [0.0]
    m = int(np.argmin(contrast))
    mhat = [m]
    G = np.flatnonzero((contrast > contrast[m]) & (pen < pen[m]))
    while len(G) > 0:
        ktempo = (contrast[m] - contrast[G]) / (pen[G] - pen[m])
        kappa.append(ktempo.min())
        # As in capushe: m is the position in G, not G[position]. Same thing
        # when the contrast decreases with the penalty (the MuChPoint case).
        m = int(np.argmin(ktempo))
        mhat.append(m)
        G = np.flatnonzero((contrast > contrast[m]) & (pen < pen[m]))
    kappa = np.array(kappa)
    mhat = np.array(mhat)

    jump = complexity[mhat[:-1]] - complexity[mhat[1:]]
    if np.sum(jump == jump.max()) > 1:
        warnings.warn('There are several maximum jump')
    jump_max = np.flatnonzero(jump == jump.max()).max()          # 0-based
    kopt = scoef * kappa[jump_max + 1]
    test = np.flatnonzero((kappa[1:] > kopt) & (kappa[:-1] <= kopt))
    selected = mhat[-1] if len(test) == 0 else mhat[test[0]]
    return model[selected]


# --------------------------------------------------------------------------- #
# Criteria of MuChPoint
# --------------------------------------------------------------------------- #

def select_n_change_points(S, n, Lsel=None, pct=0.1):
    """Number of change points chosen by AIC, BIC, DDSE and Djump.

    S: MuChPoint statistic for 1..Lmax change points (muchpoint()['S']);
    n: size of the matrix. Lsel: largest number of change points used by
    DDSE and Djump (default min(Lmax, max(1, floor(0.45 n))), as in the
    MuChPoint shiny app); pct: DDSE parameter (0.1 in the MuChPoint app).
    Returns a dict {criterion: number of change points} (None if the
    criterion fails, e.g. fewer than 10/11 values for DDSE/Djump).
    """
    S = np.asarray(S, dtype=float)
    Lmax = len(S)
    nn = n * (n + 1)
    L = np.arange(1, Lmax + 1)
    K = (L + 1) * (L + 2)
    out = {'AIC': int(np.argmax(S - K)) + 1,
           # as in MuChPoint: penalty K / 2 * n(n+1) (not log)
           'BIC': int(np.argmax(S - K / 2 * nn)) + 1}

    if Lsel is None:
        Lsel = min(Lmax, max(1, int(np.floor(n * 0.45))))
    Ls = np.arange(1, Lsel + 1)
    contrast = -S[:Lsel]
    for name, fun in [('DDSE', lambda: ddse(Ls, Ls, Ls, contrast, pct=pct)),
                      ('Djump', lambda: djump(Ls, Ls, Ls, contrast))]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out[name] = int(fun())
        except ValueError:
            out[name] = None
    return out
