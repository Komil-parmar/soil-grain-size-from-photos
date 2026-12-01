import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
L = np.log10(0.20); K = 0.9

def tfit(x, w, Lf=L):
    """a13: area-weighted left-truncated normal in log10(minor), floor Lf"""
    def nll(p):
        mu, ls = p; s = np.exp(ls)
        return -(w * (norm.logpdf(x, mu, s) - norm.logsf(Lf, mu, s))).sum() / w.sum()
    r = minimize(nll, [np.average(x, weights=w), np.log(0.18)], method="Nelder-Mead")
    return r.x[0], np.exp(r.x[1])

def ofit(minor, area, nmin=15, Lf=L):
    x = np.log10(np.asarray(minor)); a = np.asarray(area); ok = np.isfinite(x)
    x, a = x[ok], a[ok]; m = x > Lf
    if m.sum() < nmin: return np.nan, np.nan, int(m.sum())
    mu, s = tfit(x[m], a[m], Lf); return mu, s, int(m.sum())

def wq(x, w, q):
    i = np.argsort(x); x, w = x[i], w[i]; c = np.cumsum(w) / w.sum(); return np.interp(q, c, x)
