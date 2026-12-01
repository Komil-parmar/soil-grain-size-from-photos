import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIEVES = [0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]
COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
W = np.log10(np.array(SIEVES[1:]) / np.array(SIEVES[:-1]))  # 10 interval weights

def emd(y, p):
    """Mean log-weighted EMD; y,p: (n,11) cumulative % arrays."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return (np.abs(y[:, :10] - p[:, :10]) * W).sum(1).mean()

def emd_rows(y, p):
    return (np.abs(np.asarray(y)[:, :10] - np.asarray(p)[:, :10]) * W).sum(1)

def fix(p):
    """Clip to [0,100], enforce monotone non-decreasing (avg of cummax/cummin envelopes), 200mm=100."""
    p = np.clip(np.asarray(p, float), 0, 100)
    up = np.maximum.accumulate(p, 1); lo = np.minimum.accumulate(p[:, ::-1], 1)[:, ::-1]
    p = (up + lo) / 2; p[:, -1] = 100.0
    return p

def labels():
    return pd.read_csv(os.path.join(ROOT, "Training_labels_updated.csv")).set_index("sample_id")[COLS]
