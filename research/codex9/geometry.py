"""Check the exact rounded-score box for physically local monotone curves."""
from __future__ import annotations

import json

from refit import CONTRAST, HERE, ROUNDING, load_scores, m
from decision import posterior
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize


MOVEMENT = {
    'sand': np.array([2.5, 3., 4., 6., 14., 14., 4., 3., 2., 0.]),
    1: np.array([8., 10., 13., 15., 17., 17., 15., 12., 9., 4.]),
    2: np.array([2., 3., 4., 5., 7., 10., 13., 15., 18., 17.]),
    9: np.array([2., 3., 4., 6., 8., 11., 14., 17., 19., 4.]),
}


def witness(truth, rows, sites, scores):
    start = truth[sites, :-1].astype(float).reshape(-1)
    predictions = rows[:, sites, :-1].reshape(8, -1)
    metric = np.tile(m.WEIGHTS / 3., 3)
    movement = np.concatenate([MOVEMENT.get(i, MOVEMENT['sand']) for i in sites])
    for j, soil in enumerate(sites):
        if soil != 1 and (start[10*j:10*j+3] == 0).all():
            movement[10*j:10*j+3] = 0
    monotone = np.diff(np.eye(30), axis=0)[np.arange(29) % 10 != 9]
    scale = np.maximum(movement / 2, .5)
    box = Bounds(np.maximum(-start, -movement) / scale, np.minimum(100. - start, movement) / scale)
    order = LinearConstraint(monotone * scale, -monotone @ start, np.inf)

    def errors(z):
        return abs(start + z * scale - predictions) @ metric

    def slope(z):
        return np.sign(start + z * scale - predictions) * (metric * scale)

    half = ROUNDING - 1e-6
    limit = NonlinearConstraint(errors, scores - half, scores + half, jac=slope)
    # First follow the loss gradient across score breakpoints before imposing
    # the interval constraints. Check the metric directly after each attempt.
    normal = np.array([1., 1., 1., 1., .26, .8, .5, .8])

    def objective(z):
        d = (errors(z) - scores) / normal
        penalty = 5e-7
        return .5 * (d @ d + penalty * (z @ z)), (d / normal) @ slope(z) + penalty * z

    warm = minimize(objective, np.zeros(30), jac=True, bounds=box, constraints=order,
                    method='SLSQP', options={'maxiter': 100, 'ftol': 1e-11})
    polish = minimize(lambda z: .5 * (z @ z), warm.x, jac=lambda z: z, method='SLSQP',
                      bounds=box, constraints=[order, limit], options={'maxiter': 120, 'ftol': 1e-10})
    for trial in (polish.x, warm.x):
        x = start + trial * scale
        residual = float(np.max(abs(errors(trial) - scores)))
        if residual <= ROUNDING and (monotone @ x >= -1e-7).all() and (x >= -1e-7).all() and (x <= 100 + 1e-7).all():
            return {'maximum_score_residual': residual, 'maximum_sieve_change_pp': float(np.max(abs(x - start)))}
    return None


def main():
    rows, scores, _, _ = load_scores()
    worlds = posterior(.65)
    raw = worlds['residual'] @ np.linalg.inv(CONTRAST).T
    nearest = np.max(abs(raw), axis=1)
    weights = np.bincount(worlds['split'], worlds['weight'], minlength=120)
    cases = []
    for split in np.argsort(weights)[::-1]:
        if weights[split] < .001:
            break
        idx = np.flatnonzero(worlds['split'] == split)
        idx = idx[np.argsort(nearest[idx])]
        seeds = set()
        for a in idx:
            source = (worlds['fit'][a], *worlds['source'][a])
            if source in seeds:
                continue
            seeds.add(source)
            check = witness(worlds['truth'][a], rows, m.TRIPLES[split], scores)
            if check is not None or len(seeds) >= 12:
                break
        cases.append({'triple': [m.SOILS[i] for i in m.TRIPLES[split]], 'posterior_mass': weights[split],
                      'nearest_raw_max_error': float(nearest[idx[0]]), 'seeds_tried': len(seeds), 'witness': check})
    result = {'tested': cases, 'witness_mass': sum(row['posterior_mass'] for row in cases if row['witness'])}
    print(json.dumps(result, indent=2))
    (HERE / 'geometry.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
