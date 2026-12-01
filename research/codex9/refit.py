# NOTE (added for the release): imported as a library by factor.py and decision.py. Running it directly writes
# fit.json, approximate.npz and *_seeds.npz, which were exploratory and are not part of this repository.
"""CPU-only conditioning of a photo-based grading prior on eight completed CSVs."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / 'codex8'))
import model as m

NEW = {
    'balanced': ('submission_v8_balanced.csv', 20.768),
    'coarser_sand': ('submission_v9_coarser_sand.csv', 20.941),
    'fine_till': ('submission_v10_fine_till.csv', 29.070),
}
SCORED = {**m.HISTORICAL, **{key: file for key, (file, _) in NEW.items()}}
NAMES = tuple(SCORED)
ROUNDING = .005
CONTRAST = np.zeros((8, 8))
CONTRAST[:5, :5] = m.CONTRAST
CONTRAST[5, [4, 5]] = [-1, 1]
CONTRAST[6, [5, 6]] = [-1, 1]
CONTRAST[7, [5, 7]] = [-1, 1]
WIDTHS = np.r_[m.BANDWIDTH, .85, .27, .65]
REGIMES = tuple(m.REGIME_NAMES)


def load_scores():
    old, observed, audit = m.scored_files()
    new = []
    for name, (file, score) in NEW.items():
        path = m.ROOT / file
        rows = m.read_csv(path)
        np.testing.assert_array_equal(rows, m.read_csv(HERE.parent / 'codex8' / f'candidate_{name}.csv'))
        audit['sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        new.append(rows)
    all_rows = np.concatenate([old, new])
    all_scores = np.r_[observed, [score for _, score in NEW.values()]]
    distances = np.einsum('absk,k->abs', abs(all_rows[:, None, :, :-1] - all_rows[None, :, :, :-1]), m.WEIGHTS)
    return all_rows, all_scores, distances, audit['sha256']


def prior_configs():
    """Alternative mass curves describe tails of the measured grain regimes."""
    peer = m.coarse_peer_rows()
    expanded = {name: values.copy() for name, values in peer.items()}
    # 0/45 packing and stone thickness are weakly identified from the surface.
    expanded['aud'][2] = np.array([1.8, 5, 11, 22, 34, 46, 61, 75, 89, 99, 100])
    expanded['mun'][1] = np.array([.1, .4, 1, 3.5, 7, 12, 19, 30, 47, 95, 100])
    expanded['mun'][2] = np.array([0, 0, 0, .45, .9, 1.6, 3.2, 5.5, 12, 58, 100])
    expanded['lidl'][1] = np.array([1, 2.5, 4.5, 9, 14, 21, 33, 47, 76, 100, 100])
    expanded['lidl'][2] = np.array([0, 0, 0, 1.8, 3.2, 5.4, 10, 21, 51, 100, 100])
    return {
        'original': {'coarse_additions': peer},
        'expanded': {'coarse_additions': expanded, 'spread': 1.42, 'sand_spread': 1.18,
                     'aud_prior': (.41, .17, .28, .14), 'sieve_prior': (.78, .14, .08)},
    }


def raw_scores(row_loss, support):
    for split in support:
        a, b, c = m.TRIPLES[split]
        yield split, (row_loss[:, a] + row_loss[:, b] + row_loss[:, c]) / 3.


def collect(n, batches, seed, rows, scores, support, widths, config, label):
    """Collect near matches against all eight contrasts under a common kernel."""
    rng = np.random.default_rng(seed)
    transform = CONTRAST.T.astype('float32')
    target = scores @ transform
    parts = []
    for batch in range(batches):
        truth, regimes, summaries = m.simulate(n, rng, **config)
        regime_values = np.column_stack([regimes[key] for key in REGIMES]).astype('uint8')
        old_loss = m.losses(truth, rows)
        per_soil = old_loss @ transform
        hit = 0
        for split, predicted in raw_scores(per_soil, support):
            delta = predicted - target
            penalty = np.sum((delta / widths)**2, axis=1)
            # Preserve even very low-likelihood splits for numerical diagnostics.
            index = np.flatnonzero(penalty < 48.)
            if index.size < 20:
                index = np.argpartition(penalty, 19)[:20]
            if index.size > 14000:
                index = index[np.argpartition(penalty[index], 13999)[:14000]]
            hit += index.size
            parts.append((truth[index], regime_values[index], summaries[index].astype('float32'),
                          np.full(len(index), split, 'uint8'), delta[index].astype('float32'),
                          np.full(len(index), batch, 'uint8')))
        print(label, batch + 1, 'retained', hit, flush=True)
    return dict(zip(('truth', 'regime', 'summary', 'split', 'residual', 'batch'),
                    map(np.concatenate, zip(*parts, strict=True)), strict=True))


def matching_weight(residual, widths, multiplier=1.0):
    """Normal kernel integrated over the score rounding intervals to box-center accuracy."""
    # At these scales, convolving with the uniform rounding law changes widths
    # by well under one percent. The exact intervals are used in the geometry check.
    variance = (widths * multiplier)**2 + (ROUNDING**2 / 3) * (CONTRAST**2).sum(axis=1)
    logweight = -.5 * np.sum(residual**2 / variance, axis=1)
    normalizer = logsumexp(logweight)
    return np.exp(logweight - normalizer), float(normalizer)


def weighted_quantiles(values, weights, quantiles=(.1, .5, .9)):
    order = np.argsort(values)
    w = np.cumsum(weights[order])
    return np.interp(quantiles, (w - .5 * weights[order]) / w[-1], values[order])


def summarize(worlds, w, rows, scores):
    split = worlds['split']
    truth = worlds['truth']
    indicator = np.any(m.TRIPLES[split, :, None] == np.arange(10), axis=1)
    prob = np.bincount(split, weights=w, minlength=len(m.TRIPLES))
    inclusion = w @ indicator
    quantiles = lambda v, weight=w: weighted_quantiles(v, weight).round(5).tolist()
    res = worlds['residual'] @ np.linalg.inv(CONTRAST).T
    base = m.losses(truth, rows[[4, 5, 6, 7]])
    fine = (base[..., 3] - base[..., 1]) * indicator / 3
    sand = (base[..., 2] - base[..., 1]) * indicator / 3
    regimes = {}
    regime_public = {'aud': 1, 'mun': 2, 'lidl': 9}
    for k, name in enumerate(REGIMES):
        values = worlds['regime'][:, k]
        size = len(m.REGIME_NAMES[name])
        regimes[name] = { 'all': dict(zip(m.REGIME_NAMES[name], np.bincount(values, weights=w, minlength=size))) }
        if name in regime_public:
            public = indicator[:, regime_public[name]]
            if w[public].sum() > 0:
                rates = np.bincount(values[public], weights=w[public], minlength=size) / np.sum(w[public])
                regimes[name]['public'] = dict(zip(m.REGIME_NAMES[name], rates))
    return {
        'ess': float(1 / (w @ w)), 'inclusion': inclusion.tolist(), 'triple': prob.tolist(),
        'score_abs_residual': [quantiles(abs(x)) for x in res.T],
        'score_delta_fine_attribution': (w @ fine).tolist(),
        'score_delta_sand_attribution': (w @ sand).tolist(),
        'score_delta_fine': quantiles(fine.sum(axis=1)), 'score_delta_sand': quantiles(sand.sum(axis=1)),
        'p_fine_hurts_if_public': [(w @ (x > 1e-6) / p if p else 0.) for x, p in zip(fine.T, inclusion)],
        'regimes': regimes,
        'summary': {key: quantiles(worlds['summary'][:, j]) for j, key in enumerate(m.SUMMARY_NAMES)},
        'selected_sieves': [[[quantiles(truth[:, i, k]), quantiles(truth[:, i, k], w * indicator[:, i])
                              if inclusion[i] > 1e-8 else None,
                              quantiles(truth[:, i, k], w * ~indicator[:, i])
                              if inclusion[i] < 1 - 1e-8 else None]
                             for k in range(10)] for i in range(10)],
        'score_center': scores.tolist(),
    }


def part_sample(worlds, weights, rng, limit):
    # Systematic resampling limits disk use and keeps rare split mass in scope.
    cdf = np.cumsum(weights)
    cdf[-1] = 1.
    at = np.searchsorted(cdf, (rng.random() + np.arange(limit)) / limit)
    index, copies = np.unique(at, return_counts=True)
    return {**{key: value[index] for key, value in worlds.items()}, 'weight': copies / limit}


def run(args):
    rows, scores, distance, hashes = load_scores()
    pair, support = m.split_support(rows, scores, distance)
    print(f'{len(pair)} triples pass triangle bounds and {len(support)} pass the relaxed rounded-score LP', flush=True)
    print('Score differences:', (CONTRAST @ scores).round(5), flush=True)
    print('Distance from balanced:', distance[5, 6:].round(4), flush=True)
    results = {'files': SCORED, 'sha256': hashes, 'scores': scores.tolist(),
               'soils': m.SOILS, 'triples': m.TRIPLES.tolist(), 'rounding': ROUNDING,
               'distance': distance.tolist(), 'triangle_pass': pair.tolist(), 'lp_pass': support.tolist()}
    config = prior_configs()
    rng = np.random.default_rng(61844)
    saved = []
    for i, (name, options) in enumerate(config.items()):
        if name not in args.priors:
            continue
        worlds = collect(args.batch_size, args.batches, args.seed + i, rows, scores, support,
                         WIDTHS, {'centers': m.sized_centers(), **options}, name)
        results[name] = {}
        for scale in args.scales:
            weight, logevidence = matching_weight(worlds['residual'], WIDTHS, scale)
            summary = summarize(worlds, weight, rows, scores)
            summary['log_evidence_unnormalized'] = logevidence - np.log(args.batches * args.batch_size)
            results[name][str(scale)] = summary
            print(name, scale, 'ESS', round(summary['ess']), 'inc', np.round(summary['inclusion'], 3), flush=True)
            if scale in (.65, 1.0):
                sample = part_sample(worlds, weight, rng, 48000)
                saved.append({**sample, 'fit': np.full(len(sample['weight']), f'{name}:{scale}')})
        # Keep the highest-likelihood independent seeds per triple for exact-cell checks.
        order = np.sum((worlds['residual'] / WIDTHS)**2, axis=1)
        near = []
        for split in support:
            index = np.flatnonzero(worlds['split'] == split)
            near.extend(index[np.argsort(order[index])[:40]])
        np.savez_compressed(HERE / f'{name}_seeds.npz', **{k: v[near] for k, v in worlds.items()})
    if saved:
        np.savez_compressed(HERE / 'approximate.npz',
                            **{key: np.concatenate([data[key] for data in saved]) for key in saved[0]})
    (HERE / 'fit.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=100000)
    parser.add_argument('--batches', type=int, default=12)
    parser.add_argument('--seed', type=int, default=343160)
    parser.add_argument('--priors', nargs='+', default=['original', 'expanded'])
    parser.add_argument('--scales', nargs='+', type=float, default=[.45, .65, 1.0, 1.4])
    run(parser.parse_args())
