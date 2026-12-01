"""Factor the prior by material and join only on contrasts that couple the groups."""
from __future__ import annotations

import argparse
import json

from refit import (CONTRAST, HERE, REGIMES, ROUNDING, SCORED, WIDTHS, load_scores, m,
                   prior_configs, summarize)
import numpy as np
from scipy.special import logsumexp

SAND_ONLY = np.array([1, 3, 6])
COARSE_ONLY = np.array([7])
JOINT = np.array([0, 2, 4, 5])
SAND_REGIMES = np.array([REGIMES.index(key) for key in ('prep', 'size', 'sorting', 'fines')])
COARSE_REGIMES = np.array([REGIMES.index(key) for key in ('aud', 'mun', 'lidl')])


def draw_hyper(n, rng, sand_spread, sieve_prior):
    size = rng.choice(3, n, p=[.18, .62, .20])
    width = rng.choice(3, n, p=[.32, .55, .13])
    model = rng.choice(4, n, p=[.50, .23, .17, .10])
    prep = rng.choice(3, n, p=sieve_prior)
    fines = rng.choice(2, n, p=[.84, .16])
    return {
        'regime': np.column_stack([prep, size, width, fines]).astype('uint8'),
        'model': model.astype('uint8'),
        'size_shift': np.log(np.array([.81, 1., 1.23])[size]) + sand_spread * rng.normal(0, .064, n),
        'family_shift': sand_spread * rng.normal(0, .052, (n, 2)),
        'width': np.array([.83, .98, 1.28])[width] * rng.lognormal(0, .09, n),
        'fines': np.array([1., 2.65])[fines] * rng.lognormal(0, .35, n),
        'tail': rng.lognormal(0, .35, n),
        'coarse_shift': .22 * rng.standard_normal(n),
    }


def draw_sand(hyper, rng, centers, sand_spread):
    n = len(hyper['model'])
    size, crop_sd = centers
    shift = sand_spread * rng.normal(0, np.hypot(.171, crop_sd), (n, 7))
    shift += (rng.random((n, 7)) < .08) * rng.normal(0, .35, (n, 7))
    d50 = np.clip(size[hyper['model']] * np.exp(hyper['size_shift'][:, None] +
                  hyper['family_shift'][:, [0, 0, 0, 1, 1, 1, 1]] + shift), .075, 1.4)
    sigma = np.clip(m.D3_SIGMA * hyper['width'][:, None] * rng.lognormal(0, .18, (n, 7)), .10, .67)
    fines = np.clip(m.SAND_FINES * hyper['fines'][:, None] * rng.lognormal(0, .48, (n, 7)), .05, 42.)
    prep = hyper['regime'][:, 0, None]
    hydrometer = (prep == 1) | ((prep == 2) & (rng.random((n, 7)) < .5))
    share = rng.dirichlet([2., 2.4, 5.6, 10.], size=(n, 7)).cumsum(axis=-1)[..., :3]
    tail = 100 - (100 - m.SAND_TAIL) * hyper['tail'][:, None, None] * rng.lognormal(0, .50, (n, 7, 1))
    tail = np.clip(tail, 75, 100)
    band = m.sand_band(d50, sigma, rng.dirichlet([6, 6, 6], size=n))
    truth = np.full((n, 7, 11), 100, 'float32')
    truth[..., :3] = fines[..., None] * share * hydrometer[..., None]
    truth[..., 3] = fines
    truth[..., 4:6] = fines[..., None] + (tail[..., 0, None] - fines[..., None]) * band
    truth[..., 6:9] = tail
    return truth, sigma.astype('float32')


def draw_coarse(hyper, rng, coarse_additions, aud_prior, spread):
    n = len(hyper['coarse_shift'])
    regimes = np.column_stack([rng.choice(4, n, p=aud_prior),
                               rng.choice(3, n, p=[.50, .30, .20]),
                               rng.choice(3, n, p=[.52, .30, .18])]).astype('uint8')
    rows = np.stack([m.coarse_draw(rng, regimes[:, i], pool, concentration, spread,
                     hyper['coarse_shift'], coarse_additions[name])
                     for i, (name, pool, concentration) in enumerate(
                         [('aud', m.AUD, 42), ('mun', m.MUN, 43), ('lidl', m.LIDL, 61)])], axis=1)
    for i, threshold, p in [(1, 5., .86), (2, 6.5, .40)]:
        zero = (rows[:, i, 3] < threshold) & (rng.random(n) < p)
        rows[zero, i, :3] = 0
    return rows.astype('float32'), regimes


def settings(config):
    return dict(sand_spread=config.get('sand_spread', 1.),
                sieve_prior=config.get('sieve_prior', (.78, .14, .08))), dict(
                    coarse_additions=config['coarse_additions'], aud_prior=config.get('aud_prior', (.50, .24, .19, .07)),
                    spread=config.get('spread', 1.))


def simulate(n, chunk, rng, rows, centers, config, name):
    sh, ch = settings(config)
    truth = np.empty((n, 10, 11), 'float32')
    contrast = np.empty((n, 10, 8), 'float32')
    regime = np.empty((n, 3), 'uint8')
    sigma = np.empty((n, 7), 'float32')
    hyper = None
    for start in range(0, n, chunk):
        block = slice(start, min(start + chunk, n))
        h = draw_hyper(block.stop - block.start, rng, **sh)
        if hyper is None:
            hyper = {k: np.empty((n, *v.shape[1:]), v.dtype) for k, v in h.items()}
        for k in h:
            hyper[k][block] = h[k]
        truth[block, m.SAND], sigma[block] = draw_sand(h, rng, centers, sh['sand_spread'])
        truth[block, m.COARSE], regime[block] = draw_coarse(h, rng, **ch)
        contrast[block] = (m.losses(truth[block], rows) @ CONTRAST.T.astype('float32')) / 3.
        if (start // chunk + 1) % 5 == 0 or block.stop == n:
            print(name, 'prior draws', block.stop, flush=True)
    return truth, contrast, regime, sigma, hyper


def factors(contrast, sites, cols, target, widths):
    scores = contrast[:, sites[0]].copy()
    for site in sites[1:]:
        scores += contrast[:, site]
    z = (scores[:, cols] - target[cols]) / widths[cols]
    penalty = (z*z).sum(axis=1)
    logw = -.5 * penalty
    logz = logsumexp(logw)
    weight = np.exp(logw - logz)
    cdf = np.cumsum(weight)
    cdf[-1] = 1.
    return scores, cdf, float(logz - np.log(len(scores))), float(1. / (weight @ weight)), float(np.sqrt(penalty.min()))


def sample_cdf(cdf, n, rng, shuffle=False):
    draws = np.searchsorted(cdf, (rng.random() + np.arange(n)) / n)
    if shuffle:
        rng.shuffle(draws)
    return draws


def joined(truth, contrast, regime, sigma, hyper, centers, config, split, target, widths, rng, pairs, keep):
    sites = m.TRIPLES[split]
    sand = np.intersect1d(m.SAND, sites)
    coarse = np.intersect1d(m.COARSE, sites)
    sh, ch = settings(config)
    s, scdf, sz, sess, smin = factors(contrast, sand, SAND_ONLY, target, widths)
    c, ccdf, cz, cess, cmin = factors(contrast, coarse, COARSE_ONLY, target, widths)
    a = sample_cdf(scdf, pairs, rng)
    b = sample_cdf(ccdf, pairs, rng, shuffle=True)
    d = (s[a][:, JOINT] + c[b][:, JOINT] - target[JOINT]) / widths[JOINT]
    logw = -.5 * np.sum(d*d, axis=1)
    logz = logsumexp(logw)
    w = np.exp(logw - logz)
    cdf = np.cumsum(w)
    cdf[-1] = 1.
    sampled = sample_cdf(cdf, keep, rng)
    index, counts = np.unique(sampled, return_counts=True)
    aa, bb = a[sampled], b[sampled]
    local_ess = [1. / (w @ w), float(keep**2 / (counts @ counts))]
    for source in (aa, bb):
        _, usage = np.unique(source, return_counts=True)
        local_ess.append(float(keep**2 / (usage @ usage)))
    if len(index) == 0:
        raise ValueError(f'No draws for {sites}')
    # Public site draws stay fixed. Private-site local noise is integrated out
    # by new draws from the same shared transfer and coarse-mass parameters.
    hs = {key: value[aa] for key, value in hyper.items()}
    hc = {'coarse_shift': hyper['coarse_shift'][bb]}
    sa, band = draw_sand(hs, rng, centers, sh['sand_spread'])
    co, cr = draw_coarse(hc, rng, **ch)
    sand_pos = np.searchsorted(m.SAND, sand)
    coarse_pos = np.searchsorted(m.COARSE, coarse)
    sa[:, sand_pos] = truth[aa[:, None], sand]
    band[:, sand_pos] = sigma[aa[:, None], sand_pos]
    co[:, coarse_pos] = truth[bb[:, None], coarse]
    cr[:, coarse_pos] = regime[bb[:, None], coarse_pos]
    worlds = np.empty((keep, 10, 11), 'float32')
    worlds[:, m.SAND] = sa
    worlds[:, m.COARSE] = co
    regimes = np.empty((keep, len(REGIMES)), 'uint8')
    regimes[:, SAND_REGIMES] = hs['regime']
    regimes[:, COARSE_REGIMES] = cr
    summary = np.column_stack([np.exp(hs['size_shift']), sa[..., 3].mean(axis=1), sa[..., 4].mean(axis=1),
                               co[:, 0, 3], co[:, 0, 6], co[:, 1, 9], co[:, 2, 8], band.mean(axis=1)])
    source_ids = np.column_stack([aa, bb])
    block = {
        'truth': worlds, 'regime': regimes, 'summary': summary.astype('float32'),
        'split': np.full(keep, split, 'uint8'), 'residual': (s[aa] + c[bb] - target).astype('float32'),
        'source': source_ids.astype('int32'), 'batch': np.arange(keep, dtype='int32') % 8,
    }
    info = {'triple': sites.tolist(), 'sand_ess': sess, 'coarse_ess': cess, 'exclusive_min_z': [smin, cmin],
            'join_ess': local_ess, 'evidence_parts': [sz, cz, float(logz - np.log(pairs))]}
    return block, float(sz + cz + logz - np.log(pairs)), info


def fit(args):
    rows, scores, distance, hashes = load_scores()
    pair, support = m.split_support(rows, scores, distance)
    print('Rounding support', len(pair), len(support), flush=True)
    target = CONTRAST @ scores
    results = {'files': SCORED, 'sha256': hashes, 'scores': scores.tolist(), 'soils': m.SOILS,
               'triples': m.TRIPLES.tolist(), 'rounding': ROUNDING, 'distance': distance.tolist(),
               'triangle_pass': pair.tolist(), 'lp_pass': support.tolist(), 'n_prior': args.draws,
               'n_pairs_per_split': args.pairs, 'widths': WIDTHS.tolist(), 'seed': args.seed}
    np.testing.assert_allclose(np.einsum('ca,ask->csk', CONTRAST[SAND_ONLY], rows)[:, m.COARSE], 0, atol=5.1e-5)
    np.testing.assert_allclose(rows[7, m.SAND], rows[5, m.SAND], atol=0, rtol=0)
    centers = m.sized_centers()
    archives = []
    for j, (name, config) in enumerate(prior_configs().items()):
        if name not in args.priors:
            continue
        rng = np.random.default_rng(args.seed + 117*j)
        pool = simulate(args.draws, args.chunk, rng, rows, centers, config, name)
        results[name] = {}
        for scale in args.scales:
            widths = np.sqrt((WIDTHS * scale)**2 + (ROUNDING**2 / 3) * (CONTRAST**2).sum(axis=1))
            parts, evidence, diagnostics = [], [], []
            for index in support:
                part, z, info = joined(*pool, centers, config, index, target, widths, rng, args.pairs, args.keep)
                parts.append(part)
                evidence.append(z)
                diagnostics.append(info)
            normalizer = logsumexp(evidence)
            weight = np.repeat(np.exp(evidence - normalizer) / args.keep, args.keep)
            worlds = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            good = weight > weight.max() * 1e-12
            worlds, weight = {key: value[good] for key, value in worlds.items()}, weight[good]
            weight /= weight.sum()
            report = summarize(worlds, weight, rows, scores)
            report['log_evidence_unnormalized'] = float(normalizer)
            report['join_diagnostics'] = diagnostics
            report['min_native_max_abs_residual'] = float(np.min(np.max(abs(
                worlds['residual'] @ np.linalg.inv(CONTRAST).T), axis=1)))
            results[name][str(scale)] = report
            print(name, scale, 'inclusion', np.round(report['inclusion'], 3),
                  'local ESS', [np.round(item['join_ess'], 1).tolist() for item in diagnostics
                                if report['triple'][support[diagnostics.index(item)]] > .015],
                  'median raw residual', [round(x[1], 2) for x in report['score_abs_residual']],
                  'match', round(report['min_native_max_abs_residual'], 4), flush=True)
            if scale in args.store:
                archives.append({**worlds, 'weight': weight, 'fit': np.full(len(weight), f'{name}:{scale}')})
        del pool
    if archives:
        np.savez_compressed(HERE / 'factored.npz', **{k: np.concatenate([a[k] for a in archives]) for k in archives[0]})
    (HERE / 'factor_fit.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=1500000)
    parser.add_argument('--pairs', type=int, default=450000)
    parser.add_argument('--keep', type=int, default=1800)
    parser.add_argument('--chunk', type=int, default=75000)
    parser.add_argument('--scales', nargs='+', type=float, default=[.50, .65, 1.0])
    parser.add_argument('--store', nargs='+', type=float, default=[.50, .65, 1.0])
    parser.add_argument('--priors', nargs='+', default=['original', 'expanded'])
    parser.add_argument('--seed', type=int, default=712341)
    fit(parser.parse_args())
