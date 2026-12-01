"""Decode full predictions and rank eligible pairs under the seven-soil loss."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json

from refit import HERE, NAMES, SCORED, ROUNDING, REGIMES, load_scores, m
import numpy as np
from scipy.special import ndtr

CANDIDATES = ('posterior_median', 'complement', 'private_median')


def path_for(name):
    return HERE / f'candidate_{name}.csv'


def write_candidate(name, curve):
    path = path_for(name)
    rounded = np.round(curve.astype(float), 4)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(m.HEADER)
        writer.writerows([key, *(f'{x:.4f}' for x in row)]
                         for key, row in zip(m.IDS, rounded, strict=True))
    np.testing.assert_array_equal(m.read_csv(path), rounded)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def posterior(scale):
    archive = HERE / 'factored.npz'
    with np.load(archive, allow_pickle=False) as data:
        select = np.array([tag.endswith(f':{scale}') for tag in data['fit']])
        worlds = {key: data[key][select] for key in ('truth', 'weight', 'split', 'batch', 'fit',
                                                    'regime', 'summary', 'residual', 'source')}
    if len(worlds['weight']) == 0:
        raise ValueError(f'No saved posterior at bandwidth scale {scale}')
    # Equal prior odds on the physical models, updated using their score evidence.
    fit = json.loads((HERE / 'factor_fit.json').read_text(encoding='utf-8'))
    factors = {name: fit[name][str(scale)]['log_evidence_unnormalized']
               for name in {tag.split(':')[0] for tag in worlds['fit']}}
    reference = max(factors.values())
    for tag in np.unique(worlds['fit']):
        worlds['weight'][worlds['fit'] == tag] *= np.exp(factors[tag.split(':')[0]] - reference)
    worlds['weight'] /= worlds['weight'].sum()
    worlds['private'] = np.all(m.TRIPLES[worlds['split'], :, None] != np.arange(10), axis=1)
    return worlds


def weighted_medians(worlds, weight, private=False, fallback=None, order=None):
    truth = worlds['truth']
    if fallback is None:
        fallback = np.median(truth, axis=0)
    curve = fallback.copy()
    for i in range(10):
        w = weight * worlds['private'][:, i] if private else weight
        if w.sum() == 0:
            continue
        for k in range(10):
            index = np.argsort(truth[:, i, k], kind='stable') if order is None else order[:, i, k]
            at = np.searchsorted(np.cumsum(w[index]), .5 * w.sum())
            curve[i, k] = truth[index[at], i, k]
    np.testing.assert_array_less(-1e-5, np.diff(curve, axis=-1))
    return curve


def scores_for(worlds, rows):
    by_soil = m.losses(worlds['truth'], rows)
    private = worlds['private'][..., None]
    return ((by_soil * private).sum(axis=1) / 7., (by_soil * ~private).sum(axis=1) / 3.)


def one_loss(worlds, curve):
    return scores_for(worlds, curve[None])[0][:, 0]


def complement(worlds, anchor, starts):
    """Best-of-two loss decreases at each reassignment and weighted-median step."""
    w = worlds['weight']
    a = one_loss(worlds, anchor)
    best = (float(w @ a), anchor)
    order = np.argsort(worlds['truth'], axis=0, kind='stable')
    for start in starts:
        curve = start
        previous = np.inf
        for _ in range(16):
            b = one_loss(worlds, curve)
            value = float(w @ np.minimum(a, b))
            if value < best[0]:
                best = (value, curve)
            wins = (b < a - 1e-6) & (w > 0)
            if not wins.any() or previous - value < 5e-6:
                break
            previous = value
            curve = weighted_medians(worlds, w * wins, private=True, fallback=anchor, order=order)
    return best[1]


def decode(worlds, old_rows):
    weight = worlds['weight']
    median = weighted_medians(worlds, weight)
    private = weighted_medians(worlds, weight, private=True, fallback=median)
    cdf = np.cumsum(weight)
    cdf[-1] = 1.
    chosen = np.searchsorted(cdf, (np.arange(9500) + .2718) / 9500.)
    idx, copies = np.unique(chosen, return_counts=True)
    small = {key: value[idx] for key, value in worlds.items()}
    small['weight'] = copies / len(chosen)
    starts = [private, *old_rows[4:]]
    for name in ('size', 'fines', 'mun', 'lidl'):
        state = small['regime'][:, REGIMES.index(name)]
        for i in np.unique(state):
            starts.append(weighted_medians(small, small['weight'] * (state == i), private=True, fallback=median))
    other = complement(small, median, starts)
    return dict(zip(CANDIDATES, [median, other, private], strict=True))


def quantiles(values, w, probs):
    order = np.argsort(values)
    return np.interp(probs, np.cumsum(w[order]) / w.sum(), values[order]).tolist()


def pair_table(loss, weight, selection=None):
    pairs = list(itertools.combinations(range(loss.shape[1]) if selection is None else selection, 2))
    values = np.column_stack([np.minimum(loss[:, a], loss[:, b]) for a, b in pairs])
    return pairs, values, weight @ values


def compare(loss, weight, labels, eligible=None, top=5):
    pairs, minloss, mean = pair_table(loss, weight, eligible)
    return [{
        'pair': [labels[x] for x in pairs[i]], 'mean': float(mean[i]),
        'quantiles': quantiles(minloss[:, i], weight, [.1, .5, .9]),
    } for i in np.argsort(mean)[:top]]


def anchored_scores(public, history, labels, worlds, rows):
    """Use the nearest known public contrast when worlds come from a smoothed fit."""
    p_public = worlds['weight'] @ ~worlds['private']
    distances = np.einsum('ajk,j,k->a', abs(rows[:-1, :, :-1] - rows[-1, :, :-1]), p_public, m.WEIGHTS)
    closest = int(np.argmin(distances))
    return public[:, -1] - public[:, closest] + history[closest], labels[closest]


def condition(worlds, public, observed):
    weight = worlds['weight'].copy()
    bandwidth = []
    for scores, obs in zip(public, observed, strict=True):
        base = weight.copy()
        required = min(120., max(12., .35 / (base @ base)))
        for h in [.12, .22, .38, .60, .90, 1.4, 2.1, 3.2, 5.]:
            delta = abs(scores - obs)
            # This tail form avoids subtracting two numbers close to one.
            likelihood = ndtr((-delta + ROUNDING) / h) - ndtr((-delta - ROUNDING) / h)
            weight = base * likelihood
            if weight.sum() > 0:
                weight /= weight.sum()
                if 1 / (weight @ weight) >= required:
                    break
        if weight.sum() == 0:
            raise ValueError('Score outside the numerical support of the predictive worlds')
        bandwidth.append({'width': h, 'ess': float(1 / (weight @ weight)),
                          'distance_to_nearest_draw': float(np.min(delta))})
    return weight, bandwidth


def existing_count():
    return len(NAMES)


def plan(worlds, old_rows, old_scores, predictions):
    labels = [*NAMES, *predictions]
    rows = np.concatenate([old_rows, np.stack(list(predictions.values()))])
    private, public = scores_for(worlds, rows)
    w = worlds['weight']
    count = existing_count()
    incumbent = list(range(count))
    new = list(range(count, len(labels)))
    new_preview = {}
    for i in new:
        anchored, ref = anchored_scores(np.column_stack([public[:, :count], public[:, i]]), old_scores,
                                       labels, worlds, np.concatenate([old_rows, rows[i:i+1]]))
        new_preview[labels[i]] = {'reference': ref, 'quantiles': quantiles(anchored, w, [.1, .5, .9])}
    return {
        'all_pairs_best': compare(private, w, labels, top=10),
        'incumbents_best': compare(private, w, labels, incumbent, top=3),
        'standalone': dict(zip(labels, w @ private)),
        'with_one_upload': {labels[i]: compare(private, w, labels, [*incumbent, i], top=1)[0] for i in new},
        'with_two_uploads': {' + '.join([labels[i], labels[j]]): compare(private, w, labels, [*incumbent, i, j], top=1)[0]
                             for i, j in itertools.combinations(new, 2)},
        'public_preview': new_preview,
        'pairs_with_required_median': [item for item in compare(private[:, new], w, list(predictions), top=3)
                                       if CANDIDATES[0] in item['pair']],
    }


def evaluate_new(worlds, old_rows, old_scores, reports, uploaded):
    observed = {}
    for item in reports:
        name, value = item.split('=', 1)
        if name in observed:
            raise ValueError(f'Duplicate uploaded file {name}')
        if name not in CANDIDATES or not path_for(name).exists():
            raise ValueError(f'Unknown candidate {name}')
        score = float(value)
        if not np.isfinite(score):
            raise ValueError(f'Invalid public score {value}')
        observed[name] = score
    eligible = list(dict.fromkeys([*uploaded, *observed]))
    if any(name not in CANDIDATES or not path_for(name).exists() for name in eligible):
        raise ValueError(f'Unknown uploaded candidate in {eligible}')
    planned = [name for name in CANDIDATES if path_for(name).exists()]
    labels = [*NAMES, *planned]
    rows = np.stack([m.read_csv(path_for(name)) for name in planned])
    loss, public = scores_for(worlds, np.concatenate([old_rows, rows]))
    count = existing_count()
    public_new = [anchored_scores(np.column_stack([public[:, :count], public[:, labels.index(name)]]),
                                  old_scores, NAMES, worlds, np.concatenate([old_rows, rows[planned.index(name)][None]]))[0]
                  for name in observed]
    weight, bandwidth = condition(worlds, public_new, list(observed.values()))
    allowed = [*range(count), *[labels.index(name) for name in eligible]]
    add = {name: compare(loss, weight, labels, [*allowed, labels.index(name)], top=1)[0]
           for name in planned if name not in eligible} if len(eligible) < 2 else {}
    return {'observed': observed, 'uploaded': eligible, 'conditioning': bandwidth,
            'ranked_pairs': compare(loss, weight, labels, allowed), 'with_one_more_upload': add}


def subset(worlds, keep):
    part = {key: value[keep] for key, value in worlds.items()}
    part['weight'] /= part['weight'].sum()
    return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', type=float, default=.65)
    parser.add_argument('--scores', nargs='*', metavar='CANDIDATE=PUBLIC_SCORE')
    parser.add_argument('--uploaded', nargs='*', default=[], metavar='CANDIDATE')
    args = parser.parse_args()
    old_rows, old_scores, _, _ = load_scores()
    worlds = posterior(args.scale)
    if args.scores is not None or args.uploaded:
        print(json.dumps(evaluate_new(worlds, old_rows, old_scores, args.scores or [], args.uploaded), indent=2))
        return
    predictions = decode(worlds, old_rows)
    hashes = {name: write_candidate(name, row) for name, row in predictions.items()}
    predictions = {name: m.read_csv(path_for(name)) for name in predictions}
    from refit import summarize
    result = {'sha256': hashes, 'scale': args.scale, 'main': plan(worlds, old_rows, old_scores, predictions),
              'posterior': summarize(worlds, worlds['weight'], old_rows, old_scores)}
    model_mass = {tag: float(worlds['weight'][worlds['fit'] == tag].sum()) for tag in np.unique(worlds['fit'])}
    result['model_mass'] = model_mass
    per_soil = np.einsum('absk,k->abs', abs(np.stack(list(predictions.values()))[:, None, :, :-1] -
                         np.stack(list(predictions.values()))[None, :, :, :-1]), m.WEIGHTS)
    result['candidate_pair_distance_by_soil'] = per_soil.tolist()
    result['sensitivity'] = {
        tag: plan(subset(worlds, worlds['fit'] == tag), old_rows, old_scores, predictions)
        for tag in np.unique(worlds['fit'])
    }
    result['wider_kernel'] = plan(posterior(1.), old_rows, old_scores, predictions)
    (HERE / 'decisions.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: result['main'][key] for key in ('standalone', 'with_one_upload', 'with_two_uploads')}, indent=2))


if __name__ == '__main__':
    main()
