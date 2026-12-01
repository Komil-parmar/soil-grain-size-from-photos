"""Offline posterior and decision tree for whole-submission choices."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from functools import lru_cache

import numpy as np

import model as m


def quantile(x, weight, qs=(.1, .5, .9)):
    order = np.argsort(x)
    w = np.cumsum(weight[order])
    return np.interp(qs, w / w[-1], x[order])


def average(x, weights):
    return np.average(x, axis=0, weights=weights)


def collect(n, batches, seed, support, historical, observed, candidates, config):
    rng = np.random.default_rng(seed)
    transform = m.CONTRAST.astype(np.float32).T
    target = (observed @ transform).astype(np.float32)
    h = m.BANDWIDTH.astype(np.float32)
    predictions = np.stack(list(candidates.values()))
    retained = []
    prior_regimes = {name: np.zeros(len(options)) for name, options in m.REGIME_NAMES.items()}
    prior_continuous = []
    for batch in range(batches):
        truth, regimes, summaries = m.simulate(n, rng, **config)
        for name, values in regimes.items():
            prior_regimes[name] += np.bincount(values, minlength=len(prior_regimes[name]))
        prior_continuous.append(summaries[::max(1, n // 10000)])
        old_loss = m.losses(truth, historical)
        contrasts = old_loss @ transform
        near = []
        for split_id in support:
            a, b, c = m.TRIPLES[split_id]
            residual = ((contrasts[:, a] + contrasts[:, b] + contrasts[:, c]) / 3 - target) / h
            q2 = np.sum(residual**2, axis=1)
            index = np.flatnonzero(q2 < 65)
            if index.size:
                near.append((split_id, index, q2[index], residual[index]))
        if not near:
            continue
        union = np.unique(np.concatenate([item[1] for item in near]))
        menus = m.losses(truth[union], predictions)
        old_total = old_loss.sum(axis=1)
        new_total = menus.sum(axis=1)
        for split_id, index, q2, residual in near:
            pos = np.searchsorted(union, index)
            a, b, c = m.TRIPLES[split_id]
            old_public_sum = old_loss[index, a, :] + old_loss[index, b, :] + old_loss[index, c, :]
            new_public_sum = menus[pos, a, :] + menus[pos, b, :] + menus[pos, c, :]
            private = np.column_stack(((old_total[index] - old_public_sum) / 7,
                                       (new_total[pos] - new_public_sum) / 7))
            public_delta = (new_public_sum - old_public_sum[:, -1, None]) / 3
            codes = np.column_stack([x[index] for x in regimes.values()]).astype(np.uint8)
            retained.append((np.full(len(index), split_id, dtype=np.uint8), q2, codes,
                             summaries[index], old_loss[index, :, -1], private, public_delta,
                             np.full(len(index), batch, dtype=np.uint8), residual))
        print(f"  batch {batch + 1}/{batches}, {len(near)} splits and "
              f"{sum(len(item[1]) for item in near):,} retained states", flush=True)
    if not retained:
        raise RuntimeError("No simulated draws near the joint scores")
    keys = ("split", "q2", "codes", "summary", "v7_soil", "private", "delta", "batch", "residual")
    states = {key: np.concatenate(arrays) for key, arrays in zip(keys, zip(*retained, strict=True), strict=True)}
    base_rates = {name: (counts / (n * batches)).tolist()
                  for name, counts in prior_regimes.items()}
    prior_summary = np.quantile(np.concatenate(prior_continuous), [.1, .5, .9], axis=0)
    return states, base_rates, prior_summary


def posterior(states, base_rates, prior_summary, bandwidth, candidate_names):
    weight = np.exp(-.5 / bandwidth**2 * states["q2"].astype(np.float64))
    raw_sum = weight.sum()
    weight /= raw_sum
    split = np.bincount(states["split"], weights=weight, minlength=len(m.TRIPLES))
    incidence = np.eye(10, dtype=bool)[m.TRIPLES].any(axis=1)
    public = incidence[states["split"]]
    prior = base_rates
    hypothesis = {}
    for j, (name, options) in enumerate(m.REGIME_NAMES.items()):
        code = states["codes"][:, j]
        conditional_indices = {"aud": 1, "mun": 2, "lidl": 9}
        informative = (public[:, conditional_indices[name]] if name in conditional_indices
                       else public[:, m.SAND].any(axis=1))
        row = np.bincount(code, weights=weight, minlength=len(options))
        row_present = np.bincount(code[informative], weights=weight[informative],
                                  minlength=len(options)) / weight[informative].sum()
        report = {}
        for k, option in enumerate(options):
            p, q = prior[name][k], row[k]
            bf = q / (1 - q) / (p / (1 - p)) if 0 < p < 1 and q < 1 else None
            report[option] = [p, q, row_present[k], bf]
        hypothesis[name] = report
    aud = hypothesis["aud"]
    p, q, qc = [sum(aud[key][i] for key in ("ordinary_till", "finer_till")) for i in range(3)]
    aud["all_till"] = [p, q, qc, q / (1 - q) / (p / (1 - p))]
    contribution = states["v7_soil"] * public
    biggest = np.argmax(np.where(public, states["v7_soil"], -1), axis=1)
    p_public = split @ incidence
    row_error = average(contribution, weight)
    n_coarse = public[:, m.COARSE].sum(axis=1)
    numerically_closest = int(np.argmin(states["q2"]))
    leave_v7 = ~public
    risk = states["private"]
    private_table = {}
    for j, name in enumerate([*m.HISTORICAL, *candidate_names]):
        private_table[name] = [*quantile(risk[:, j], weight),
                               average(risk[:, j], weight),
                               average(risk[:, j] < risk[:, 4], weight)]
    # Distinct prior draws may be reused by multiple splits. Batch variation is
    # therefore also used to diagnose simulation uncertainty.
    group = states["batch"]
    batch_mass = np.bincount(group, weights=weight)
    batch_pub = np.stack([np.bincount(group, weights=weight * public[:, i])
                          for i in range(10)], axis=1) / np.maximum(batch_mass[:, None], 1e-12)
    return weight, {
        "bandwidth_scale": bandwidth,
        "ess": 1 / np.dot(weight, weight),
        "mass": raw_sum,
        "posterior_by_triple": split.tolist(),
        "split_effective_count": float(np.exp(-(split[split > 0] * np.log(split[split > 0])).sum())),
        "public_marginals": p_public.tolist(),
        "public_marginals_batch_sd": batch_pub.std(axis=0).tolist(),
        "public_coarse_count": np.bincount(n_coarse, weights=weight, minlength=4).tolist(),
        "hypothesis": hypothesis,
        "continuous": {name: [prior_summary[:, j].tolist(),
                              quantile(states["summary"][:, j], weight).tolist()]
                       for j, name in enumerate(m.SUMMARY_NAMES)},
        "public_row_error": row_error.tolist(),
        "conditional_public_row_error": np.divide(row_error, p_public,
                                                   out=np.zeros(10), where=p_public > 0).tolist(),
        "largest_public_contributor": np.bincount(biggest, weights=weight, minlength=10).tolist(),
        "coarse_share_largest": weight[np.isin(biggest, m.COARSE)].sum(),
        "public_coarse_error_mean": average(contribution[:, m.COARSE].sum(axis=1), weight),
        "private_row_error_mean": average(states["v7_soil"] * leave_v7, weight).tolist(),
        "central_abs_residual": [quantile(abs(states["residual"][:, j]) * m.BANDWIDTH[j],
                                          weight).tolist() for j in range(5)],
        "closest_residual": (states["residual"][numerically_closest] * m.BANDWIDTH).tolist(),
        "private_table": private_table,
        "predicted_delta": {name: quantile(states["delta"][:, j], weight).tolist()
                            for j, name in enumerate(candidate_names)},
    }


class Policy:
    """Finite-horizon Bayes decision rule for binary forecast-score observations."""

    def __init__(self, scores, risk, weights, cutoffs, names):
        self.names = names
        self.count = len(names)
        self.pairs = list(itertools.combinations(range(risk.shape[1]), 2))
        self.patterns = np.arange(1 << self.count)
        pattern_ids = np.sum((scores > cutoffs) * (1 << np.arange(self.count)), axis=1)
        self.mass = np.bincount(pattern_ids, weights=weights, minlength=len(self.patterns))
        self.loss = np.column_stack([
            np.bincount(pattern_ids, weights=weights * np.minimum(risk[:, i], risk[:, j]),
                        minlength=len(self.patterns))
            for i, j in self.pairs
        ])

    @lru_cache(maxsize=None)
    def allowed(self, known):
        available = set(range(len(m.HISTORICAL)))
        available.update(i + len(m.HISTORICAL) for i in range(self.count) if known & (1 << i))
        return np.array([i for i, (a, b) in enumerate(self.pairs) if a in available and b in available])

    def terminal(self, known, value):
        selected = self.patterns & known == value
        p = self.mass[selected].sum()
        columns = self.allowed(known)
        costs = self.loss[selected][:, columns].sum(axis=0)
        i = int(np.argmin(costs))
        return costs[i], int(columns[i]), p

    @lru_cache(maxsize=None)
    def solve(self, known, value, left):
        terminal_loss, pair, p = self.terminal(known, value)
        if left == 0 or p == 0:
            return terminal_loss, None, pair
        action, best = None, math.inf
        for i in range(self.count):
            bit = 1 << i
            if known & bit:
                continue
            cost = (self.solve(known | bit, value, left - 1)[0] +
                    self.solve(known | bit, value | bit, left - 1)[0])
            if cost < best:
                action, best = i, cost
        return best, action, pair

    def forced_first(self, i, left):
        bit = 1 << i
        return self.solve(bit, 0, left - 1)[0] + self.solve(bit, bit, left - 1)[0]

    def fixed_best(self, n):
        result = []
        for selected in itertools.combinations(range(self.count), n):
            known = sum(1 << i for i in selected)
            costs = sum(self.terminal(known, value)[0] for value in range(1 << self.count)
                        if value & known == value)
            result.append((costs, selected))
        return min(result)

    def tree(self, left, cutoffs, all_names, first=None):
        def node(known, value, k, override=None):
            cost, action, pair = self.solve(known, value, k)
            mass = self.terminal(known, value)[2]
            i, j = self.pairs[pair]
            result = {"mass": float(mass), "pair_if_stopped": [all_names[i], all_names[j]]}
            if not mass:
                return result
            result["expected_final"] = float(cost / mass)
            if action is None and override is None:
                return result
            if override is not None:
                action = override
                result["expected_final"] = self.forced_first(action, k) / mass
            bit = 1 << action
            result.update(submit=self.names[action], cutoff=float(cutoffs[action]),
                          low=node(known | bit, value, k - 1),
                          high=node(known | bit, value | bit, k - 1))
            return result
        return node(0, 0, left, first)

    def realized_cost(self, evaluation, left, first=None):
        def evaluate(known, value, k, override=None):
            cost, action, pair = self.solve(known, value, k)
            test_patterns = evaluation.patterns & known == value
            if action is None and override is None:
                return evaluation.loss[test_patterns, pair].sum()
            bit = 1 << (action if override is None else override)
            return (evaluate(known | bit, value, k - 1) +
                    evaluate(known | bit, value | bit, k - 1))
        return evaluate(0, 0, left, first)

    def fixed_cost(self, evaluation, selected):
        known = sum(1 << i for i in selected)
        return sum(evaluation.loss[evaluation.patterns & known == value,
                                   self.terminal(known, value)[1]].sum()
                   for value in range(1 << self.count) if value & known == value)


def evaluate_policy(states, weights, observed, names, score_noise=.45, seed=804):
    rng = np.random.default_rng(seed)
    all_names = [*m.HISTORICAL, *names]
    risks = states["private"]
    forecast = observed[-1] + states["delta"] + rng.normal(0, score_noise, states["delta"].shape)
    cutoffs = np.array([quantile(x, weights, (.5,))[0] for x in forecast.T]).round(2)
    full = Policy(forecast, risks, weights, cutoffs, names)
    budget = min(5, len(names))
    all_mask = sum(1 << i for i in range(len(names)))
    incumbent_cost, incumbent_pair, _ = full.terminal(0, 0)
    global_costs = full.loss.sum(axis=0)
    fixed_pair_id = int(np.argmin(global_costs[full.allowed(all_mask)]))
    fixed_pair_id = full.allowed(all_mask)[fixed_pair_id]
    by_first = {name: full.forced_first(i, budget) for i, name in enumerate(names)}
    minimum_first_risk = min(by_first.values())
    near_best = [i for i, name in enumerate(names) if by_first[name] <= minimum_first_risk + .025]
    mean = average(risks, weights)
    first = min(near_best, key=lambda i: mean[i + len(m.HISTORICAL)])
    fixed_cost, fixed_set = full.fixed_best(budget)
    crossfit = []
    for parity in (0, 1):
        training = states["batch"] % 2 == parity
        w1, w2 = weights * training, weights * ~training
        w1 /= w1.sum()
        w2 /= w2.sum()
        train = Policy(forecast, risks, w1, cutoffs, names)
        test = Policy(forecast, risks, w2, cutoffs, names)
        set1 = train.fixed_best(budget)[1]
        fixed_pair = int(np.argmin(train.loss.sum(axis=0)))
        crossfit.append({
            "adaptive": train.realized_cost(test, budget, first=first),
            "static_with_feedback": train.fixed_cost(test, set1),
            "fixed_pair_without_feedback": test.loss[:, fixed_pair].sum(),
            "mass_ess": 1 / np.dot(w2, w2),
            "static_set": [names[i] for i in set1],
        })
        train.solve.cache_clear()
        train.allowed.cache_clear()
    tree = full.tree(budget, cutoffs, all_names, first)
    # Focused fallback order ensures the no-feedback path includes the optimal
    # unconditional pair, then admits the best full candidates by mean risk.
    pair = [all_names[i] for i in full.pairs[fixed_pair_id]]
    risk_fixed_pair = np.minimum(risks[:, full.pairs[fixed_pair_id][0]],
                                 risks[:, full.pairs[fixed_pair_id][1]])
    fallback = list(dict.fromkeys([names[first], *[name for name in pair if name in names],
                                   *sorted(names, key=lambda name: mean[all_names.index(name)])]))[:budget]
    min_selected = np.minimum.reduce(risks, axis=1)
    report = {
        "cutoffs": dict(zip(names, cutoffs.tolist(), strict=True)),
        "first_risks": by_first,
        "incumbent_pair": [all_names[i] for i in full.pairs[incumbent_pair]],
        "incumbent_pair_risk": incumbent_cost,
        "fixed_pair": pair,
        "fixed_pair_risk": global_costs[fixed_pair_id],
        "fixed_pair_interval": quantile(risk_fixed_pair, weights).tolist(),
        "best_fixed_five": [names[i] for i in fixed_set],
        "best_fixed_five_with_feedback_risk": fixed_cost,
        "adaptive_risk": by_first[names[first]],
        "adaptive_prefix_risks": [full.forced_first(first, k) for k in range(1, budget + 1)],
        "omniscient_pool_risk": average(min_selected, weights),
        "fallback": fallback,
        "crossfit": crossfit,
        "tree": tree,
    }
    full.solve.cache_clear()
    full.allowed.cache_clear()
    return report


def play(report, observed):
    node = report["policy"]["tree"]
    for entry in observed:
        name, score = entry.split("=", 1)
        if node.get("submit") != name:
            raise ValueError(f"Expected the next decision for {node.get('submit')}, received {name}")
        node = node["low" if float(score) <= node["cutoff"] else "high"]
    return {key: val for key, val in node.items() if key not in {"low", "high"}}


def run(options):
    print("Freezing candidate curves from independent physical priors", flush=True)
    baseline = {"centers": m.sized_centers(), "coarse_additions": m.coarse_peer_rows()}
    decode_truth, decode_hypotheses, _ = m.simulate(
        100_000, np.random.default_rng(202611300), **baseline)
    candidates = m.decode_candidates(decode_truth, decode_hypotheses)
    digests = {name: m.write_candidate(name, prediction) for name, prediction in candidates.items()}
    del decode_truth, decode_hypotheses
    historical, observed, audit = m.scored_files()
    triangle, support = m.split_support(historical, observed, audit.pop("pair_distance"))
    print(f"Triangular support {len(triangle)}/120, joint LP support {len(support)}/120", flush=True)
    if not len(support):
        raise RuntimeError("Five scores inconsistent with supplied metric/artifacts")
    reports = {}
    for config_name, config, seed in (
        ("main", {}, 202611308),
        ("generous", dict(spread=1.40, sand_spread=1.30,
                          aud_prior=(.41, .22, .25, .12), sieve_prior=(.57, .29, .14)), 202611309),
    ):
        if config_name != "main" and options.main_only:
            break
        print(config_name, flush=True)
        draws, base_rates, prior_summary = collect(options.batch_size, options.batches, seed,
                                                   support, historical, observed, candidates,
                                                   baseline | config)
        bw_results = {}
        for bandwidth in (.65, 1., 1.50) if config_name == "main" else (1.,):
            weight, bw_result = posterior(draws, base_rates, prior_summary, bandwidth, list(candidates))
            bw_results[str(bandwidth)] = bw_result
            if bandwidth == 1.:
                bw_result["policy"] = evaluate_policy(draws, weight, observed, list(candidates))
        reports[config_name] = bw_results
        print(f"  main bandwidth ESS {bw_results['1.0']['ess']:.0f}", flush=True)
        del draws
    delta_v7 = {name: np.sum(abs(pred[..., :-1] - historical[-1, :, :-1]) * m.WEIGHTS,
                             axis=-1).tolist() for name, pred in candidates.items()}
    pair_rows = {}
    for (a, x), (b, y) in itertools.combinations(candidates.items(), 2):
        row_emd = np.sum(abs(x[:, :-1] - y[:, :-1]) * m.WEIGHTS, axis=-1)
        pair_rows[f"{a}/{b}"] = int((row_emd > .5).sum())
    report = {
        "draws_per_scenario": options.batch_size * options.batches,
        "soils": m.SOILS,
        "splits": m.TRIPLES.tolist(),
        "triangle_support": triangle.tolist(),
        "joint_support": support.tolist(),
        "observed": dict(zip(m.HISTORICAL, observed.tolist(), strict=True)),
        "observed_contrasts": (observed @ m.CONTRAST.T).tolist(),
        "bandwidth": m.BANDWIDTH.tolist(),
        "file_audit": audit,
        "candidate_audit": {"sha256": digests, "row_distance_v7": delta_v7,
                            "pair_rows_above_half_emd": pair_rows},
        "scenarios": reports,
        "policy": reports["main"]["1.0"]["policy"],
    }
    (m.HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=160_000)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--scores", nargs="*", metavar="NAME=PUBLIC_SCORE")
    args = parser.parse_args()
    if args.scores is None:
        run(args)
    else:
        report = json.loads((m.HERE / "results.json").read_text(encoding="utf-8"))
        print(json.dumps(play(report, args.scores), indent=2))


if __name__ == "__main__":
    main()

