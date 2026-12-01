"""CPU replay of the soil-curve decision model.

Run with python -B research/codex3/model.py. It writes only candidate_bayes.csv
and prints the predictive-risk tables. Inputs are local evidence and CSVs.
"""

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, ndtr, ndtri


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SIEVES = ("0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200")
COLUMNS = ("sample_id", *SIEVES)
MM = np.array(SIEVES, dtype=float)
WEIGHTS = np.diff(np.log10(MM))
SEED = 20261129
DRAWS = 90000
SHORT = {
    "HPC_Airbus BS6-3": "BS6-3",
    "HPC_Airbus BS10-4bis7": "BS10",
    "HPC_Airbus BS12-5bis8": "BS12",
    "HPC_Kleinkummerfeld 2-2": "KK 2-2",
    "HPC_Kleinkummerfeld 2-3": "KK 2-3",
    "HPC_Kleinkummerfeld 9-4": "KK 9-4",
    "HPC_Kleinkummerfeld 18-3": "KK 18-3",
    "HPC_Audorfring": "Audorfring",
    "HPC_Muenster_BS6_9_0-10m": "Münster",
    "HPC_Testfeld Lidl WHV": "Lidl",
}
# Corrected Fable visual d50 interval, O site-error multiplier, and fine-mass prior.
SAND = {
    "BS6-3": (.25, .27, 1.10, 3.5, .48),
    "BS10": (.28, .30, 1.00, 3.5, .48),
    "BS12": (.21, .24, 1.40, 4.0, .52),
    "KK 2-2": (.34, .36, 1.00, 1.8, .55),
    "KK 2-3": (.48, .52, 1.00, 1.8, .55),
    "KK 9-4": (.30, .33, 1.75, 2.15, .47),
    "KK 18-3": (.28, .30, 1.12, 2.15, .47),
}
GEMINI_TAIL = {
    "BS6-3": [99, 100, 100],
    "BS10": [96, 98, 99.5],
    "BS12": [94, 97, 99.5],
    "KK 2-2": [99, 100, 100],
    "KK 2-3": [97.5, 99.5, 100],
    "KK 9-4": [95, 98.5, 100],
    "KK 18-3": [98, 99.5, 100],
}
BLIND = {
    "Audorfring": [10, 17, 26, 40, 57, 71, 82, 89, 96, 100, 100],
    "Münster": [.4, .7, 1.1, 1.8, 3, 6, 12, 20, 36, 80, 100],
    "Lidl": [.8, 1.8, 3.2, 5.5, 9, 14, 23, 37, 58, 100, 100],
}
FABLE3_AUD = [7.5, 13, 24, 41, 60, 76, 87, 93, 98, 100, 100]
THIN = {"Münster": [8.88, 9.94, 23.69, 77.01], "Lidl": [15.12, 19.90, 62.78, 100]}
CORRECTED_AREA_20 = {"Münster": 24.000, "Lidl": 65.54}


@dataclass(frozen=True)
class Assumptions:
    visual_weight: float | None = None
    sand_width_shift: float = 0.0
    sand_fines_multiplier: float = 1.0
    s1_probability: float = 0.0
    till_probability: float = .85
    coarse_transfer: float = 1.60


def source_rows(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    return reader.fieldnames, rows


def curves_from(path, soil_ids):
    header, rows = source_rows(path)
    if tuple(header) != COLUMNS or len(rows) != len(soil_ids):
        raise ValueError(f"Unexpected schema or length in {path}")
    by_id = {row["sample_id"]: row for row in rows}
    if set(by_id) != set(soil_ids):
        raise ValueError(f"Unexpected soil IDs in {path}")
    curves = np.array([[float(by_id[soil][col]) for col in SIEVES] for soil in soil_ids])
    check_curves(curves)
    return curves


def check_curves(curves):
    assert curves.shape[-1] == len(SIEVES)
    assert np.isfinite(curves).all()
    assert ((0 <= curves) & (curves <= 100)).all()
    assert (np.diff(curves, axis=-1) >= -1e-10).all()
    assert (curves[..., -1] == 100).all()


def input_data():
    header, template = source_rows("sample_submission.csv")
    soil_ids = [row["sample_id"] for row in template]
    assert tuple(header) == COLUMNS and len(soil_ids) == 10 and set(soil_ids) == set(SHORT)
    candidates = {
        name: curves_from(path, soil_ids)
        for name, path in (
            ("v3", "submission_v3.csv"),
            ("sandfix", "submission_sandfix.csv"),
            ("v2", "submission_v2.csv"),
        )
    }
    paths = (
        "research/opus/candidate_recommended.csv",
        "research/fable/candidate_fable.csv",
        "research/fable2/candidate_fable2.csv",
    )
    donors = [curves_from(path, soil_ids) for path in paths]
    _, rows = source_rows("research/opus2/recommended_d50.csv")
    rec = {row["sid"]: row for row in rows}
    _, rows = source_rows("research/opus2/test_d50_estimates.csv")
    raw = {row["sid"]: row for row in rows}
    return soil_ids, candidates, donors, rec, raw


def truncated_normal(rng, center, sd, low, high, n):
    lower = ndtr((low - center) / sd)
    upper = ndtr((high - center) / sd)
    return center + sd * ndtri(lower + (upper - lower) * rng.random(n))


def odds_shift(fraction, shift):
    return expit(logit(np.clip(fraction, 1e-9, 1 - 1e-9)) + shift)


def fine_sieves(rng, fines, profile, no_hydro):
    """Draw a common shift of the conditional fine CDF and a lab-reporting atom."""
    n = len(fines)
    no_analysis = rng.random(n) < no_hydro
    fine_ratio = odds_shift(profile, .50 * rng.normal(size=(n, 1)))
    return np.where(no_analysis[:, None], 0, fines[:, None] * fine_ratio)


def lognormal_band(log_sizes, log_location, sigma):
    z = (log_sizes - log_location) / sigma
    cdf = ndtr(z)
    survival = ndtr(-z)
    # Work in survival coordinates when the lower anchor is far into the CDF tail.
    delta = np.where(z[:, :1] > 0, survival[:, :1] - survival, cdf - cdf[:, :1])
    return delta[:, 1:-1] / np.maximum(delta[:, -1:], np.finfo(float).tiny)


def sand_middle(d50, sigma, fines, passing2):
    """Set the full-curve d50 via the sand component location and both anchors."""
    log_d = np.log10(d50)
    location_lo, location_hi = log_d - 1.0, log_d + 1.0
    q50 = (50 - fines) / (passing2 - fines)
    anchor_log = np.column_stack((np.full(len(d50), np.log10(.063)), log_d,
                                  np.full(len(d50), np.log10(2))))
    for _ in range(23):
        mid = (location_lo + location_hi) / 2
        q = lognormal_band(anchor_log, mid[:, None], sigma[:, None])[:, 0]
        too_fine = q > q50
        location_lo = np.where(too_fine, mid, location_lo)
        location_hi = np.where(too_fine, location_hi, mid)
    location = ((location_lo + location_hi) / 2)[:, None]
    q = lognormal_band(np.log10(MM[3:7]), location, sigma[:, None])
    return fines[:, None] + (passing2 - fines)[:, None] * q


def sample_sand(rng, name, rec, raw, tail_refs, common, settings):
    shared_o, shared_visual, shared_sorting, shared_fines, shared_gravel, s1_world = common
    n = len(shared_o)
    vlow, vhigh, inflation, fine_center, fine_sd = SAND[name]
    o_site_sd = np.log(1.23) * inflation
    v_site_sd = .38 if name == "KK 9-4" else .32
    # Correlated errors from looking at the same photos and using SandSnap.
    o_shared_sd, v_shared_sd = np.log(1.11), .08
    rho_site, rho_shared = .40, .50
    o_var = o_site_sd**2 + o_shared_sd**2
    v_var = v_site_sd**2 + v_shared_sd**2
    cov = rho_site * o_site_sd * v_site_sd + rho_shared * o_shared_sd * v_shared_sd
    visual_weight = np.clip((o_var - cov) / (o_var + v_var - 2 * cov), 0, .50)
    if settings.visual_weight is not None:
        visual_weight = settings.visual_weight
    o_error = rng.normal(size=n)
    v_error = rho_site * o_error + np.sqrt(1 - rho_site**2) * rng.normal(size=n)
    log_o = np.log(float(raw["O"])) + o_site_sd * o_error + o_shared_sd * shared_o
    log_v = np.log(np.sqrt(vlow * vhigh)) + v_site_sd * v_error + v_shared_sd * shared_visual
    log_d50 = (1 - visual_weight) * log_o + visual_weight * log_v
    # S1 enters only a sensitivity world. Its failures were correlated across sands.
    log_s1 = np.log(float(rec["d50_S1"])) + .16 * shared_o + np.log(1.28) * o_error
    d50 = np.clip(np.exp(np.where(s1_world, log_s1, log_d50)), .095, 1.15)

    prior_sd = .055
    sigma_site, sigma_shared = .031, .022
    like_var = sigma_site**2 + sigma_shared**2
    sigma_weight = prior_sd**2 / (prior_sd**2 + like_var)
    posterior_var = sigma_weight * like_var
    sigma_center = .22 + sigma_weight * (float(rec["sig_rec"]) - .22)
    common_sd = sigma_weight * sigma_shared
    sigma = np.clip(sigma_center + settings.sand_width_shift + common_sd * shared_sorting
                    + np.sqrt(posterior_var - common_sd**2) * rng.normal(size=n), .09, .43)

    fines = np.clip(fine_center * settings.sand_fines_multiplier
                    * np.exp(fine_sd * rng.normal(size=n) + .14 * shared_fines), .12, 18)
    no_hydro = .15 + .70 * expit((5.1 - fines) / 1.0)
    below = fine_sieves(rng, fines, np.array([.055, .17, .42]), no_hydro)

    profile = tail_refs[rng.choice(3, size=n, p=[.20, .50, .30])]
    retained = np.clip((100 - profile)
                       * np.exp(.47 * rng.normal(size=(n, 1)) + .12 * shared_gravel[:, None]), 0, 22)
    tail = 100 - retained
    middle = sand_middle(d50, sigma, fines, tail[:, 0])
    curve = np.column_stack((below, fines, middle, tail, np.full((n, 2), 100)))
    latents = {"log d50": np.log(d50), "sigma": sigma, "fines": fines, "F2": tail[:, 0]}
    return curve, latents, float(visual_weight)


def sample_audorfring(rng, fable1, fable2, sandfix, n, settings):
    # Fable's rounds share a review lineage. The blind review gets equal branch mass.
    till = rng.random(n) < settings.till_probability
    till_refs = np.array([fable2, FABLE3_AUD, BLIND["Audorfring"]])
    alternative = np.array([sandfix, fable1])
    ref = np.where(till[:, None],
                   till_refs[rng.choice(3, n, p=[.25, .25, .50])],
                   alternative[rng.choice(2, n, p=[.60, .40])])
    cohesion, gravel, sand_shape, fine_shape = rng.normal(size=(4, n))
    fines = 100 * odds_shift(ref[:, 3] / 100, .50 * cohesion)
    f2_ref = (ref[:, 6] - ref[:, 3]) / (100 - ref[:, 3])
    f2 = fines + (100 - fines) * odds_shift(f2_ref, .24 * cohesion + .54 * gravel)
    f20_ref = (ref[:, 8] - ref[:, 6]) / (100 - ref[:, 6])
    f20 = f2 + (100 - f2) * odds_shift(f20_ref, .10 * cohesion + .42 * gravel)
    f63_ref = (ref[:, 7] - ref[:, 6]) / (ref[:, 8] - ref[:, 6])
    f6_3 = f2 + (f20 - f2) * odds_shift(f63_ref, .36 * rng.normal(size=n))
    band_ref = (ref[:, 4:6] - ref[:, 3:4]) / (ref[:, 6:7] - ref[:, 3:4])
    band = odds_shift(band_ref, (.20 * cohesion + .44 * sand_shape)[:, None])
    middle = fines[:, None] + (f2 - fines)[:, None] * band
    ratios = ref[:, :3] / ref[:, 3:4]
    below = fines[:, None] * odds_shift(ratios, (.18 * cohesion + .52 * fine_shape)[:, None])
    curve = np.column_stack((below, fines, middle, f2, f6_3, f20, np.full((n, 2), 100)))
    return curve, {"till": till.astype(int), "fines": fines, "F2": f2, "F20": f20}


def coarse_20(rng, name, n, settings):
    """One mask-data likelihood, represented by alternative mass conversions."""
    grid = np.linspace(.025, 99.975, 2000)
    area_sd = 3.80 * settings.coarse_transfer
    thin_sd = 6.45 * (1 + .4 * (settings.coarse_transfer - 1))
    area_ll = np.exp(-np.abs(grid - CORRECTED_AREA_20[name]) / area_sd) / (2 * area_sd)
    thin_ll = np.exp(-np.abs(grid - THIN[name][2]) / thin_sd) / (2 * thin_sd)
    # Broad blind visual range, tempered further for shared images.
    visual = np.exp(-.5 * ((grid - BLIND[name][8]) / 14)**2)
    mass = (.62 * area_ll + .38 * thin_ll) * visual
    cumulative = np.cumsum(mass) - .5 * mass
    cumulative /= np.sum(mass)
    return np.interp(rng.random(n), cumulative, grid)


def weibull_fraction(shape, rate):
    d = MM[3:9] / 20
    cdf = -np.expm1(-rate[..., None] * d**shape[..., None])
    return (cdf[..., 1:-1] - cdf[..., :1]) / (cdf[..., -1:] - cdf[..., :1])


def coarse_profiles(name, fable2):
    blind = np.array(BLIND[name])
    thin2, thin6, thin20, _ = THIN[name]
    thin = fable2.copy()
    thin[4:6] = (thin2 - thin[3]) * (thin[4:6] - thin[3]) / (thin[6] - thin[3]) + thin[3]
    thin[6:9] = thin2, thin6, thin20
    profiles = np.array([blind, fable2, thin])
    anchors = profiles[:, 8] - profiles[:, 3]
    q = (profiles[:, 4:8] - profiles[:, 3:4]) / anchors[:, None]
    rate = -np.log1p(-anchors / (100 - profiles[:, 3]))
    slopes = np.array([
        minimize_scalar(lambda k: np.sum(np.abs(weibull_fraction(np.array(k), r) - target)),
                        method="bounded", bounds=(.1, 2.5)).x
        for r, target in zip(rate, q)
    ])
    return profiles, q, slopes


def sample_gravel(rng, name, fable2, n, settings):
    munster = name == "Münster"
    probabilities = [.38, .32, .30] if munster else [.40, .40, .20]
    profiles, fraction_ref, slopes = coarse_profiles(name, fable2)
    ref = rng.choice(3, n, p=probabilities)
    f20 = coarse_20(rng, name, n, settings)
    f20_ref = 26 if munster else 63
    fine_center, fine_sd = (1.7, .68) if munster else (5.8, .43)
    fines = fine_center * np.exp(fine_sd * rng.normal(size=n) + .006 * (f20 - f20_ref))
    fines = np.clip(fines, .10, .55 * f20)
    no_hydro = .10 + (.65 if munster else .35) * expit((5.1 - fines) / 1.1)
    below = fine_sieves(rng, fines, profiles[ref, :3] / profiles[ref, 3:4], no_hydro)

    shape_tilt = rng.normal(size=n)
    shape = slopes[ref] * np.exp(.24 * shape_tilt)
    rate = -np.log1p(-(f20 - fines) / (100 - fines))
    q = weibull_fraction(shape, rate)
    empirical = odds_shift(fraction_ref[ref], (-.48 * shape_tilt)[:, None])
    q = np.where((rng.random(n) < .70)[:, None], q, empirical)
    q = odds_shift(q, .17 * rng.normal(size=(n, 1)))
    middle = fines[:, None] + (f20 - fines)[:, None] * q

    if munster:
        # Edge-corrected area, thin layer, and a pooled visual/ruler reading.
        sources = rng.choice(3, n, p=[.32, .23, .45])
        centers = np.array([81.71, 77.01, 78.5])[sources]
        sigmas = np.array([8.5, 10, 10.5])[sources]
        f63 = truncated_normal(rng, centers + .27 * (f20 - f20_ref), sigmas, f20, 100, n)
    else:
        f63 = np.full(n, 100.0)
    curve = np.column_stack((below, fines, middle, f20, f63, np.full(n, 100)))
    return curve, {"F20": f20, "F63": f63, "fines": fines, "F2": middle[:, 2]}


def generate(inputs, n, seed, settings):
    soil_ids, candidates, donors, recommended, raw = inputs
    opus1, fable1, fable2 = donors
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(5, n))
    shared_visual = .50 * shared[0] + np.sqrt(.75) * shared[1]
    common = (shared[0], shared_visual, *shared[2:5], rng.random(n) < settings.s1_probability)
    curves = np.empty((n, len(soil_ids), len(SIEVES)))
    state = {}
    weights = {}
    for i, soil in enumerate(soil_ids):
        name = SHORT[soil]
        if name in SAND:
            tails = np.array([opus1[i, 6:9], fable1[i, 6:9], GEMINI_TAIL[name]])
            curves[:, i], state[name], weights[name] = sample_sand(
                rng, name, recommended[soil], raw[soil], tails, common, settings
            )
            state[name]["shared O bias"] = np.log(1.11) * shared[0]
        elif name == "Audorfring":
            curves[:, i], state[name] = sample_audorfring(
                rng, fable1[i], fable2[i], candidates["sandfix"][i], n, settings
            )
        else:
            curves[:, i], state[name] = sample_gravel(rng, name, fable2[i], n, settings)
    check_curves(curves)
    return curves, state, weights


def weighted_errors(curves, decision):
    return np.abs(curves[..., :10] - decision[..., :10]) * WEIGHTS


def markdown(columns, rows):
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        print("| " + " | ".join(str(value) for value in row) + " |")
    print()


def interval(draws, digits=2):
    lo, hi = np.quantile(draws, [.10, .90])
    return f"{lo:.{digits}f}–{hi:.{digits}f}"


def report_risks(names, fit, evaluation, decisions):
    risks = {label: weighted_errors(evaluation, action).sum(axis=-1)
             for label, action in decisions.items()}
    base = risks["Bayes"]
    print("## Expected EMD\n")
    rows = []
    for label, risk in risks.items():
        avg = risk.mean(axis=1)
        paired = (risk - base).mean(axis=1)
        se = paired.std(ddof=1) / np.sqrt(len(paired))
        win = "—" if label == "Bayes" else f"{np.mean(paired > 0):.0%}"
        rows.append((label, f"{avg.mean():.3f}", interval(avg), f"{paired.mean():+.3f}",
                     f"{se:.3f}", interval(paired), win))
    markdown(["Curve", "Mean EMD", "EMD p10–p90", "Excess vs Bayes", "Paired MC SE",
              "Excess p10–p90", "P(Bayes lower loss)"], rows)

    header = ["Soil", *decisions]
    rows = [[name, *(f"{r[:, i].mean():.2f}" for r in risks.values())]
            for i, name in enumerate(names)]
    sand = [name in SAND for name in names]
    for group, choose in [("Seven sands", sand), ("Three other soils", np.logical_not(sand))]:
        rows.append([group, *(f"{r[:, choose].mean():.2f}" for r in risks.values())])
    markdown(header, rows)
    v3_gain = (risks["v3"] - base).mean(axis=0)
    sorted_gain = np.sort(v3_gain)
    print(f"The expected v3 minus Bayes gap across all possible seven-soil subsets ranges "
          f"from {sorted_gain[:7].mean():.3f} to {sorted_gain[-7:].mean():.3f} EMD.\n")

    loss = weighted_errors(evaluation, decisions["Bayes"]).mean(axis=0)
    excess = weighted_errors(evaluation, decisions["v3"]).mean(axis=0) - loss
    print("## Loss by soil and sieve\n")
    rows = [[name, *(f"{value:.2f}" for value in loss[i])] for i, name in enumerate(names)]
    rows.append(["Mean per soil", *(f"{value:.2f}" for value in loss.mean(axis=0))])
    markdown(["Soil", *SIEVES[:10]], rows)
    print("### Largest remaining individual decisions\n")
    rows = [(names[i], SIEVES[j], f"{loss[i, j]:.2f}", f"{excess[i, j]:+.2f}")
            for i, j in zip(*np.unravel_index(np.argsort(loss, axis=None)[-12:][::-1], loss.shape))]
    markdown(["Soil", "Sieve (mm)", "Bayes expected loss", "v3 excess"], rows)
    print("### Largest expected gains from changing v3\n")
    rows = [(names[i], SIEVES[j], f"{decisions['v3'][i, j]:.2f}",
             f"{decisions['Bayes'][i, j]:.2f}", f"{excess[i, j]:+.2f}")
            for i, j in zip(*np.unravel_index(np.argsort(excess, axis=None)[-8:][::-1], loss.shape))]
    markdown(["Soil", "Sieve (mm)", "v3 passing %", "Bayes passing %", "v3 excess"], rows)

    print("## Predictive curves by sieve\n")
    lo, hi = np.quantile(fit, [.10, .90], axis=0)
    rows = [[name, *(f"{med:.1f} [{a:.1f}, {b:.1f}]"
                     for med, a, b in zip(decisions["Bayes"][i], lo[i], hi[i]))]
            for i, name in enumerate(names)]
    markdown(["Soil", *SIEVES], rows)


def signal_value(fit, evaluate, fixed, fit_signals, eval_signals, bins):
    """Held-out Monte Carlo value of observing signals coarsened into quantile bins."""
    fit_group = np.zeros(len(fit), dtype=int)
    eval_group = np.zeros(len(evaluate), dtype=int)
    for train, test, count in zip(fit_signals, eval_signals, bins):
        if count is None:
            fit_bin, eval_bin, radix = train.astype(int), test.astype(int), 2
        else:
            splits = np.unique(np.quantile(train, np.arange(1, count) / count))
            fit_bin = np.searchsorted(splits, train)
            eval_bin = np.searchsorted(splits, test)
            radix = len(splits) + 1
        fit_group = fit_group * radix + fit_bin
        eval_group = eval_group * radix + eval_bin
    updated = np.repeat(fixed[None, :], len(evaluate), axis=0)
    for group in np.unique(fit_group):
        rows = fit_group == group
        if rows.sum() >= 25:
            updated[eval_group == group] = np.median(fit[rows], axis=0)
    return (weighted_errors(evaluate, fixed) - weighted_errors(evaluate, updated)).sum(1).mean()


def report_information(names, fit, evaluation, base, fit_state, eval_state):
    print("## Value of additional evidence\n")
    rng = np.random.default_rng(SEED + 11)
    sands = [name for name in names if name in SAND]
    # Noise levels are hypothetical measurement accuracies, in signal units.
    tests = [
        ("Sand d50 per soil", [(name, [("log d50", 18, np.log(1.10))]) for name in sands]),
        ("Sand sorting per soil", [(name, [("sigma", 16, .025)]) for name in sands]),
        ("Shared O scale bias", [(name, [("shared O bias", 16, .05)]) for name in sands]),
        ("Sand fines per soil", [(name, [("fines", 16, 1.5)]) for name in sands]),
        ("Sand gravel tail F(2)", [(name, [("F2", 16, 1.5)]) for name in sands]),
        ("Audorfring material regime", [("Audorfring", [("till", None, .10)])]),
        ("Audorfring regime and matrix", [("Audorfring", [("till", None, .10),
                                                         ("fines", 6, 7), ("F2", 6, 8)])]),
        ("Audorfring fines alone", [("Audorfring", [("fines", 18, 7)])]),
        ("Münster and Lidl coarse anchors", [("Münster", [("F20", 8, 6), ("F63", 8, 7)]),
                                             ("Lidl", [("F20", 16, 6)])]),
        ("Münster and Lidl matrix", [(name, [("fines", 7, 2.5), ("F2", 9, 6)])
                                     for name in ("Münster", "Lidl")]),
    ]
    summaries = []
    for label, soil_signals in tests:
        ideal = noisy = 0.0
        for name, signals in soil_signals:
            i = names.index(name)
            a = [fit_state[name][signal] for signal, _, _ in signals]
            b = [eval_state[name][signal] for signal, _, _ in signals]
            counts = [bins for _, bins, _ in signals]
            aa, bb = [], []
            for train, test, (_, bins, noise) in zip(a, b, signals):
                if bins is None:
                    aa.append(train ^ (rng.random(len(train)) < noise))
                    bb.append(test ^ (rng.random(len(test)) < noise))
                else:
                    aa.append(train + rng.normal(0, noise, len(train)))
                    bb.append(test + rng.normal(0, noise, len(test)))
            args = (fit[:, i], evaluation[:, i], base[i])
            ideal += signal_value(*args, a, b, counts)
            noisy += signal_value(*args, aa, bb, counts)
        summaries.append((label, ideal / len(names), noisy / len(names)))
    markdown(["Signal", "Near-exact signal gain", "Noisy signal gain"],
             [(label, f"{a:.3f}", f"{b:.3f}")
              for label, a, b in sorted(summaries, key=lambda row: -row[2])])


def report_sensitivity(inputs, decisions):
    print("## Sensitivity to evidence weights and curve assumptions\n")
    base = Assumptions()
    scenarios = {
        "Base (30k-draw recheck)": base,
        "O only for sand size": replace(base, visual_weight=0.0),
        "50% visual weight for sand size": replace(base, visual_weight=.50),
        "Sand log10 widths +0.035": replace(base, sand_width_shift=.035),
        "Sand fines ×1.5": replace(base, sand_fines_multiplier=1.50),
        "S1-like sand scale in 10% of worlds": replace(base, s1_probability=.10),
        "Audorfring clod regime 65%": replace(base, till_probability=.65),
        "Audorfring clod regime 95%": replace(base, till_probability=.95),
        "Coarse 20 mm map at uninflated scale": replace(base, coarse_transfer=1.0),
    }
    rows = []
    for label, settings in scenarios.items():
        truth, _, _ = generate(inputs, 30000, SEED + 7, settings)
        model_median = np.median(truth, axis=0)
        optimum = weighted_errors(truth, model_median).sum(axis=-1).mean()
        values = [weighted_errors(truth, decision).sum(axis=-1).mean()
                  for decision in decisions.values()]
        rows.append([label, *(f"{value:.3f}" for value in values), f"{optimum:.3f}"])
    markdown(["Assumptions", *decisions, "Scenario median"], rows)


def write_candidate(soil_ids, decision):
    check_curves(decision)
    out = OUT / "candidate_bayes.csv"
    stage = out.with_suffix(".csv.tmp")
    with stage.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for soil, row in zip(soil_ids, decision):
            writer.writerow([soil, *(f"{x:.4f}" for x in row)])
    try:
        np.testing.assert_array_equal(curves_from(stage.relative_to(ROOT), soil_ids), decision)
        stage.replace(out)
    finally:
        if stage.exists():
            stage.unlink()


def main():
    inputs = input_data()
    soil_ids, comparators, _, _, _ = inputs
    names = [SHORT[soil] for soil in soil_ids]
    fit, fit_state, weights = generate(inputs, DRAWS, SEED, Assumptions())
    evaluation, eval_state, _ = generate(inputs, DRAWS, SEED + 1, Assumptions())
    bayes = np.round(np.median(fit, axis=0), 4)
    check_curves(bayes)
    assert np.isclose(WEIGHTS.sum(), 5) and np.all(WEIGHTS > 0)
    assert weighted_errors(bayes, bayes).sum() == 0
    for index in range(10):
        pulse = np.zeros_like(bayes)
        pulse[:, index] = 1
        k = math.log10(MM[index + 1] / MM[index])
        assert np.allclose(weighted_errors(bayes, bayes + pulse).sum(axis=1), k)
    decisions = {"Bayes": bayes, **comparators}
    report_risks(names, fit, evaluation, decisions)
    print("### Sand size and sorting uncertainty\n")
    markdown(["Soil", "Visual log-size weight", "d50 median (mm)", "d50 p10–p90",
              "Log10 sigma median", "Sigma p10–p90"],
             [(name, f"{weights[name]:.2f}", f"{np.median(np.exp(fit_state[name]['log d50'])):.3f}",
               interval(np.exp(fit_state[name]["log d50"]), 3),
               f"{np.median(fit_state[name]['sigma']):.3f}", interval(fit_state[name]["sigma"], 3))
              for name in names if name in weights])
    report_information(names, fit, evaluation, bayes, fit_state, eval_state)
    report_sensitivity(inputs, decisions)
    write_candidate(soil_ids, bayes)


if __name__ == "__main__":
    main()

