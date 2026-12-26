"""Fit the experimental Qwen4 draft gate offline from paired, verified probes."""

import math
import random
from statistics import fmean, median
from typing import NamedTuple

FEATURES = 8
SWITCH_SECONDS = 0.0004
RIDGE = 20.0
STEPS = 80


def examples(lines, trace, *, single=False):
    # Each label prices the two proposals at the same generated offset.
    # Pool times by width within the prompt to damp submission jitter.
    tokens = len(trace) + 1
    min_room = 2 if single else 3
    rows, prices = [], {}
    end = 2
    for line in lines:
        _, offset, width, span, seconds, *values = line.split()
        at, width, span, seconds = int(offset), int(width), int(span), float(seconds)
        x = list(map(float, values))
        if (not end <= at <= tokens - min_room or not 1 <= span <= width <= min(8, tokens - at)
                or len(x) != FEATURES or not all(map(math.isfinite, x))
                or not 0 < seconds < math.inf):
            raise ValueError("invalid DFlash2 training example")
        end = at + span
        rows.append((at, width, span, x))
        prices.setdefault(width, []).append(seconds)
    price = {w: median(times) for w, times in prices.items()}
    if single:
        for i, (at, kind, width, span, _, sec) in enumerate(trace, 1):
            if (at, kind, width, span) != (i, "s", 1, 1) or not 0 < sec < math.inf:
                raise ValueError("expected a dense single-row trace")
    route, size = ("s", 1) if single else ("m", 3)
    alternate = median(sec for _, kind, width, _, _, sec in trace if kind == route and width == size)
    result = []
    for at, width, span, x in rows:
        offset, kind, w, alt_span, exact, _ = trace[at - 1]
        if offset != at or kind != route or w != size:
            raise ValueError("missing alternate draft label")
        result.append((x, span, price[width], alt_span, alternate, exact))
    return result


class _Probe(NamedTuple):
    features: list[float]
    advantage: float
    saving: float
    exact: bool


def _switch_cost(single):
    # Single rows keep DFlash2 resident and do not switch draft heads.
    return 0.0 if single else SWITCH_SECONDS


def _probe(row, single=False):
    x, d_span, d_seconds, alt_span, alt_seconds, exact = row
    if (len(x) != FEATURES or type(exact) is not bool
            or any(type(n) is not int or n <= 0 for n in (d_span, alt_span))
            or (single and alt_span != 1)
            or any(type(v) not in (float, int) or not math.isfinite(v)
                   for v in (*x, d_seconds, alt_seconds))
            or d_seconds <= 0 or alt_seconds <= 0):
        raise ValueError("invalid paired draft probe")
    d = d_seconds / d_span
    cost = alt_seconds + _switch_cost(single)
    alt = cost / alt_span
    # Symmetric relative advantage limits the influence of timing outliers.
    # A divergent proposal gets the worst target and vetoes a calibration switch.
    advantage = (d - alt) / max(d, alt) if exact else -1.0
    saving = (d - alt) * alt_span if exact else -cost
    if not math.isfinite(saving):
        raise ValueError("nonfinite draft saving")
    return _Probe(x, advantage, saving, exact)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _ridge(z, targets):
    mean = fmean(targets)
    y = [value - mean for value in targets]
    # The regularized Gram matrix is positive definite even for constant or
    # duplicated signals. Solve the small augmented system by elimination.
    system = [[_dot(a, b) for b in z] + [_dot(a, y)] for a in z]
    for i, row in enumerate(system):
        row[i] += RIDGE
    for i, row in enumerate(system):
        pivot = [v / row[i] for v in row]
        for j, other in enumerate(system):
            if i != j:
                system[j] = [v - other[i] * w for v, w in zip(other, pivot)]
        system[i] = pivot
    return [mean, *(row[-1] for row in system)]


def _train(probes):
    columns = list(zip(*(row.features for row in probes)))
    centers = list(map(fmean, columns))
    z, scales = [], []
    for column, center in zip(columns, centers):
        centered = [v - center for v in column]
        scale = math.sqrt(_dot(centered, centered) / len(probes) + 1e-8)
        scales.append(scale)
        z.append([v / scale for v in centered])
    initial = _ridge(z, [row.advantage for row in probes])

    # Maximize expected seconds saved with sigmoid selection. Normalize by
    # mean absolute saving and penalize movement away from the ridge fit.
    unit = fmean(abs(row.saving) for row in probes) or 1.0
    gains = [row.saving / unit for row in probes]
    design = [[1.0] * len(probes), *z]
    rows = list(zip(*design))
    weights = initial
    for _ in range(STEPS):
        gradient = []
        for x, gain in zip(rows, gains):
            e = math.exp(-abs(_dot(x, weights)))
            gradient.append(gain * e / (1 + e)**2)  # sigmoid derivative
        weights = [w + 0.25 * (_dot(col, gradient) / len(probes) - 0.02 * (w - base))
                   for w, base, col in zip(weights, initial, design)]
    slopes = [w / scale for w, scale in zip(weights[1:], scales)]
    return [weights[0] - _dot(centers, slopes), *slopes]


def fit(train, calibration, *, single=False):
    """Return raw [bias, *slopes] for a strict positive switch decision and metrics.

    Supply prompt-disjoint groups of (features, DFlash2 span, DFlash2 seconds,
    alternate span, alternate seconds, exact). The alternate is a single
    target row when single=True and depth-two MTP otherwise.
    """
    if not train or not calibration:
        raise ValueError("need both training and calibration probes")
    weights = _train([_probe(row, single) for row in train])
    probes = [_probe(row, single) for row in calibration]
    scores = [weights[0] + _dot(weights[1:], row.features) for row in probes]
    if not all(map(math.isfinite, [*weights, *scores])):
        raise ValueError("nonfinite draft fit")

    # Fit P(exact and faster) by binary log loss on the held-out scores.
    margins = [s if row.saving > 0 else -s for s, row in zip(scores, probes)]

    def loss(temperature):
        return fmean(max(0, -v) + math.log1p(math.exp(-abs(v)))
                     for v in (m / temperature for m in margins))

    temperature = min((0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0), key=loss)
    # Prefer fewer switches on ties. Savings extrapolate DFlash2 cost per
    # ID over each alternate span and are only an offline calibration estimate.
    best = 0.0
    threshold = None
    selected = wins = 0
    policy = [-1.0] + [0.0] * FEATURES
    for p in (0.99, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.51):
        cutoff = temperature * math.log(p / (1 - p))
        chosen = [row for row, score in zip(probes, scores) if score > cutoff]
        saving = sum(row.saving for row in chosen)
        if saving > best and all(row.exact for row in chosen):
            best = saving
            threshold = p
            selected = len(chosen)
            wins = sum(row.saving > 0 for row in chosen)
            policy = [weights[0] - cutoff, *weights[1:]]
    return policy, dict(train=len(train), calibration=len(probes),
                        switch_seconds=_switch_cost(single), ridge=RIDGE,
                        raw_weights=weights, optimizer_steps=STEPS,
                        temperature=temperature, log_loss=loss(temperature),
                        threshold=threshold, fallback=threshold is None,
                        selected=selected, wins=wins, estimated_seconds_saved=best)


def control(weights, groups, *, single=False):
    """Compare an exported gate with matched random choices on fresh prompts."""
    if len(weights) != FEATURES + 1 or not all(map(math.isfinite, weights)):
        raise ValueError("invalid control weights")
    seed, draws = 42, 1000
    rng = random.Random(seed)
    selected, strata = [], []
    for group in groups:
        probes = [_probe(row, single) for row in group]
        chosen = [row for row in probes if weights[0] + _dot(weights[1:], row.features) > 0]
        selected.extend(chosen)
        strata.append(([row.saving for row in probes], len(chosen)))
    saving = math.fsum(row.saving for row in selected)
    samples = [math.fsum(s for pool, count in strata for s in rng.sample(pool, count))
               for _ in range(draws)]
    # Count ties and include the observed policy in the Monte Carlo tail.
    return dict(rows=sum(len(pool) for pool, _ in strata), selected=len(selected),
                wins=sum(row.saving > 0 for row in selected),
                inexact=sum(not row.exact for row in selected),
                saving_s=saving, random_mean_s=fmean(samples),
                random_p_ge=(1 + sum(s >= saving for s in samples)) / (draws + 1),
                seed=seed, draws=draws)
