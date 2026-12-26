"""Fit greedy Qwen4 slot acceptance on complete eight-row verifications."""

import math

FEATURES = 8
RIDGE = 8.0


def _vector(values, size):
    return (isinstance(values, (list, tuple)) and len(values) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


def _features(conf):
    if not _vector(conf, 7) or not all(0 <= p <= 1 for p in conf):
        raise ValueError("expected seven slot probabilities")
    mean = sum(conf) / 7
    prefix = 0.0
    for i, p in enumerate(conf):
        q = max(1e-6, min(1 - 1e-6, 0.95 * p))
        yield (1.0, math.log(q / (1 - q)), p, p * p, i / 6, conf[0], prefix / i if i else p, mean)
        prefix += p


def _observations(blocks):
    if not blocks:
        raise ValueError("empty width sample")
    for conf, keep in blocks:
        if type(keep) is not int or not 0 <= keep <= 7:
            raise ValueError("invalid accepted prefix")
        # A rejected proposal ends the true prefix. Later slots have no label.
        for i, x in enumerate(_features(conf)):
            yield x, int(i < keep)
            if i == keep:
                break


def _sigmoid(logit):
    e = math.exp(-abs(logit))
    return (1.0 if logit >= 0 else e) / (1 + e)


def _dot(x, w):
    return sum(a * b for a, b in zip(x, w, strict=True))


def _train(rows):
    # Newton updates for sum of conditional log losses plus ridge on the
    # residual. Bound logit changes for confidently wrong initial guesses.
    w = [0.0] * FEATURES
    for _ in range(32):
        system = [[0.0] * FEATURES + [-RIDGE * v] for v in w]
        for j, row in enumerate(system):
            row[j] = RIDGE
        for x, hit in rows:
            p = _sigmoid(x[1] + _dot(x, w))
            for a, row in zip(x, system):
                row[-1] += (hit - p) * a
                factor = p * (1 - p) * a
                for j, b in enumerate(x):
                    row[j] += factor * b
        # Ridge makes the Hessian positive definite even for identical slots.
        for j, row in enumerate(system):
            pivot = [v / row[j] for v in row]
            for k, other in enumerate(system):
                if k != j:
                    system[k] = [v - other[j] * a for v, a in zip(other, pivot)]
            system[j] = pivot
        delta = [row[-1] for row in system]
        limit = max(abs(_dot(x, delta)) for x, _ in rows)
        step = 1 / max(1, limit)
        w = [v + step * d for v, d in zip(w, delta)]
        if limit < 1e-8:
            break
    return w


def fit(train, calibration):
    """Fit raw residuals and choose their scale on separate calibration prompts.

    Each item supplies seven confidences and the number of accepted drafts.
    Return unscaled coefficients and a report with mean loss per observed slot.
    """
    rows = list(_observations(train))
    held = list(_observations(calibration))
    weights = _train(rows)
    if not _vector(weights, FEATURES):
        raise ValueError("nonfinite width fit")

    def loss(scale):
        margins = [(1 - 2 * y) * (x[1] + scale * _dot(x, weights)) for x, y in held]
        return sum(max(0, m) + math.log1p(math.exp(-abs(m))) for m in margins) / len(held)

    losses = {s: loss(s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)}
    scale = min(losses, key=losses.get)
    return weights, dict(train=len(train), calibration=len(calibration), ridge=RIDGE,
                         train_slots=len(rows), calibration_slots=len(held), scale=scale,
                         baseline_loss=losses[0], raw_loss=losses[1], calibrated_loss=losses[scale])


def choose(conf, pre, weights, costs, penalty):
    """Replay the native greedy selector for one full eight-row opportunity."""
    if (type(pre) is not int or not 3 <= pre <= 8 or not _vector(weights, FEATURES)
            or not _vector(costs, 6) or min(costs) <= 0 or not _vector([penalty], 1) or penalty < 0):
        raise ValueError("invalid width policy")
    adjusted = any(weights)
    reach = expected = 1.0
    best, rate = 3, -1.0
    for width, x in enumerate(_features(conf), 2):
        reach *= _sigmoid(x[1] + _dot(x, weights)) if adjusted else 0.95 * x[2]
        expected += reach
        if width >= 3:
            cost = costs[width - 3] + (penalty if pre != width else 0.0)
            if expected / cost > rate:
                best, rate = width, expected / cost
    return best
