"""Find a minimum-time sequence of verified decode blocks offline."""

import math
from sys import float_info
from typing import NamedTuple


class Edge(NamedTuple):
    """One strategy's verified output at token offsets [start, stop)."""

    start: int
    stop: int
    kind: str
    seconds: float
    width: int = 1


class _Path(NamedTuple):
    seconds: float
    switches: int
    edge: Edge | None
    previous: "_Path | None"


def _valid_time(value):
    return type(value) in (float, int) and 0 <= value <= float_info.max


def solve(tokens, edges, penalty=0.0):
    """Return total seconds and a cheapest path covering [1, tokens).

    Prefill supplies token zero. Each change of strategy costs penalty seconds.
    Only edges matching the reference continuation should be supplied.
    Equal costs favor fewer switches, then the first path encountered.
    """
    if type(tokens) is not int or tokens < 1:
        raise ValueError("expected a positive integer token count")
    if not _valid_time(penalty):
        raise ValueError("expected a finite nonnegative switch penalty")
    choices = list(edges)
    for edge in choices:
        if (not isinstance(edge, Edge) or type(edge.start) is not int or type(edge.stop) is not int
                or not 1 <= edge.start < edge.stop <= tokens
                or type(edge.width) is not int or edge.width < 1
                or not isinstance(edge.kind, str) or not edge.kind.strip()
                or not _valid_time(edge.seconds) or edge.seconds == 0):
            raise ValueError("invalid decode block")

    # The last strategy determines the next switch cost. Keep the best path
    # for each possible last strategy at each reachable token offset.
    best = {1: {None: _Path(0.0, 0, None, None)}}
    for edge in sorted(choices, key=lambda e: e.start):
        for kind, path in best.get(edge.start, {}).items():
            change = kind is not None and kind != edge.kind
            seconds = path.seconds + edge.seconds + (penalty if change else 0)
            if not math.isfinite(seconds):
                continue
            candidate = _Path(seconds, path.switches + change, edge, path)
            endings = best.setdefault(edge.stop, {})
            old = endings.get(edge.kind)
            if old is None or candidate[:2] < old[:2]:
                endings[edge.kind] = candidate

    if tokens not in best:
        raise ValueError("no finite path covers the continuation")
    path = min(best[tokens].values(), key=lambda p: p[:2])
    total = path.seconds
    blocks = []
    while path.edge is not None:
        blocks.append(path.edge)
        path = path.previous
    return total, blocks[::-1]


def blocks(lines, tokens, dense):
    """Validate complete per-offset probes or successive natural blocks."""
    expected = 1
    result = []
    for line in lines:
        if not line.startswith("block "):
            continue
        _, at, kind, width, span, matched, elapsed = line.split()
        at, width, span, elapsed = int(at), int(width), int(span), float(elapsed)
        if (at != expected or kind not in {"d", "m", "c", "b", "s", "p"}
                or not 1 <= span <= width <= tokens - at or not 0 < elapsed < math.inf
                or matched not in ("0", "1")):
            raise ValueError("invalid block trace")
        result.append((at, kind, width, span, matched == "1", elapsed))
        expected += 1 if dense else span
    if expected != tokens:
        raise ValueError("incomplete block trace")
    return result


def plans(tokens, traces):
    """Return optimal schedules and their cost relative to the stock path.

    d = DFlash2, c = copy, b = bulk, s = single row with the draft resident,
    m = MTP and p = standalone plain. Current copy/draft verification widths
    are retained. Only b edges actually observed on the reference are known.
    """
    from collections import defaultdict
    from statistics import median

    buckets = defaultdict(list)
    for trace in traces:
        for _, kind, width, _, _, seconds in trace:
            buckets[kind, width].append(seconds)
    # One price for a given strategy and width on this input. Never optimize
    # the measurement noise of one fast submission at a particular offset.
    prices = {key: median(samples) for key, samples in buckets.items()}
    if not all(row[4] for row in traces[0]):
        raise ValueError("stock trace disagrees with the reference")
    stock_cost = sum(prices[k, w] for _, k, w, *_ in traces[0])
    choices = [Edge(i, i + span, k, prices[k, w], w)
               for trace in traces for i, k, w, span, ok, _ in trace if ok]
    results = {}
    for name, allowed, penalty in (("resident", "dcsb", 0), ("mixed", "dcsbmp", 0),
                                   ("switch", "dcsbmp", .001)):
        cost, path = solve(tokens, (e for e in choices if e.kind in allowed), penalty)
        schedule = ["a"] * tokens
        widths = [0] * tokens
        for e in path:
            schedule[e.start] = e.kind
            widths[e.start] = e.width
        results[name] = dict(relative=cost / stock_cost, plan="".join(schedule), widths=widths,
                             switches=sum(a.kind != b.kind for a, b in zip(path, path[1:])))
    return results
