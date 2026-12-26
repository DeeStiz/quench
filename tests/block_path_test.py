"""Compare the offline block optimizer with exhaustive path enumeration."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from block_path import Edge, blocks, plans, solve  # noqa: E402


def paths(start, tokens, edges):
    if start == tokens:
        yield []
    for edge in edges:
        if edge.start == start:
            for rest in paths(edge.stop, tokens, edges):
                yield [edge, *rest]


def score(path, penalty):
    switches = sum(a.kind != b.kind for a, b in zip(path, path[1:]))
    return sum(e.seconds for e in path) + switches * penalty, switches


class BlockPathTest(unittest.TestCase):
    def test_global_choice(self):
        short = Edge(1, 2, "plain", 1)
        jump = Edge(2, 5, "draft", 1)
        long = Edge(1, 4, "draft", 2)
        tail = Edge(4, 5, "draft", 3)
        edges = [jump, tail, long, short]
        self.assertEqual(solve(5, edges), (2, [short, jump]))
        self.assertEqual(solve(5, edges, 3), (5, [long, tail]))

    def test_keep_alternative_arrivals(self):
        a, b, c = Edge(1, 2, "a", 1), Edge(1, 2, "b", 2), Edge(2, 3, "b", 1)
        self.assertEqual(solve(3, [a, b, c], 4), (3, [b, c]))
        self.assertEqual(solve(1, []), (0, []))

    def test_exhaustive(self):
        rng = random.Random(17)
        for tokens in range(2, 9):
            edges = [Edge(i, i + 1, "plain", 2) for i in range(1, tokens)]
            for i in range(1, tokens):
                for kind in ("copy", "draft"):
                    edges.append(Edge(i, rng.randint(i + 1, tokens), kind, rng.randint(1, 4)))
            rng.shuffle(edges)
            possible = list(paths(1, tokens, edges))
            for penalty in (0, 0.5, 3):
                seconds, path = solve(tokens, iter(edges), penalty)
                self.assertIn(path, possible)
                self.assertEqual((seconds, score(path, penalty)[1]), min(score(p, penalty) for p in possible))

    def test_invalid(self):
        for tokens in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                solve(tokens, [])
        valid = Edge(1, 3, "copy", 1)
        for value in (-1, float("nan"), float("inf"), True, "1"):
            with self.assertRaises(ValueError):
                solve(3, [valid], value)
            with self.assertRaises(ValueError):
                solve(3, [valid, valid._replace(seconds=value)])
        for start, stop in ((0, 3), (1, 4), (2, 2), (2, 1), (1.0, 3), (1, 3.0), (True, 3)):
            with self.assertRaises(ValueError):
                solve(3, [valid, Edge(start, stop, "copy", 1)])
        for edge in (valid._replace(seconds=0), valid._replace(kind=""), valid._replace(stop=2)):
            with self.assertRaises(ValueError):
                solve(3, [edge])



class TraceTests(unittest.TestCase):
    def test_dense(self):
        rows = ["block 1 d 3 2 1 0.02", "block 2 d 2 1 0 0.01", "block 3 s 1 1 1 0.01"]
        self.assertEqual(len(blocks(rows, 4, True)), 3)
        with self.assertRaises(ValueError):
            blocks(rows, 4, False)
        for bad in ("block 1 d 4 1 1 0.1", "block 1 d 3 0 1 0.1", "block 1 d 3 2 1 nan",
                    "block 1 d 3 2 1 0", "block 2 d 2 2 1 0.1"):
            with self.assertRaises(ValueError):
                blocks([bad, *rows[1:]], 4, True)
        with self.assertRaises(ValueError):
            blocks(rows[:-1], 4, True)

    def test_policy(self):
        # A cheap mismatch must not win. Paths can never split a block.
        stock = blocks(["block 1 d 3 3 1 0.02"], 4, False)
        alt = blocks(["block 1 m 3 3 0 0.001"], 4, False)
        self.assertEqual(plans(4, [stock, alt])["mixed"]["relative"], 1)
        with self.assertRaises(ValueError):
            plans(4, [alt, stock])
        alt = blocks(["block 1 m 3 3 1 0.01"], 4, False)
        result = plans(4, [stock, alt])
        self.assertEqual(result["resident"]["plan"], "adaa")
        self.assertEqual(result["mixed"]["relative"], .5)
        self.assertEqual(result["mixed"]["plan"], "amaa")

    def test_replay_keeps_the_priced_width(self):
        stock = blocks(["block 1 d 4 2 1 .02", "block 3 d 2 2 1 .01"], 5, False)
        other = blocks(["block 1 d 3 2 1 .01", "block 3 d 2 2 1 .01"], 5, False)
        best = plans(5, [stock, other])["resident"]
        self.assertEqual(best["widths"], [0, 3, 0, 2, 0])
        self.assertEqual(best["plan"], "adada")


if __name__ == "__main__":
    unittest.main()
