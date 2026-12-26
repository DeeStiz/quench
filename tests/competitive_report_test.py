"""Paired comparison checks without a model, a subprocess or a GPU."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_prefill import sha
from competitive_report import order_for, report


def fixture(rounds=3, competitor="mlx"):
    ids = [1, 2, 3, 4]
    plan = dict(rounds=rounds, tokens=3, competitor=competitor, max_slowdown=.05,
                require_match=False, ids=ids, prompt_sha256=sha(ids))
    rows = []
    for number in range(1, rounds + 1):
        for order, engine in enumerate(order_for(number, competitor), 1):
            result = dict(generated_ids=[5, 6, 7], decode_wall_s=4)
            row = dict(round=number, order=order, engine=engine, prompt_sha256=sha(ids),
                       thermal=[0, 0], pressure=[1, 1], swapout_delta=0, result=result)
            if engine == "llama":
                result.update(prompt_s=3)
            elif engine == "mlx":
                result.update(first_id_s=2)
            else:
                result.update(first_id_s=1, decode_wall_s=2, thermal=[0, 0])
                row["cold_result"] = dict(generated_ids=[5, 6, 7], first_id_s=10, decode_wall_s=20,
                                          thermal=[0, 0])
            rows.append(row)
    return plan, rows


class CompetitiveReportTest(unittest.TestCase):
    def test_rotation(self):
        orders = [order_for(n, "mlx") for n in range(1, 7)]
        self.assertEqual(len(set(orders)), 6)
        self.assertEqual(orders[0], ("baseline", "candidate", "mlx"))
        self.assertEqual(order_for(7, "mlx"), orders[0])
        self.assertEqual([o.index("baseline") < o.index("candidate") for o in orders], [True, False] * 3)
        for number, engine in ((0, "mlx"), (True, "mlx"), (1, "other")):
            with self.assertRaises(ValueError):
                order_for(number, engine)

    def test_warm_medians(self):
        got = report(*fixture())
        json.dumps(got, allow_nan=False)
        self.assertEqual((got["status"], got["eligible"], got["reasons"]), ("passed", 3, []))
        self.assertEqual(got["medians"]["candidate"], dict(first_s=1, decode_ids_s=1, total_s=3))
        self.assertEqual(got["candidate_over_competitor"], dict(first_s=.5, decode_s=.5, total_s=.5))
        llama = report(*fixture(competitor="llama"))
        self.assertEqual(llama["medians"]["llama"], dict(prompt_s=3, first_s=None, decode_ids_s=.5, total_s=None))
        self.assertEqual(llama["candidate_over_competitor"], dict(first_s=None, decode_s=.5, total_s=None))

    def test_paired_slowdown_despite_faster_unpaired_median(self):
        plan, rows = fixture()
        for row in rows:
            times = {"baseline": [1, 100, 1000], "candidate": [1.25, 125, 3]}
            if row["engine"] in times:
                t = times[row["engine"]][row["round"] - 1]
                row["result"].update(first_id_s=t, decode_wall_s=t)
        got = report(plan, rows)
        self.assertEqual(got["status"], "failed")
        self.assertEqual(got["candidate_over_baseline"], dict(first_s=1.25, decode_s=1.25, total_s=1.25))
        self.assertEqual(report(plan | {"max_slowdown": .25}, rows)["status"], "passed")

    def test_exclude_whole_round(self):
        plan, rows = fixture(7)
        rows[0]["cold_result"]["thermal"][1] = 1
        rows[3]["pressure"][0] = 2
        rows[6]["swapout_delta"] = 1
        rows[9]["thermal"][0] = 1
        for row in rows[:12]:
            if row["engine"] == "candidate":
                row["result"]["first_id_s"] = 100
        got = report(plan, rows)
        self.assertEqual((got["status"], got["eligible"], got["excluded_rounds"]), ("passed", 3, [1, 2, 3, 4]))
        self.assertEqual(got["medians"]["candidate"]["first_s"], 1)
        for row in rows[12:]:
            row["thermal"][1] = 1
        got = report(plan, rows)
        self.assertEqual((got["status"], got["eligible"]), ("insufficient", 0))
        self.assertIsNone(got["candidate_over_baseline"]["decode_s"])
        self.assertIsNone(got["medians"]["candidate"]["first_s"])

    def test_correctness_includes_exclusions_and_cold_outputs(self):
        for index, phase in ((0, "cold_result"), (1, "cold_result"), (1, "result"), (5, "result")):
            plan, rows = fixture()
            row = rows[index]
            row["thermal"][1] = 1
            row[phase]["generated_ids"][1] += 1
            got = report(plan, rows)
            self.assertEqual((got["status"], got["common_prefix"][row["engine"]]), ("failed", 1))

    def test_optional_competitor_match(self):
        plan, rows = fixture()
        rows[2]["result"]["generated_ids"][2] += 1
        got = report(plan, rows)
        self.assertEqual((got["status"], got["common_prefix"]["mlx"]), ("passed", 2))
        self.assertIsNone(got["candidate_over_competitor"])
        self.assertEqual(report(plan | {"require_match": True}, rows)["status"], "failed")

    def test_malformed_inputs(self):
        plan, rows = fixture()
        for bad in (rows[:-1], rows + [rows[0]], [rows[1], rows[1], *rows[2:]], [rows[1], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                report(plan, bad)
        for updates in (dict(rounds=2), dict(tokens=1), dict(competitor="other"), dict(ids=[1, 4, 3, 2]),
                        dict(max_slowdown=-.1), dict(max_slowdown=1), dict(max_slowdown=float("nan")),
                        dict(require_match=1)):
            with self.assertRaises(ValueError):
                report(plan | updates, rows)
        rows[0]["thermal"] = [0, 1]  # Exclusions never bypass validation.
        for updates in (dict(round=True), dict(order=2.0), dict(prompt_sha256="bad"), dict(cold_result=None),
                        dict(thermal=[0]), dict(pressure=[True, 1]), dict(swapout_delta=-1)):
            with self.assertRaises(ValueError):
                report(plan, rows[:1] + [rows[1] | updates] + rows[2:])
        for updates in (dict(generated_ids=[5, 6]), dict(generated_ids=[5, 6, False]), dict(thermal=None),
                        dict(first_id_s=0), dict(first_id_s=float("nan")), dict(decode_wall_s=float("inf")),
                        dict(decode_wall_s=5e-324), dict(first_id_s=1e308, decode_wall_s=1e308)):
            with self.assertRaises(ValueError):
                report(plan, rows[:1] + [rows[1] | {"cold_result": rows[1]["cold_result"] | updates}] + rows[2:])


if __name__ == "__main__":
    unittest.main()
