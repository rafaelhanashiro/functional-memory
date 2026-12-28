"""Run with python3 -m unittest discover -s site/data."""
import csv
import json
import re
import unittest
from collections import Counter
from pathlib import Path
from statistics import fmean

from electricity_runs import SIZE_SEEDS, SIZES, check_tpa
from time_series import MODELS


ROOT = Path(__file__).resolve().parent


class ElectricityTest(unittest.TestCase):
    def test_published_text_has_a_place_on_the_page(self):
        # The publisher bundles all Markdown, including any orphaned results.
        page = (ROOT.parent / "time-series-electricity.html").read_text()
        data = json.loads((ROOT / "time-series.json").read_bytes())
        slots = set(re.findall(r'data-text="([^"]+)"', page))
        for source in re.findall(r'data-key="([^"]+)"', page):
            for part in data[source]:
                slots.update((part["key"], part["key"] + "-notes"))
        folder = ROOT.parent / "text/time-series-electricity"
        self.assertEqual({p.stem for p in folder.glob("*.md")} - slots, set())

    def test_size_panel(self):
        data = json.loads((ROOT / "time-series.json").read_bytes())
        self.assertNotIn("reductions", data)
        self.assertNotIn("differences", data)
        table = data["scaling"][0]["tables"][0]
        *neural, ridge = table["rows"]
        self.assertEqual([row[0]["text"] for row in neural], list(MODELS.values()))
        self.assertEqual(len(ridge), 2)
        self.assertEqual(ridge[0]["text"], "Ridge")
        self.assertEqual(ridge[1]["colspan"], len(SIZES))
        self.assertEqual(ridge[1]["text"], "0.146361")
        for index, (layers, label) in enumerate(SIZES.items(), 1):
            self.assertIn(label, table["head"][index])
            self.assertIn(f">{len(SIZE_SEEDS[layers])} seeds<", table["head"][index])
            cells = [row[index] for row in neural]
            best = min(float(c["text"]) for c in cells)
            for cell in cells:
                self.assertEqual(cell.get("best", False), float(cell["text"]) == best)

    def test_tpa_scores(self):
        data = json.loads((ROOT / "time-series.json").read_bytes())
        rows = data["scaling"][0]["tables"][0]["rows"]
        scores = {row[0]["text"]: [c["text"] for c in row[1:]] for row in rows}
        self.assertEqual(scores["TPA (L1)"], ["0.141400", "0.140129", "0.140383"])
        self.assertEqual(scores["TPA (L2)"], ["0.141139", "0.140756", "0.140144"])

    def test_tpa_requires_matching_normalization_and_fused_kernel(self):
        lines = {"attention_b1: full", "attention_backend: fused", "attention_b1_learn_cutoff: true",
                 "attention_b1_cutoff: 6.0", "initialization: transformer_reference"}
        runtime = {"attention_implementation": "triton_b1"}
        record = {"run_id": "test", "runtime": runtime}
        check_tpa("b1", lines, record)  # Original L2 records predate the explicit field.
        with self.assertRaises(ValueError):
            check_tpa("b1_l1", lines, record)
        lines.add("attention_b1_normalization: l1")
        with self.assertRaises(ValueError):
            check_tpa("b1_l1", lines, record)
        runtime["attention_b1_normalization"] = "l1"
        check_tpa("b1_l1", lines, record)
        with self.assertRaises(ValueError):
            check_tpa("b1", lines, record)
        runtime["attention_implementation"] = "blocked"
        with self.assertRaises(ValueError):
            check_tpa("b1_l1", lines, record)

    def test_complete_day_comparisons(self):
        data = json.loads((ROOT / "time-series.json").read_bytes())
        self.assertNotIn('"Pending"', json.dumps(data))
        for table in data["variants"][0]["tables"]:
            rows = [r["cells"] if isinstance(r, dict) else r for r in table["rows"]]
            for label in ("base", "day in query", "coeff"):
                row, = [r for r in rows if r[0]["text"] == f"TPA (L1) · {label}"]
                self.assertEqual(len(row[1:]), 3)
                for cell in row[1:]:
                    self.assertIn("value", cell)
        effects = data["day-effect"][0]["tables"][0]["rows"]
        by_size = data["horizon"][0]["tables"][1:]
        for effect, table in zip(effects, by_size, strict=True):
            self.assertEqual(effect[0]["text"], table["choice"])
            self.assertEqual(len(table["rows"]), 9)
            for col in (1, 2):
                self.assertAlmostEqual(effect[col]["value"], fmean(r[col]["value"] for r in table["rows"]))

    def test_direct_run_coverage(self):
        with (ROOT / "electricity-runs.csv").open() as source:
            settings = list(csv.DictReader(source))
        main = {v for row in settings for k, v in row.items() if k.isdigit() and v}
        l1 = {v for row in settings if row["model"] == "b1_l1"
              for k, v in row.items() if k.isdigit() and v}
        with (ROOT / "electricity-ablations.csv").open() as source:
            ablations = list(csv.DictReader(source))
            outcomes = {r: status for row in ablations
                        for r, status in zip(row["run_ids"].split(), row["status"], strict=True)}
        ablation_l1 = {r for row in ablations if row["model"] == "b1_l1" for r in row["run_ids"].split()}
        self.assertEqual(len(l1), 190)
        self.assertEqual(len(l1 | ablation_l1), 442)
        self.assertEqual(len(l1 & outcomes.keys()), 97)
        self.assertEqual(len(main | outcomes.keys()), 4804)
        counts = Counter(outcomes.values())
        counts["C"] += len(main - outcomes.keys())
        self.assertEqual(counts, {"C": 4692, "N": 112})
        self.assertEqual(outcomes["r3ee6b43eebce"], "C")
