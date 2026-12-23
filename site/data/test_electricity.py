"""Run with python3 -m unittest discover -s site/data."""
import csv
import json
import re
import unittest
from collections import Counter
from pathlib import Path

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
        self.assertEqual(ridge[0]["text"], "Ridge (all sizes)")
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

    def test_pending_day_cells(self):
        data = json.loads((ROOT / "time-series.json").read_bytes())
        with (ROOT / "electricity-runs.csv").open() as source:
            groups = {(int(r["layers_budget"]), int(r["heads"]), r["variant"])
                      for r in csv.DictReader(source) if r["model"] == "b1_l1"}
        for layers, table in zip(SIZES, data["variants"][0]["tables"], strict=True):
            rows = [r["cells"] if isinstance(r, dict) else r for r in table["rows"]]
            for variant, label in (("query", "day in query"), ("coeff", "coeff")):
                row, = [r for r in rows if r[0]["text"] == f"TPA (L1) · {label}"]
                for heads, cell in zip((1, 2, 4), row[1:], strict=True):
                    if (layers, heads, variant) in groups:
                        self.assertIn("value", cell)
                    else:
                        self.assertEqual(cell, {"text": "Pending", "muted": True})

    def test_direct_run_coverage(self):
        with (ROOT / "electricity-runs.csv").open() as source:
            settings = list(csv.DictReader(source))
        main = {v for row in settings for k, v in row.items() if k.isdigit() and v}
        l1 = {v for row in settings if row["model"] == "b1_l1"
              for k, v in row.items() if k.isdigit() and v}
        with (ROOT / "electricity-ablations.csv").open() as source:
            outcomes = {r: status for row in csv.DictReader(source)
                        for r, status in zip(row["run_ids"].split(), row["status"], strict=True)}
        self.assertEqual(len(l1), 100)
        self.assertEqual(len(l1 & outcomes.keys()), 97)
        self.assertEqual(len(main | outcomes.keys()), 4462)
        counts = Counter(outcomes.values())
        counts["C"] += len(main - outcomes.keys())
        self.assertEqual(counts, {"C": 4350, "N": 112})
        self.assertEqual(outcomes["r3ee6b43eebce"], "C")
