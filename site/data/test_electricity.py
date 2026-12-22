"""Run with python3 -m unittest discover -s site/data."""
import csv
import json
import re
import unittest
from collections import Counter
from pathlib import Path
from statistics import fmean

from electricity_runs import SIZE_SEEDS, SIZES
from time_series import reduction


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

    def test_paired_reduction(self):
        # Differences of 1, 0, 2, 0, 2 have sample variance 1. Pair before averaging.
        baseline = [10, 20, 30, 40, 50]
        result = reduction([9, 20, 28, 40, 48], baseline)
        self.assertEqual(result["wins"], 3)
        radius = 2.7764451052 / 5**0.5
        for key, value in [("gain", 1), ("low", 1 - radius), ("high", 1 + radius)]:
            self.assertAlmostEqual(result[key], 100 * value / fmean(baseline))
        self.assertLess(result["low"], 0)
        self.assertEqual(reduction([2] * 10, [1] * 10)["high"], -100)
        with self.assertRaises(ValueError):
            reduction([2] * 5, [1] * 4)

    def test_size_panel(self):
        data = json.loads((ROOT / "time-series.json").read_bytes())
        rows = data["scaling"][0]["tables"][0]["rows"]
        effects = data["reductions"]
        names = {**effects["models"], **effects["baselines"]}
        self.assertEqual(len(rows), len(names))
        for index, (layers, item) in enumerate(zip(SIZES, effects["sizes"], strict=True), 1):
            self.assertEqual(item["size"], SIZES[layers])
            self.assertEqual(item["seeds"], len(SIZE_SEEDS[layers]))
            means = {row[0]["text"]: row[index]["value"] for row in rows}
            for group, key in [("models", "polynomial"), ("baselines", "baseline")]:
                self.assertEqual(item[key], min(effects[group], key=lambda m: means[names[m]]))
            for model in effects["models"]:
                for baseline in effects["baselines"]:
                    pair = item["pairs"][model][baseline]
                    gain = 100 * (1 - means[names[model]] / means[names[baseline]])
                    self.assertAlmostEqual(pair["gain"], gain)
                    self.assertAlmostEqual((pair["low"] + pair["high"]) / 2, gain)
                    self.assertTrue(0 <= pair["wins"] <= item["seeds"])

    def test_direct_run_coverage(self):
        with (ROOT / "electricity-runs.csv").open() as source:
            main = {v for row in csv.DictReader(source) for k, v in row.items() if k.isdigit() and v}
        with (ROOT / "electricity-ablations.csv").open() as source:
            outcomes = {r: status for row in csv.DictReader(source)
                        for r, status in zip(row["run_ids"].split(), row["status"], strict=True)}
        self.assertEqual(len(main | outcomes.keys()), 4362)
        counts = Counter(outcomes.values())
        counts["C"] += len(main - outcomes.keys())
        self.assertEqual(counts, {"C": 4250, "N": 112})
        self.assertEqual(outcomes["r3ee6b43eebce"], "C")
