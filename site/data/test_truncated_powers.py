"""Check the site snapshot without requiring the active experiment worktrees."""
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from truncated_powers import HEAD, LR_RUNS, SELECTED, Run, learning_rate_table


class TruncatedPowersTest(unittest.TestCase):
    def test_no_lookahead_or_extrapolation(self):
        now = datetime.now(timezone.utc)
        early = Run("early", "Softmax", "—", 1, "running", now, {400: 22., 500: 30., 1000: 21.})
        longer = Run("longer", "Softmax", "—", 2, "complete", now, {500: 23., 1000: 20., 7570: 14.})
        table = learning_rate_table([early, longer])
        self.assertEqual(table["head"][len(HEAD):], ["Step 500", "Step 1,000"])
        first, second = table["rows"]
        self.assertEqual((first[-2]["value"], first[-2]["step"]), (22., 400))
        self.assertTrue(first[-2]["best"])
        self.assertEqual(second[-1]["value"], 20.)
        self.assertTrue(second[-1]["best"])

    def test_snapshot(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        sections = {part["key"]: part for part in data["truncated_powers"]}
        self.assertIn([part["key"] for part in data["truncated_powers"]],
                      (["completed"], ["completed", "progress"]))
        seen = []
        for key in ("completed", "progress"):
            if key not in sections:
                continue
            for row in sections[key]["tables"][0]["rows"]:
                score = row[len(HEAD)]
                seen.append(score["run_id"])
                self.assertEqual(row[0]["text"] == "TPA (L1)", score["run_id"] == SELECTED["l1"])
                self.assertEqual(row[len(HEAD) + 1]["text"], f"{score['step']:,}")
                if key == "progress":
                    self.assertLessEqual(score["step"], int(row[-2]["text"].replace(",", "")))
                    self.assertNotIn("best", score)
        self.assertCountEqual(seen, SELECTED.values())

    def test_learning_rate_snapshot(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        table = data["softmax_tpa"][0]["tables"][0]
        ids = [SELECTED[k] for k in LR_RUNS]
        for j, heading in enumerate(table["head"][len(HEAD):], start=len(HEAD)):
            step = int(heading.split()[1].replace(",", ""))
            column = [row[j] for row in table["rows"]]
            self.assertEqual([c["run_id"] for c in column], ids)
            self.assertTrue(all(c["step"] <= step for c in column))
            lowest = min(float(c["text"]) for c in column)
            for cell in column:
                self.assertEqual(cell.get("best", False), float(cell["text"]) == lowest)
