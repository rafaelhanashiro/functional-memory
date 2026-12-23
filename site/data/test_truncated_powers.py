"""Check the site snapshot without requiring the active experiment worktrees."""
import hashlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from truncated_powers import HEAD, LR_RUNS, SELECTED, Run, learning_rate_table, load, progress_table


class TruncatedPowersTest(unittest.TestCase):
    def test_before_first_evaluation(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            config = {"model": {"initialization": "transformer_truncated_reference",
                                "qk_norm_head_scale": True, "num_layers": 15, "hidden_size": 896,
                                "qk_head_dim": 64, "attention_backend": "cudnn",
                                "attention_normalization": True, "attention_degree": None},
                      "data": {"batch_size": 256, "sequence_length": 2049}, "train": {"seed": 42},
                      "optim": {"total_steps": 7570, "warmup_steps": 455, "learning_rate": 0.006,
                                "min_learning_rate": 0.0006}}
            raw = json.dumps(config).encode()
            (run / "config.yaml").write_bytes(raw)
            record = {"run_id": run.name, "status": "acceptance",
                      "submission": {"submitted_utc": "2026-12-22T22:47:00+00:00"},
                      "config": {"sha256": hashlib.sha256(raw).hexdigest()}}
            (run / "record.json").write_text(json.dumps(record))
            pending = load(run, queued=True)
            self.assertEqual((pending.model, pending.rate, pending.status, pending.scores),
                             ("Softmax", 6, "queued", {}))
            (run / "record.json").write_text(json.dumps(dict(record, step=100)))
            with self.assertRaisesRegex(ValueError, "Missing validation metrics"):
                load(run)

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

    def test_matched_scores_are_actual_evaluations(self):
        now = datetime.now(timezone.utc)
        early = Run("early", "TPA (L1)", "Learned from 6", 2, "running", now, {500: 21.})
        later = Run("later", "Softmax", "—", 4, "running", now, {500: 19., 1000: 20.})
        pilot = Run("pilot", "TPA (L1)", "Fixed at 4", 2, "acceptance", now, {})
        table = progress_table([early, later, pilot])
        self.assertEqual(table["head"][len(HEAD):], ["Step 500", "Step 1,000"])
        self.assertEqual([[cell["text"] for cell in row[len(HEAD):]] for row in table["rows"]],
                         [["21.0000", "—"], ["19.0000", "20.0000"], ["—", "—"]])

    def test_best_step_stays_visible_when_latest_score_worsens(self):
        now = datetime.now(timezone.utc)
        live = Run("live", "Softmax", "—", 6, "running", now, {100: 242., 200: 128., 300: 159.})
        control = Run("control", "Softmax", "—", 5, "complete", now, {200: 123., 300: 124., 7570: 14.})
        table = progress_table([live, control])
        self.assertEqual(table["head"][len(HEAD):], ["Step 200", "Step 300"])
        self.assertEqual([[cell["value"] for cell in row[len(HEAD):]] for row in table["rows"]],
                         [[128., 159.], [123., 124.]])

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
                l1 = {rid for key, rid in SELECTED.items() if key.startswith("l1")}
                self.assertEqual(row[0]["text"] == "TPA (L1)", score["run_id"] in l1)
                if "value" not in score:
                    self.assertEqual(key, "progress")
                    self.assertEqual([cell["text"] for cell in row[len(HEAD):-1]], ["—", "—", "—"])
                    continue
                self.assertEqual(row[len(HEAD) + 1]["text"], f"{score['step']:,}")
                if key == "progress":
                    self.assertLessEqual(score["step"], int(row[-2]["text"].replace(",", "")))
                    self.assertNotIn("best", score)
                else:
                    self.assertEqual(row[-1]["run_id"], score["run_id"])
                    self.assertLessEqual(score["value"], row[-1]["value"])
        self.assertCountEqual(seen, SELECTED.values())

    def test_cutoffs_and_softmax_rates(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        labels = {row[len(HEAD)]["run_id"]: tuple(c["text"] for c in row[:len(HEAD)])
                  for section in data["truncated_powers"] for row in section["tables"][0]["rows"]}
        for rate in range(1, 7):
            key = f"sm{rate}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]], ("Softmax", "—", f"{rate}×"))
        for radius in (2, 3, 4):
            key = f"l1_r{radius}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]], ("TPA (L1)", f"Fixed at {radius}", "2×"))
        for radius in (2, 4):
            key = f"r{radius}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]], ("TPA", f"Fixed at {radius}", "2×"))

    def test_learning_rate_snapshot(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        tables = data["softmax_tpa"][0]["tables"]
        table = tables[0]
        complete = {row[len(HEAD)]["run_id"] for row in data["truncated_powers"][0]["tables"][0]["rows"]}
        ids = [SELECTED[k] for k in LR_RUNS if SELECTED[k] in complete]
        for j, heading in enumerate(table["head"][len(HEAD):], start=len(HEAD)):
            step = int(heading.split()[1].replace(",", ""))
            column = [row[j] for row in table["rows"]]
            self.assertEqual([c["run_id"] for c in column], ids)
            self.assertTrue(all(c["step"] <= step for c in column))
            lowest = min(float(c["text"]) for c in column)
            for cell in column:
                self.assertEqual(cell.get("best", False), float(cell["text"]) == lowest)
        if len(tables) > 1:
            self.assertEqual(len(tables[1]["rows"]), len(LR_RUNS))
            for key, row in zip(LR_RUNS, tables[1]["rows"]):
                for cell in row[len(HEAD):]:
                    if cell["text"] != "—":
                        self.assertEqual(cell["run_id"], SELECTED[key])
