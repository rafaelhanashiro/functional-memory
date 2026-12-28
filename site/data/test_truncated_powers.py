"""Check the site snapshot without requiring the active experiment worktrees."""
import hashlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from truncated_powers import (HEAD, LR_RUNS, MODEL_HEAD, SELECTED, Run, best_completed,
                              initial_gamma, learning_rate_table, load, progress_table)


class TruncatedPowersTest(unittest.TestCase):
    def test_initial_gamma_combines_both_recorded_multipliers(self):
        self.assertEqual(initial_gamma({}), "0")
        self.assertEqual(initial_gamma({"qk_norm_head_scale_initial": 0.25}), "−ln 4")
        full = dict(attention_b1="full", attention_b1_cutoff=2., qk_norm_head_scale_initial=0.5)
        self.assertEqual(initial_gamma(full), "−ln 4")
        self.assertEqual(initial_gamma(dict(full, attention_b1_learn_cutoff=True)), "−ln 4†")

    def test_fixed_divisor_and_absorbed_gain_have_the_same_label(self):
        for mode in ("full", "degree8"):
            legacy = dict(attention_b1=mode, attention_b1_cutoff=4.)
            canonical = dict(attention_b1=mode, qk_norm_head_scale_initial=0.25)
            self.assertEqual(initial_gamma(legacy), initial_gamma(canonical))
            self.assertEqual(initial_gamma(dict(canonical, attention_b1_cutoff=1.)), "−ln 4")
            for divisor in (None, 0., -1., float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    initial_gamma(dict(legacy, attention_b1_learn_cutoff=True, attention_b1_cutoff=divisor))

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
            self.assertEqual(load(run, interrupted=True).status, "interrupted")
            with self.assertRaisesRegex(ValueError, "Invalid queue status"):
                load(run, queued=True, interrupted=True)
            (run / "record.json").write_text(json.dumps(dict(record, step=100)))
            with self.assertRaisesRegex(ValueError, "Missing validation metrics"):
                load(run)

    def test_no_lookahead_or_extrapolation(self):
        now = datetime.now(timezone.utc)
        early = Run("early", "Softmax", "0", 1, "running", now, {400: 22., 500: 30., 1000: 21.})
        longer = Run("longer", "Softmax", "0", 2, "complete", now, {500: 23., 1000: 20., 7570: 14.})
        table = learning_rate_table([early, longer])
        self.assertEqual(table["head"][len(HEAD):], ["Step 500", "Step 1,000"])
        first, second = table["rows"]
        self.assertEqual((first[-2]["value"], first[-2]["step"]), (22., 400))
        self.assertTrue(first[-2]["best"])
        self.assertEqual(second[-1]["value"], 20.)
        self.assertTrue(second[-1]["best"])

    def test_matched_scores_are_actual_evaluations(self):
        now = datetime.now(timezone.utc)
        early = Run("early", "TPA (L1)", "−ln 6†", 2, "running", now, {500: 21.})
        later = Run("later", "Softmax", "0", 4, "running", now, {500: 19., 1000: 20.})
        pilot = Run("pilot", "TPA (L1)", "−ln 4", 2, "acceptance", now, {})
        table = progress_table([early, later, pilot])
        self.assertEqual(table["head"][len(HEAD):], ["Step 500", "Step 1,000"])
        self.assertEqual([[cell["text"] for cell in row[len(HEAD):]] for row in table["rows"]],
                         [["21.0000", "—"], ["19.0000", "20.0000"], ["—", "—"]])

    def test_best_step_stays_visible_when_latest_score_worsens(self):
        now = datetime.now(timezone.utc)
        live = Run("live", "Softmax", "0", 6, "running", now, {100: 242., 200: 128., 300: 159.})
        control = Run("control", "Softmax", "0", 5, "complete", now, {200: 123., 300: 124., 7570: 14.})
        table = progress_table([live, control])
        self.assertEqual(table["head"][len(HEAD):], ["Step 200", "Step 300"])
        self.assertEqual([[cell["value"] for cell in row[len(HEAD):]] for row in table["rows"]],
                         [[128., 159.], [123., 124.]])

    def test_selects_by_best_validation_across_gains_and_rates(self):
        now = datetime.now(timezone.utc)
        def trial(name, rate, scores, gamma="−ln 4", model="TPA (L2)", status="complete"):
            return Run(name, model, gamma, rate, status, now, scores)

        runs = [
            trial("lower_final", 1, {7500: 14.00004, 7570: 14.01}),
            trial("lower_best", 2, {7500: 14.00001, 7570: 14.05}, gamma="−ln 6†"),
            trial("tie", 3, {7500: 14.00001, 7570: 14.03}),
            trial("unfinished", 4, {500: 13.}, status="running"),
            trial("other_gain", 2, {7570: 15.}, gamma="−ln 6†"),
            trial("other_norm", 2, {7570: 15.}, model="TPA (L1)"),
        ]
        winners = best_completed({r.run_id: r for r in runs})
        self.assertEqual([r.run_id for r in winners], ["lower_best", "other_norm"])

    def test_snapshot(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        sections = {part["key"]: part for part in data["truncated_powers"]}
        self.assertIn([part["key"] for part in data["truncated_powers"]],
                      (["completed"], ["completed", "progress"]))
        completed, configs, all_runs = sections["completed"]["tables"]
        self.assertEqual(completed["head"], ["Attention", "Best PPL", "Best step", "Final PPL"])
        self.assertEqual(configs["summary"], "Best configurations")
        self.assertEqual(configs["head"], HEAD)
        self.assertEqual(all_runs["head"], HEAD + ["Best PPL", "Final PPL"])
        self.assertEqual(all_runs["summary"], f"All {len(all_runs['rows'])} completed runs")
        entries = {row[-1]["run_id"]: row for row in all_runs["rows"]}
        self.assertEqual(len(entries), len(all_runs["rows"]))
        self.assertEqual(list(entries.values()), sorted(entries.values(), key=lambda r: r[-2]["value"]))
        for rid, row in entries.items():
            self.assertEqual(row[-2]["run_id"], rid)
            self.assertLessEqual(row[-2]["value"], row[-1]["value"])
        self.assertEqual(len(completed["rows"]), len({row[0]["text"] for row in completed["rows"]}))
        for result, config in zip(completed["rows"], configs["rows"], strict=True):
            self.assertEqual(result[0], config[0])
            self.assertEqual(result[-1]["run_id"], config[-1]["run_id"])
            entry = entries[result[-1]["run_id"]]
            self.assertEqual([c["text"] for c in config], [c["text"] for c in entry[:len(HEAD)]])
            self.assertEqual((result[1]["value"], result[-1]["value"]), (entry[-2]["value"], entry[-1]["value"]))
        seen, unfinished = set(), set()
        for key in ("completed", "progress"):
            if key not in sections:
                continue
            table = sections[key]["tables"][0]
            self.assertNotIn("LR", table["head"])
            score_index = table["head"].index("Best PPL")
            for row in table["rows"]:
                score = row[score_index]
                seen.add(score["run_id"])
                if key == "progress":
                    unfinished.add(score["run_id"])
                l1 = {rid for key, rid in SELECTED.items() if key.startswith("l1")}
                self.assertEqual(row[0]["text"].startswith("TPA (L1"), score["run_id"] in l1)
                if "value" not in score:
                    self.assertEqual(key, "progress")
                    self.assertEqual([cell["text"] for cell in row[score_index:-1]], ["—", "—", "—"])
                    continue
                self.assertEqual(row[score_index + 1]["text"], f"{score['step']:,}")
                if key == "progress":
                    self.assertLessEqual(score["step"], int(row[-2]["text"].replace(",", "")))
                    self.assertNotIn("best", score)
                else:
                    self.assertEqual(row[-1]["run_id"], score["run_id"])
                    self.assertLessEqual(score["value"], row[-1]["value"])
        sweep = data["softmax_tpa"][0]["tables"][0]["rows"]
        self.assertEqual(set(entries), set(SELECTED.values()) - unfinished)
        self.assertEqual(seen | {r[-1]["run_id"] for r in sweep}, set(SELECTED.values()))
        for model in {row[0]["text"] for row in sweep}:
            config, = [r for r in configs["rows"] if r[0]["text"] == model]
            candidates = [r for r in sweep if r[0]["text"] == model]
            winner = min(candidates, key=lambda r: r[-1]["value"])
            self.assertEqual(config[:2], winner[:2])
            self.assertEqual(config[-1]["text"], winner[2]["text"])
            self.assertEqual(config[-1]["run_id"], winner[-1]["run_id"])

    def test_finished_gain_and_rate_comparisons(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        completed, _, all_runs = data["truncated_powers"][0]["tables"]
        rows = {r[-1]["run_id"]: tuple(c["text"] for c in r) for r in all_runs["rows"]}
        for key, expected in {
            "l1_r4_lr5": ("TPA (L1)", "−ln 4", "5×", "13.5309", "13.5388"),
            "l1_separate": ("TPA (L1, two gains)", "−ln 4", "2×", "13.5112", "13.5141"),
            "mixture": ("Softmax mixture", "−ln 4", "2×", "13.5986", "13.6039"),
            "mixture_separate": ("Softmax mixture (two gains)", "−ln 4", "2×", "13.5866", "13.5900"),
        }.items():
            self.assertEqual(rows[SELECTED[key]], expected)
        marked = {rid for rid, row in rows.items() if row[1].endswith("†")}
        self.assertEqual(marked, {SELECTED[k] for k in ("learned", "base", "l1", "degree8")})
        for key in ("gated", "degree8", "r2", "r4"):
            self.assertIn(SELECTED[key], rows)
        winners = {r[0]["text"]: r[1]["run_id"] for r in completed["rows"]}
        self.assertEqual(winners["TPA (L1)"], SELECTED["l1_r4"])
        self.assertEqual(winners["TPA (L2)"], SELECTED["r4"])

    def test_gains_and_softmax_rates(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        labels = {row[len(HEAD)]["run_id"]: tuple(c["text"] for c in row[:len(HEAD)])
                  for row in data["softmax_tpa"][0]["tables"][0]["rows"]}
        for section in data["truncated_powers"][1:]:
            for row in section["tables"][0]["rows"]:
                labels[row[len(MODEL_HEAD)]["run_id"]] = tuple(c["text"] for c in row[:len(MODEL_HEAD)])
        self.assertEqual(MODEL_HEAD[1], "Initial <var>γ</var>")
        for key in ("learned", "base", "l1"):
            self.assertEqual(labels[SELECTED[key]][1], "−ln 6†")
        self.assertEqual(labels[SELECTED["r6"]][1], "−ln 6")
        for rate in range(1, 7):
            key = f"sm{rate}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]][:2], ("Softmax", "0"))
        for divisor in (2, 3, 4):
            key = f"l1_r{divisor}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]][:2], ("TPA (L1)", f"−ln {divisor}"))
        for divisor in (2, 4, 6, 8):
            key = f"r{divisor}"
            self.assertIn(key, LR_RUNS)
            self.assertEqual(labels[SELECTED[key]][:2], ("TPA (L2)", f"−ln {divisor}"))

    def test_learning_rate_snapshot(self):
        data = json.loads(Path(__file__).with_name("truncated_powers.json").read_text())
        tables = data["softmax_tpa"][0]["tables"]
        table = tables[0]
        unfinished = {row[len(MODEL_HEAD)]["run_id"] for part in data["truncated_powers"][1:]
                      for row in part["tables"][0]["rows"]}
        ids = [SELECTED[k] for k in LR_RUNS if SELECTED[k] not in unfinished]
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
