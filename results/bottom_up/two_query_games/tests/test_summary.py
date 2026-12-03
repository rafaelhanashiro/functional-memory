import csv
from hashlib import sha256
import json
from shutil import copytree

import numpy as np
import pytest
import yaml

from results.bottom_up.two_query_games import summary
from scaffolds.records.selections import refresh_selection


def observation(step=3, blind=False):
    cases, by_rule = [], {}
    for rule, marker in summary.RULES.items():
        target = summary.TARGET[rule]
        base = np.mean(list(summary.TARGET.values()), axis=0) if blind else target.copy()
        probabilities = []
        for i, colors in enumerate(summary.ORDERS):
            pred = base.copy()
            # An order-specific shift differs between cues and must survive pairing.
            shift = (1 if rule == "independent" else -1) * i * .0001
            if not blind:
                pred[:2] += [shift, -shift]
            probabilities.append(pred)
            weights = [1, 2, 3, 4] if rule == "redundant" else [4, 3, 2, 1]
            cases.append(dict(rule=rule, query_token=marker, colors=colors, answer_probs=pred.tolist(), weights=weights))
        probs = np.asarray(probabilities)
        kl = np.mean(np.sum(target[:3] * np.log(target[:3] / probs[:, :3]), axis=1))
        by_rule[rule] = dict(answer_kl=kl, max_probability_error=np.abs(probs - target).max(),
                             mean_answer_probs=probs.mean(axis=0).tolist())
    metric = dict(step=step, examples=step * 64, learning_rate=.001, validation_nll=.8, by_rule=by_rule,
                  answer_kl=np.mean([v["answer_kl"] for v in by_rule.values()]),
                  max_probability_error=max(v["max_probability_error"] for v in by_rule.values()))
    # Opposite order for the two markers guards against pairing by index.
    return metric, dict(step=step, permutations=cases[:6] + cases[6:][::-1])


def test_switch_matches_colors_and_compares_attention():
    m, probe = observation()
    output, rules, switch = summary.measure_snapshot(probe, m, {"run_id":"r"})
    d = summary.TARGET["independent"] - summary.TARGET["redundant"]
    assert len(rules) == 2 and len(switch) == 6
    assert [x["delta_second"] for x in switch] == pytest.approx(d[1] - np.arange(6)*.0002)
    assert output["max_switch_error"] == pytest.approx(.001)
    assert output["mean_head_share_tv_between_cues"] == pytest.approx(.4)
    assert switch[0]["delta_head_share_first"] == pytest.approx(.3)


def test_blind_oracle_and_validation():
    m, probe = observation(blind=True)
    output, _, switch = summary.measure_snapshot(probe, m, {})
    assert m["answer_kl"] == pytest.approx(.032831359082799064)
    assert m["max_probability_error"] == pytest.approx(.1214574898785425)
    assert output["max_switch_error"] == pytest.approx(.242914979757085)
    assert all(row["delta_second"] == 0 for row in switch)
    m["by_rule"]["redundant"]["answer_kl"] = 2
    with pytest.raises(ValueError, match="disagrees"):
        summary.measure_snapshot(probe, m, {})
    probe["permutations"].pop()
    with pytest.raises(ValueError, match="both cues"):
        summary.measure_snapshot(probe, m, {})


def test_regeneration_pins_and_preserves_incomplete_cells(tmp_path):
    directory = tmp_path/"results/bottom_up/two_query_games"
    directory.mkdir(parents=True)
    study = "experiments/bottom_up"
    selection = dict(study=study, runs=[])
    for model in summary.MODELS:
        for seed in range(3):
            rid = f"run-{model}-{seed}"
            selection["runs"].append(dict(model=model, seed=seed, run_id=rid))
            run = tmp_path/study/"runs"/rid
            run.mkdir(parents=True)
            config = dict(train=dict(seed=seed), model=dict(attention_degree=4 if model == "poly4" else None))
            (run/"config.yaml").write_text(yaml.safe_dump(config))
            status = "numerical_failure" if seed == 2 and model == "poly4" else "complete"
            (run/"record.json").write_text(json.dumps(dict(status=status, selected_checkpoint=dict(step=2))))
            if status != "complete":
                continue
            first, first_probe = observation(step=2)
            second, second_probe = observation(step=4, blind=True)
            (run/"metrics.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
            (run/"best_validation.json").write_text(json.dumps(dict(step=2)))
            (run/"completion.json").write_text(json.dumps(dict(step=4, stop_reason="budget_reached")))
            (run/"head_probe.json").write_text(json.dumps(dict(best=first_probe, terminal=second_probe)))
    (directory/"selection.yaml").write_text(yaml.safe_dump(selection))
    repeats = dict(study=study, runs=[])
    for e in selection["runs"]:
        if (e["model"], e["seed"]) not in {("poly4", 1), ("exp", 2)}:
            continue
        source = tmp_path/study/"runs"/e["run_id"]
        rid = f"longer-{source.name}"
        copytree(source, source.with_name(rid))
        repeats["runs"].append(dict(e, run_id=rid, original_run_id=e["run_id"]))
    (directory/"extension_selection.yaml").write_text(yaml.safe_dump(repeats))
    refresh_selection(directory)
    with pytest.raises(ValueError, match="probe pin"):
        summary.summarize(directory)
    summary.summarize(directory, pin_probes=True)
    with (directory/"summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 11
    assert [r["step"] for r in rows if r["checkpoint"] == "best"] == ["2"]*5
    assert [r["step"] for r in rows if r["checkpoint"] == "terminal"] == ["4"]*5
    assert any(not r["answer_kl"] and r["status"] == "numerical_failure" for r in rows)
    output = [directory/file for file in ("summary.csv", "by_rule.csv", "cue_switch.csv", "cue_switch.png")]
    with (directory/"extension_prefixes.csv").open() as stream:
        checked = list(csv.DictReader(stream))
    assert len(checked) == 2 and all(r["prefix_exact"] == "True" for r in checked)
    output.extend(directory/f for f in ("extended_summary.csv", "extended_by_rule.csv", "extended_cue_switch.csv",
                                         "extension_prefixes.csv"))
    initial = [sha256(p.read_bytes()).digest() for p in output]
    summary.summarize(directory)
    assert initial == [sha256(p.read_bytes()).digest() for p in output]
    raw = tmp_path/study/"runs/run-exp-0/head_probe.json"
    raw.write_text(raw.read_text() + "\n")
    with pytest.raises(ValueError, match="stale head probe"):
        summary.summarize(directory)


def test_repeat_compares_only_overlapping_history_and_rejects_changed_schedules():
    full = [observation(step=s)[0] for s in (0, 2, 4)]
    shorter = [full[0], observation(step=2, blind=True)[0]]
    comparison = summary.compare_prefixes(full, shorter)
    assert comparison["initial_eval_exact"] and not comparison["prefix_exact"]
    assert comparison["first_different_step"] == comparison["shared_last_step"] == 2
    assert comparison["max_mean_probability_difference"] > .1
    identical = summary.compare_prefixes(full[:2], full)
    assert identical["prefix_exact"] and identical["shared_evaluations"] == 2
    shorter[-1]["learning_rate"] *= .1
    with pytest.raises(ValueError, match="learning rates differ"):
        summary.compare_prefixes(full, shorter)
