"""Write coefficient_optimization.json, the tables of the Coefficient optimization page (under Reference Polynomial):
how the polynomial coefficients train, from the runs' records.

    python3 site/data/coefficient_optimization.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import number, text
from polynomial import ROOT, RUNS, best

# query_optimization: per attention, its runs without W decay, with W decay 0.1, and with a, b and W decay 0.1
# (None: not run).
DECAY = (("Query", ("r2b22f2ff6461", "rca97cc9db8f2", "r68cac6f03d77")), ("Query-key", ("r501f5cca0d4c", "r79d829a16029", None)))
# query_optimization: the query model with a and b at their learning rate and at three times it.
COEFFICIENT_LR = (("Query", ("r2b22f2ff6461", "rb74fa2ebede6")),)
# coefficient_release: (run, query + W decay run, static run); both release on the same schedule.
RELEASE = (
    ("All degrees at once", "rd40b46f5dc9b", "r1c72e8860ade"),
    ("One degree at a time (0 → 8)", "rcc4f4e5d7abb", "r991a756da7a9"),
    ("No freeze", "r25fffc16c2f3", "r9c69dd7cfc8d"),
)
RELEASE_EXP = "r6a76e7fbde45"


def perplexity(run_id: str | None) -> dict:
    return number(best(run_id), 4, run_id) if run_id else text("—")


def release_update(run_id: str) -> str:
    """The update at which a run's learned coefficients start training ("—" when it learns none)."""
    config = json.loads((RUNS / run_id / "config.json").read_text())
    if config["model"].get("attention_coefficients") != "learned":
        return "—"
    start, end = config["optim"].get("coefficient_release_step"), config["optim"].get("coefficient_release_end_step")
    if start is None:
        return "1"
    return f"{start + 1:,}–{end + 1:,}" if end is not None else f"{start + 1:,}"


def release(query: str, static: str) -> str:
    """The release update both runs of a row share."""
    update = release_update(query)
    assert release_update(static) == update, (query, static)
    return update


def weight_decay() -> dict:
    return {"key": "weight-decay", "title": "Coefficient weight decay",
            "tables": [{"head": ["Attention", "Without <var>W</var> decay", "With <var>W</var> decay (0.1)",
                                 "With <var>a</var>, <var>b</var>, <var>W</var> decay (0.1)"],
                        "rows": [[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in DECAY]}]}


def learning_rate() -> dict:
    return {"key": "learning-rate", "title": "Coefficient learning rate",
            "tables": [{"head": ["Attention", "Coefficient LR ×1", "Coefficient LR ×3"], "compact": True,
                        "rows": [[text(label), *(perplexity(run_id) for run_id in runs)]
                                 for label, runs in COEFFICIENT_LR]}]}


def warmup() -> dict:
    rows = [[text(label), text(release(query, static)), perplexity(query), perplexity(static)]
            for label, query, static in RELEASE]
    rows.append([text("Exp baseline"), text("—"), {**perplexity(RELEASE_EXP), "colspan": 2}])
    return {"key": "release", "title": "Taylor warmup, then learned coefficients",
            "tables": [{"head": ["Run", "Release update", "Query + <var>W</var> decay", "Static"], "compact": True,
                        "rows": rows}]}


def main() -> None:
    data = {"coefficient_optimization": [weight_decay(), learning_rate(), warmup()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
