"""Rebuild per-seed held-out KL, paired comparisons and learning curves."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def write(name, rows):
    with (HERE/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load_selection(selection_name, pin=False):
    path = HERE / (selection_name + ".yaml")
    selection = yaml.safe_load(path.read_text())
    entries = selection["runs"]
    study = Path(selection["study"]).name
    verify_pinned_runs(ROOT, [dict(e,study=study) for e in entries])
    outcomes, curves, teachers = [], {}, {}
    for e in entries:
        run = ROOT/selection["study"]/"runs"/e["run_id"]
        record = json.loads((run/"record.json").read_text())
        coord = (e["teacher"],e["teacher_seed"],e["student"])
        base = {k:e[k] for k in ("teacher","teacher_seed","student","student_seed","run_id")}
        if coord in curves:
            raise ValueError(f"Duplicated coordinate {coord}")
        curves[coord] = {}
        if record["status"] != "complete":
            outcomes.append(dict(**base,status=record["status"],step=None,training_tokens=None,kl_nats=None))
            continue
        raw=(run/"teacher_kl.json").read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if pin:
            e["kl_sha256"]=digest
        elif e.get("kl_sha256") != digest:
            raise ValueError(f"Unpinned KL measurements in {run}")
        probe=json.loads(raw)
        ref=probe["reference"]
        if (ref["teacher"],ref["teacher_seed"]) != coord[:2]:
            raise ValueError(f"Teacher mismatch in {run}")
        if "architecture" in selection:
            model = yaml.safe_load((run/"config.yaml").read_text())["model"]
            desired = selection["architecture"]
            degree = desired["degree"] if e["student"] == "poly" else None
            extra_mismatch = any(model[k] != desired[k] for k in desired if k not in ("num_layers", "degree"))
            if (ref.get("architecture") != desired or model["num_layers"] != desired["num_layers"]
                    or model["attention_degree"] != degree or extra_mismatch):
                raise ValueError("Run architecture differs from the selection")
        if "fixed_coefficients" in selection:
            expected_fixed = selection["fixed_coefficients"] if e["teacher"] == "poly" else None
            if ref.get("fixed_coefficients") != expected_fixed:
                raise ValueError("Run teacher fixed_coefficients differs from the selection")
        previous = teachers.setdefault(coord[:2], ref)
        for field in ("teacher", "teacher_seed", "parameters_sha256", "test_manifest_sha256",
                      "test_sequences", "predictions"):
            if previous[field] != ref[field]:
                raise ValueError(f"Student pair evaluated on different {field}")
        temperature = selection.get("temperature", 1)
        if ref.get("temperature", 1) != temperature:
            raise ValueError("Run uses a different target temperature")
        scalar_checks = ["teacher_to_uniform_kl", "swapped_attention_kl"]
        if temperature != 1:
            scalar_checks.extend(("teacher_entropy_nats", "teacher_top1_probability", "teacher_to_unigram_kl"))
        for field in scalar_checks:
            np.testing.assert_allclose(previous[field], ref[field], rtol=0, atol=1e-8 / temperature**2)
        if e["teacher"] == "poly":
            # One score near a root can round to either sign on different GPU executions.
            np.testing.assert_allclose(previous["negative_fractions_by_layer_head"],
                                       ref["negative_fractions_by_layer_head"], rtol=0, atol=2e-6)
        if sorted(map(int,probe["evaluations"]))!=selection["steps"]:
            raise ValueError("Missing checkpoint measures")
        for step in selection["steps"]:
            meas=probe["evaluations"][str(step)]
            if not np.isclose(np.mean(meas["kl_by_position"]),meas["kl_nats"],atol=1e-10):
                raise ValueError("Position-wise mean KL mismatch")
            curves[coord][step]=meas["kl_nats"]
            outcomes.append(dict(**base,status="complete",step=step,training_tokens=meas["train_tokens"],
                                 kl_nats=meas["kl_nats"]))
    if pin:
        path.write_text(yaml.safe_dump(selection,sort_keys=False))
    return selection, outcomes, curves, teachers


def summarize(pin=False, extension=False, *, selection_name=None):
    name = selection_name or ("extension" if extension else "selection")
    prefix = "" if name == "selection" else name + "_"
    selection, outcomes, curves, teachers = _load_selection(name, pin=pin)
    entries = selection["runs"]
    write(prefix + "learning_curves.csv",outcomes)
    pairs=[]
    figure,axes=plt.subplots(1,2,figsize=(8,3.7),sharey=True,layout="constrained")
    for axis,family in zip(axes,("poly","exp"),strict=True):
        seeds=sorted({e["teacher_seed"] for e in entries if e["teacher"]==family})
        for seed in seeds:
            poly,exp=(curves[family,seed,s].get(selection["steps"][-1]) for s in ("poly","exp"))
            ref=teachers.get((family,seed),{})
            neg=ref.get("negative_fractions_by_layer_head")
            cold_diagnostics = {}
            if selection.get("temperature", 1) != 1:
                cold_diagnostics = {k: ref.get(k) for k in ("temperature", "teacher_entropy_nats",
                                    "teacher_top1_probability", "teacher_to_unigram_kl")}
                for baseline, key in (("uniform", "teacher_to_uniform_kl"), ("unigram", "teacher_to_unigram_kl")):
                    for model, kl in (("poly", poly), ("exp", exp)):
                        gap = ref.get(key)
                        cold_diagnostics[f"{model}_{baseline}_gap_closed"] = 1 - kl / gap if kl is not None and gap else None
            pairs.append(dict(**cold_diagnostics, teacher=family,seed=seed,poly_terminal_kl=poly,exp_terminal_kl=exp,
                              exp_minus_poly_kl=exp-poly if poly is not None and exp is not None else None,
                              uniform_kl=ref.get("teacher_to_uniform_kl"),swapped_kernel_kl=ref.get("swapped_attention_kl"),
                              negative_weight_fraction=float(np.mean(neg)) if neg is not None else None))
        for student,color in [("exp","#146d8a"),("poly","#a04b21")]:
            paths=[list(curves[family,s,student].values()) for s in seeds if curves[family,s,student]]
            if paths:
                xs=np.array(selection["steps"])*32*64/1e6
                for ys in paths:
                    axis.plot(xs,ys,lw=.8,alpha=.3,color=color)
                axis.plot(xs,np.mean(paths,axis=0),color=color,marker="o",ms=4,
                          label="Exponential student" if student=="exp" else "Polynomial student")
        poly_title = selection.get("poly_title", "Signed polynomial teachers")
        axis.set_title(poly_title if family=="poly" else "Exponential teachers")
        axis.set_xlabel("Training tokens (millions)")
        axis.grid(axis="y",alpha=.22)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Teacher-to-student KL (nats per token)")
    axes[0].legend(frameon=False,fontsize=8)
    figure.savefig(HERE/(prefix + "teacher_kl.png"),dpi=160,metadata={"Software":"Matplotlib"})
    plt.close(figure)
    write(prefix + "paired_terminal.csv",pairs)


def summarize_fixed_poly_combined():
    lin_sel, _, lin_curves, _ = _load_selection("narrow_l2_linear")
    cnc_sel, _, cnc_curves, _ = _load_selection("narrow_l2_concave")
    if lin_sel["steps"] != cnc_sel["steps"]:
        raise ValueError("Linear and concave selections use different step grids")
    exp_ids = lambda sel: {(e["teacher_seed"], e["student"]): e["run_id"]
                           for e in sel["runs"] if e["teacher"] == "exp"}
    if exp_ids(lin_sel) != exp_ids(cnc_sel):
        raise ValueError("Linear and concave selections use different exponential control runs")
    steps = lin_sel["steps"]
    xs = np.array(steps) * 32 * 64 / 1e6
    panels = (
        (r"Fixed linear $p(s) = s$", lin_sel, lin_curves, "poly"),
        (r"Fixed concave $p(s) = 1 + s - s^2$", cnc_sel, cnc_curves, "poly"),
        (r"Exponential control $e^s$", lin_sel, lin_curves, "exp"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True, layout="constrained")
    for axis, (title, sel, curves, family) in zip(axes, panels, strict=True):
        seeds = sorted({e["teacher_seed"] for e in sel["runs"] if e["teacher"] == family})
        for student, color in [("exp", "#146d8a"), ("poly", "#a04b21")]:
            paths = [list(curves[family, s, student].values()) for s in seeds if curves[family, s, student]]
            if paths:
                for ys in paths:
                    axis.plot(xs, ys, lw=.8, alpha=.3, color=color)
                axis.plot(xs, np.mean(paths, axis=0), color=color, marker="o", ms=4,
                          label="Exponential student" if student == "exp" else "Polynomial student")
        axis.set_title(title)
        axis.set_xlabel("Training tokens (millions)")
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Teacher-to-student KL (nats per token)")
    axes[0].legend(frameon=False, fontsize=8.5)
    figure.savefig(HERE / "narrow_l2_fixed_poly_teacher_kl.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(figure)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pin-kl",action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--extension", action="store_const", const="extension", dest="selection_name")
    group.add_argument("--temperature-01", action="store_const", const="temperature_01", dest="selection_name")
    group.add_argument("--two-layer-degree-8", action="store_const", const="two_layer_degree_8", dest="selection_name")
    group.add_argument("--narrow-l2-linear", action="store_const", const="narrow_l2_linear", dest="selection_name")
    group.add_argument("--narrow-l2-concave", action="store_const", const="narrow_l2_concave", dest="selection_name")
    group.add_argument("--narrow-l2-fixed-poly", action="store_true")
    args = p.parse_args()
    if args.narrow_l2_fixed_poly:
        summarize_fixed_poly_combined()
    else:
        summarize(args.pin_kl, selection_name=args.selection_name)
