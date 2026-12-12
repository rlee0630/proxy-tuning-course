"""Test sampling using a completed greedy run's exact problems and gates."""
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from .analysis import compare_full, summarize, write_csv
from .protocol import BASELINES, stable_seed
from .store import ROOT, save_json


@dataclass
class Reference:
    snapshot: bytes
    selection: dict
    greedy: dict
    provenance: dict


def read_reference(cfg, spec):
    source = ROOT / cfg.frozen_from
    manifest = json.loads((source / "manifest.json").read_bytes())
    settings = manifest["settings"]
    if settings["decoding"] != "greedy" or settings["evaluation"] != "pass@1" or manifest["models"] != spec["models"]:
        raise ValueError(f"Incompatible greedy model or evaluation in {source}")
    for key in ("dataset", "source", "stops", "alpha", "max_new_tokens", "test_seeds", "split_seed", "calibration_seed"):
        if settings[key] != json.loads(json.dumps(spec["settings"][key])):
            raise ValueError(f"Greedy reference differs in {key}")
    for filename in ("modeling/qwen_proxy.py", "modeling/lazy_cache.py", "modeling/uncertainty.py", "eval/code/worker.py"):
        if manifest["source_sha256"][filename] != spec["source_sha256"][filename]:
            raise ValueError(f"Incompatible model, gate or scoring worker: {filename}")
    snapshot = (source / "problems.json").read_bytes()
    frozen = (source / "frozen.json").read_bytes()
    summary = (source / "test-summary.csv").read_bytes()
    selections = json.loads(frozen)
    with (source / "test-summary.csv").open(newline="") as f:
        greedy = {r["method"]: r for r in csv.DictReader(f)}
    data = json.loads(snapshot)
    splits = data["splits"]
    cal, test = set(splits["calibration"]), set(splits["test"])
    if (len(cal), len(test)) != (33, 131) or len(splits["test"]) != 131 or cal & test or cal | test != data["problems"].keys():
        raise ValueError("Expected the original 33/131 HumanEval partition")
    db = sqlite3.connect((source / "samples.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM meta")}
        actual = {r[0] for r in db.execute("SELECT task FROM samples WHERE phase='test' AND method='full_proxy' AND verdict IS NOT NULL")}
    finally:
        db.close()
    digest = hashlib.sha256(snapshot).hexdigest()
    if actual != test or meta["problems_sha256"] != digest or meta["frozen"] != selections or meta["manifest"] != manifest:
        raise ValueError("Greedy database and saved split/threshold files disagree")
    selected = {}
    for metric in cfg.metrics:
        gate = selections["primary"].get(metric)
        if not gate or not math.isfinite(gate["threshold"]):
            raise ValueError(f"Missing frozen threshold for {metric} in {source}")
        selected[metric] = gate
    for method in [*BASELINES, *(g["method"] for g in selected.values())]:
        if method not in greedy or int(greedy[method]["problems"]) != len(test) or greedy[method]["status"] != "evaluated":
            raise ValueError(f"Incomplete greedy comparison for {method}")
    provenance = dict(path=cfg.frozen_from, problems_sha256=digest, frozen_sha256=hashlib.sha256(frozen).hexdigest(),
                      summary_sha256=hashlib.sha256(summary).hexdigest(), grader_image=meta["grader_image"],
                      inference_environment=meta["inference_environment"], calibration_problems=len(cal), test_problems=len(test))
    return Reference(snapshot, {"primary": selected, "matched": {}}, greedy, provenance)


def sampling_rows(db, cfg, dataset, phase, seed, tasks, gates):
    methods = [*BASELINES, *gates]
    estimates = {k: {m: summarize(db, phase, seed, m, tasks, cfg, k=k) for m in methods} for k in (1, 3, 5)}
    rows = []
    for method in methods:
        row = estimates[5][method][1].copy()
        row.update(samples_per_problem=cfg.samples, metric=gates[method][0] if method in gates else None,
                   threshold=gates[method][1] if method in gates else None)
        for k, results in estimates.items():
            values, stats = results[method]
            comparison_stats = {}
            # Resample aligned problem IDs; each per-problem estimate uses all five draws.
            comparison_stats["seconds"] = stats["seconds"]
            compare_full(values, comparison_stats, *results["full_proxy"], cfg, stable_seed("ci", dataset, seed))
            row[f"pass_at_{k}"] = stats[f"pass_at_{k}"]
            for field in ("delta", "ci_low", "ci_high"):
                row[f"pass_at_{k}_{field}"] = comparison_stats[field]
            quality = comparison_stats["ci_low"] > -cfg.allowed_drop
            row[f"pass_at_{k}_meets_quality"] = quality
            row[f"pass_at_{k}_meets_both"] = quality and comparison_stats["speedup_vs_full"] > 1
        row.update(speedup_vs_full=comparison_stats["speedup_vs_full"],
                   time_reduction_vs_full=comparison_stats["time_reduction_vs_full"],
                   faster=comparison_stats["speedup_vs_full"] > 1)
        rows.append(row)
    return rows, estimates


def sampling_report(db, cfg, dataset, tasks, ref, path):
    seed, = cfg.test_seeds
    gates = {v["method"]: (metric, v["threshold"]) for metric, v in ref.selection["primary"].items()}
    rows, _ = sampling_rows(db, cfg, dataset, "test", seed, tasks, gates)
    comparison = []
    for row in rows:
        method = row["method"]
        old = ref.greedy[method]
        comparison.append(dict(method=method, greedy_pass_at_1=old["pass_at_1"], sampling_pass_at_1=row["pass_at_1"],
                               sampling_pass_at_3=row["pass_at_3"], sampling_pass_at_5=row["pass_at_5"],
                               greedy_seconds_per_completion=old["seconds_per_completion"],
                               sampling_seconds_per_completion=row["seconds_per_completion"],
                               greedy_proxy_rate=old["proxy_rate"], sampling_proxy_rate=row["proxy_rate"]))
    write_csv(path / "test-summary.csv", rows)
    write_csv(path / "greedy-vs-sampling.csv", comparison)
    save_json(path / "decision.json", dict(primary="pass@5", frozen=ref.selection, methods=rows))
    plot_sampling(rows, path)
    for row in rows:
        print(f"{row['method']:24} pass@1={row['pass_at_1']:.3f}  pass@3={row['pass_at_3']:.3f}  "
              f"pass@5={row['pass_at_5']:.3f}  speedup={row['speedup_vs_full']:.3f}x")


def plot_sampling(rows, path, dataset="HumanEval"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"large_only": "Base only", "expert_only": "Expert only", "full_proxy": "Full proxy",
             "entropy": "Entropy", "least_confidence": "Least confidence",
             "probability_gap": "Probability gap", "renyi2": "Rényi (order 2)"}
    labels = [names[r["metric"] or r["method"]] + (" (no eligible threshold)" if "pass_at_5" not in r else "")
              for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    y = np.arange(len(rows))
    for i, (k, color) in enumerate([(1, "#28618b"), (3, "#238578"), (5, "#c47c30")]):
        bars = ax.barh(y+(i-1)*0.25, [100*r.get(f"pass_at_{k}", np.nan) for r in rows], height=.24, color=color, label=f"pass@{k}")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel=f"{dataset} test • pass@k (%)", xlim=(0, 100))
    ax.legend()
    fig.savefig(path / "test-pass-at-k.png", dpi=150)
    plt.close(fig)
    for field, xlabel, file, multiplier in (
        ("seconds_per_completion", "Mean generation time per answer (s)", "test-latency.png", 1),
        ("proxy_rate", "Generated positions with proxy enabled (%)", "test-proxy-rate.png", 100),
        ("tokens_per_second", "Generated tokens per second", "test-tokens-per-second.png", 1),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        pairs = [(label, r) for label, r in zip(labels, rows) if field != "proxy_rate" or r["metric"]]
        bars = ax.barh([label for label, _ in pairs], [multiplier*r.get(field, np.nan) for _, r in pairs],
                       color=["#238578" if r["metric"] else "#28618b" for _, r in pairs])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.margins(x=.18)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        fig.savefig(path / file, dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, row in zip(labels, rows):
        ax.scatter(row.get("seconds_per_completion", np.nan), 100*row.get("pass_at_5", np.nan), s=60, label=label)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    ax.set(xlabel="Mean generation time per answer (s)", ylabel=f"{dataset} test pass@5 (%)")
    fig.savefig(path / "test-tradeoff.png", dpi=150)
    plt.close(fig)
