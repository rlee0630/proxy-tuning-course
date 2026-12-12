"""Problem-level accuracy, timing, calibration selection, and paired inference."""
import csv
from math import comb

import numpy as np

from .protocol import BASELINES, stable_seed
from .store import save_json


def candidate(metric, rate):
    return f"{metric}@{float(rate)}"


def pass_at_k(n, correct, k):
    if not 1 <= k <= n or not 0 <= correct <= n:
        raise ValueError("pass@k requires 1 <= k <= n and 0 <= correct <= n")
    return 1 - comb(n - correct, k) / comb(n, k)


def summarize(db, phase, seed, method, tasks, cfg, *, k=None):
    samples = cfg.samples
    k = int(cfg.evaluation.split("@")[1]) if k is None else k
    rows = db.execute("""
      SELECT task, count(*) AS draws, count(verdict) AS graded, sum(verdict='passed') AS correct,
             sum(seconds) AS seconds, sum(n) AS tokens, sum(on_steps) AS on_steps,
             sum(expert_tokens) AS expert_tokens, sum(anti_tokens) AS anti_tokens,
             sum(catchup_ms) AS catchup_ms
      FROM samples WHERE phase=? AND seed=? AND method=? GROUP BY task
    """, (phase, seed, method)).fetchall()
    by_id = {r["task"]: r for r in rows}
    if set(by_id) != set(tasks) or any(r["draws"] != samples or r["graded"] != samples for r in rows):
        raise ValueError(f"Incomplete {phase}/{seed}/{method}. Complete generation and grading first.")
    correct = np.array([by_id[t]["correct"] for t in tasks])
    per_task = correct / samples if k == 1 else np.array([pass_at_k(samples, c, k) for c in correct])
    totals = {k: sum(r[k] for r in rows) for k in
              ("seconds", "tokens", "on_steps", "expert_tokens", "anti_tokens", "catchup_ms")}
    tokens, calls = totals["tokens"], totals["on_steps"]
    return per_task, dict(totals, method=method, seed=seed, problems=len(tasks),
                          completions=samples * len(tasks), passed_completions=int(correct.sum()),
                          successful_problems=int((correct > 0).sum()), **{f"pass_at_{k}": per_task.mean().item()},
                          seconds_per_problem=totals["seconds"] / len(tasks),
                          seconds_per_completion=totals["seconds"] / (samples * len(tasks)),
                          small_tokens=totals["expert_tokens"] + totals["anti_tokens"],
                          proxy_rate=calls / tokens, tokens_per_second=tokens / totals["seconds"],
                          base_forwards=0 if method == "expert_only" else tokens,
                          expert_forwards=tokens if method == "expert_only" else calls, anti_forwards=calls)


def compare_full(values, row, reference_values, full, cfg, seed):
    diff = values - reference_values
    row["delta"] = diff.mean().item()
    row["ci_low"], row["ci_high"] = paired_interval(diff, cfg.bootstrap_draws, seed)
    row["speedup_vs_full"] = full["seconds"] / row["seconds"]
    row["time_reduction_vs_full"] = 1 - row["seconds"] / full["seconds"]


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def select(db, cfg, task_ids, thresholds, directory, *, metric_only=None):
    baseline = {}
    for m in BASELINES:
        baseline[m] = summarize(db, "calibration", cfg.calibration_seed, m, task_ids, cfg)
    full_values, full = baseline["full_proxy"]
    ci_seed = stable_seed("ci", "calibration", cfg.calibration_seed)
    rows = []
    for values, row in baseline.values():
        compare_full(values, row, full_values, full, cfg, ci_seed)
        rows.append(row)
    frozen = {}
    matched = {str(rate): {} for rate in cfg.matched_rates}
    for metric in ([metric_only] if metric_only else cfg.metrics):
        viable = []
        for rate in cfg.target_rates:
            name = candidate(metric, rate)
            values, row = summarize(db, "calibration", cfg.calibration_seed, name, task_ids, cfg)
            row.update(metric=metric, target_rate=rate, threshold=thresholds[name])
            compare_full(values, row, full_values, full, cfg, ci_seed)
            rows.append(row)
            if row["delta"] >= -cfg.allowed_drop - 1e-12:
                viable.append(row)
        frozen[metric] = None
        if viable:
            best = min(viable, key=lambda r: (r["seconds"], -r[cfg.score_key], r["target_rate"]))
            frozen[metric] = {k: best[k] for k in ("method", "threshold", "target_rate")}
        for rate in cfg.matched_rates:
            candidates = (r for r in rows if r.get("metric") == metric)
            closest = min(candidates, key=lambda r: (abs(r["proxy_rate"] - rate), r["target_rate"]))
            matched[str(rate)][metric] = {k: closest[k] for k in
                                          ("method", "threshold", "target_rate", "proxy_rate")}
    if metric_only:
        write_csv(directory / f"calibration-{metric_only}.csv", rows)
    else:
        write_csv(directory / "calibration.csv", rows)
        plot_calibration(directory, cfg, rows, full)
    return {"primary": frozen, "matched": matched}


def plot_calibration(directory, cfg, rows, full):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for m in cfg.metrics:
        points = sorted((r for r in rows if r.get("metric") == m), key=lambda r: r["target_rate"])
        ax.plot([r["seconds"] / r["completions"] for r in points],
                [100 * r[cfg.score_key] for r in points], "o-", label=m)
        for r in points:
            ax.annotate(f"{r['target_rate']:.0%}", (r["seconds_per_completion"], 100*r[cfg.score_key]),
                        xytext=(3, 3), textcoords="offset points", fontsize=7)
    for r in rows[:len(BASELINES)]:
        ax.scatter(r["seconds"] / r["completions"], 100 * r[cfg.score_key], marker="x", label=r["method"])
    ax.axhline(100 * (full[cfg.score_key] - cfg.allowed_drop), color="gray", ls="--")
    ax.set(xlabel="Generation seconds / completion", ylabel=f"Calibration {cfg.evaluation} (%)")
    ax.legend(fontsize=8)
    fig.savefig(directory / "calibration.png", dpi=150)
    plt.close(fig)


def paired_interval(delta, draws, seed):
    rng = np.random.default_rng(seed)
    boot = []
    for first in range(0, draws, 128):
        idx = rng.integers(len(delta), size=(min(128, draws-first), len(delta)))
        boot.extend(delta[idx].mean(axis=1))
    return np.quantile(boot, [0.025, 0.975]).tolist()


def report(db, cfg, dataset, tasks, selection, directory):
    rows = []
    decisions = []
    primary = [s["method"] for s in selection["primary"].values() if s]
    roles = {}
    for rate, choices in selection["matched"].items():
        for s in choices.values():
            roles.setdefault(s["method"], []).append(rate)
    methods = list(dict.fromkeys([*BASELINES, *primary, *roles]))
    deltas = {m: [] for m in methods}
    for seed in cfg.test_seeds:
        scores, full = summarize(db, "test", seed, "full_proxy", tasks, cfg)
        for m in methods:
            values, row = summarize(db, "test", seed, m, tasks, cfg)
            diff = values - scores
            deltas[m].append(diff)
            compare_full(values, row, scores, full, cfg, stable_seed("ci", dataset, seed))
            row.update(primary=m in primary or m in BASELINES, matched_budgets=",".join(roles.get(m, [])))
            rows.append(row)
    for m in methods:
        group = [r for r in rows if r["method"] == m]
        full = [r for r in rows if r["method"] == "full_proxy"]
        # Equal seed weights for each problem; resample problem IDs, keeping pairings.
        diff = np.mean(deltas[m], axis=0)
        lo, hi = paired_interval(diff, cfg.bootstrap_draws, stable_seed("ci", dataset, "seed_mean"))
        secs = sum(r["seconds"] for r in group)
        tokens = sum(r["tokens"] for r in group)
        speedup = sum(r["seconds"] for r in full) / secs
        decisions.append(dict(method=m, status="evaluated", primary=m in primary or m in BASELINES,
                              matched_budgets=",".join(roles.get(m, [])), problems=len(tasks), seeds=len(group),
                              **{cfg.score_key: float(np.mean([r[cfg.score_key] for r in group])),
                                 f"seed_{cfg.score_key}_sd": float(np.std([r[cfg.score_key] for r in group]))},
                              delta=diff.mean().item(), ci_low=lo, ci_high=hi,
                              seconds=secs, seconds_per_completion=secs/sum(r["completions"] for r in group),
                              seconds_per_problem=secs/(len(tasks)*len(group)),
                              successful_problems=sum(r["successful_problems"] for r in group),
                              completions=sum(r["completions"] for r in group),
                              passed_completions=sum(r["passed_completions"] for r in group),
                              tokens=tokens, tokens_per_second=tokens/secs,
                              **{k: sum(r[k] for r in group) for k in ("small_tokens", "catchup_ms",
                                  "expert_tokens", "anti_tokens", "base_forwards", "expert_forwards", "anti_forwards")},
                              speedup_vs_full=speedup, proxy_rate=sum(r["on_steps"] for r in group)/tokens,
                              time_reduction_vs_full=1 - 1/speedup,
                              meets_quality=lo > -cfg.allowed_drop, faster=speedup > 1,
                              meets_both=lo > -cfg.allowed_drop and speedup > 1))
    by_method = {r["method"]: r for r in decisions}
    evaluations = list(decisions)
    decisions = [by_method[m] for m in BASELINES]
    for metric in cfg.metrics:
        s = selection["primary"][metric]
        if s:
            row = by_method[s["method"]]
            row.update(metric=metric, threshold=s["threshold"], target_rate=s["target_rate"])
            decisions.append(row)
        else:
            decisions.append(dict(method=metric, metric=metric, primary=True, status="no_eligible_threshold",
                                  problems=0))
    decisions.extend(by_method[m] for m in roles if m not in primary)
    write_csv(directory / "test-by-seed.csv", rows)
    write_csv(directory / "test-summary.csv", decisions)
    save_json(directory / "decision.json", dict(evaluation=cfg.evaluation, frozen=selection, methods=decisions))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(layout="constrained")
    n_samples = len(tasks) * len(cfg.test_seeds) * cfg.samples
    for row in evaluations:
        ax.scatter(row["seconds"]/n_samples, 100*row[cfg.score_key], label=row["method"])
    ax.set(xlabel="Generation seconds / completion", ylabel=f"Test {cfg.evaluation} (%)", title=dataset)
    ax.legend(fontsize=8)
    fig.savefig(directory / "test.png", dpi=150)
    plt.close(fig)
    if cfg.evaluation == "pass@1":
        for key, label, filename, scale in (
            (cfg.score_key, "Test pass@1 (%)", "test-pass-at-1.png", 100),
            ("seconds_per_problem", "Mean generation seconds / problem", "test-latency.png", 1),
            ("proxy_rate", "Test proxy call rate (%)", "test-proxy-rate.png", 100),
        ):
            fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
            plotted = [r for r in decisions if key != "proxy_rate" or r["method"] not in BASELINES]
            for i, r in enumerate(plotted):
                if r["status"] == "evaluated":
                    val = scale*r[key]
                    ax.barh(i, val, color="#37638a" if r["method"] in BASELINES else "#16786b")
                    ax.annotate(f"{val:.2f}", (val, i), xytext=(4, 0), textcoords="offset points", va="center")
                else:
                    ax.text(0, i, "No eligible threshold", va="center")
            ax.set_yticks(range(len(plotted)), [r.get("metric", r["method"]) for r in plotted])
            ax.invert_yaxis()
            ax.margins(x=0.18)
            ax.set_xlabel(label)
            fig.savefig(directory / filename, dpi=150)
            plt.close(fig)
    for r in decisions:
        if r["status"] != "evaluated":
            print(f"{r['method']:28} no eligible threshold")
            continue
        print(f"{r['method']:28} {cfg.evaluation}={r[cfg.score_key]:.3f}  Δ 95% CI "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  speedup={r['speedup_vs_full']:.3f}x")
