"""DS-1000 subset grading and reports from the same five draws per problem."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
import time

import numpy as np

from .analysis import candidate, write_csv
from .frozen_sampling import plot_sampling, sampling_rows
from .grader import GradingEnvironmentError
from .protocol import BASELINES
from .store import ROOT, save_json


def write_split(path, tasks, split):
    counts = {phase: Counter(tasks[t]["library"] for t in ids) for phase, ids in split.items()}
    rows = [dict(library=lib, calibration=counts["calibration"][lib], test=counts["test"][lib],
                 subset=counts["calibration"][lib] + counts["test"][lib])
            for lib in sorted(counts["test"].keys() | counts["calibration"].keys())]
    write_csv(path / "library-split.csv", rows)


def grade_pending(db, grader, tasks, rows, phase, methods):
    if "grader_image" not in {r[1] for r in db.execute("PRAGMA table_info(samples)")}:
        db.execute("ALTER TABLE samples ADD COLUMN grader_image TEXT")
    db.execute("""CREATE TABLE IF NOT EXISTS grading_errors
                  (at REAL, phase TEXT, method TEXT, seed INTEGER, task TEXT, draw INTEGER,
                   kind TEXT, image TEXT, detail TEXT)""")
    def grade(row):
        try:
            return grader.grade(tasks[row["task"]], row["solution"]), None, None
        except (RuntimeError, OSError) as exc:
            kind = "grading_environment" if isinstance(exc, GradingEnvironmentError) else "docker_infrastructure"
            return None, kind, str(exc)

    # Generation is paused during grading. Each answer still gets a fresh container.
    completed = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        while batch := list(islice(rows, 12)):
            errors = []
            for row, (verdict, kind, detail) in zip(batch, pool.map(grade, batch)):
                if verdict is not None:
                    db.execute("UPDATE samples SET verdict=?, grader_image=? WHERE rowid=?",
                               (verdict, grader.image, row["rowid"]))
                    completed += 1
                else:
                    key = tuple(row[k] for k in ("phase", "method", "seed", "task", "draw"))
                    db.execute("INSERT INTO grading_errors VALUES (?,?,?,?,?,?,?,?,?)",
                               (time.time(), *key, kind, grader.image, detail))
                    errors.append(f"{kind} {key}: {detail}")
            if errors:
                raise RuntimeError("\n".join(errors))
            if completed % 60 == 0:
                print(f"Graded {phase} {', '.join(methods)}: {completed} pending answers completed", flush=True)


def report(exp):
    db, cfg, path = exp.db, exp.cfg, exp.path
    thresholds = {candidate(m, r): (m, r) for m in cfg.metrics for r in cfg.target_rates}
    import json
    cuts = json.loads(db.execute("SELECT value FROM meta WHERE key='thresholds'").fetchone()[0])
    primary = exp.frozen()["primary"]
    gates = {name: (metric, cuts[name]) for name, (metric, _) in thresholds.items()}
    cal, _ = sampling_rows(db, cfg, exp.dataset, "calibration", cfg.calibration_seed,
                           exp.split["calibration"], gates)
    for row in cal:
        if row["metric"]:
            name = row["method"]
            row.update(target_rate=thresholds[name][1], eligible=row["pass_at_5_delta"] >= -cfg.allowed_drop-1e-12,
                       selected=bool(primary[row["metric"]] and primary[row["metric"]]["method"] == name))
    write_csv(path / "calibration.csv", cal)
    for metric in cfg.metrics:
        write_csv(path / f"calibration-{metric}.csv", [r for r in cal if r["metric"] in (None, metric)])

    ids = exp.split["test"]
    gates = {s["method"]: (m, s["threshold"]) for m, s in primary.items() if s}
    rows, estimates = sampling_rows(db, cfg, exp.dataset, "test", cfg.test_seeds[0], ids, gates)
    by_method = {r["method"]: dict(r, status="evaluated") for r in rows}
    rows = [by_method[m] for m in BASELINES]
    for metric in cfg.metrics:
        selected = primary[metric]
        if selected:
            rows.append(dict(by_method[selected["method"]], target_rate=selected["target_rate"]))
        else:
            rows.append(dict(method=metric, metric=metric, status="no_eligible_threshold", problems=0))
    write_csv(path / "test-summary.csv", rows)
    libraries = np.array([exp.tasks[t]["library"] for t in ids])
    by_lib = []
    for lib in sorted(set(libraries)):
        mask = libraries == lib
        for row in rows:
            name = row["method"]
            item = dict(library=lib, method=name, status=row["status"], test_split_problems=int(mask.sum()))
            if name in by_method:
                item.update(problems=int(mask.sum()), **{f"pass_at_{k}": float(results[name][0][mask].mean())
                                                          for k, results in estimates.items()})
            else:
                item["problems"] = 0
            by_lib.append(item)
    write_csv(path / "test-by-library.csv", by_lib)
    with (ROOT / cfg.humaneval_comparison).open(newline="") as f:
        human = list(csv.DictReader(f))
    comparison = []
    fields = ("problems", "pass_at_1", "pass_at_3", "pass_at_5", "pass_at_5_delta",
              "seconds_per_completion", "speedup_vs_full", "proxy_rate", "threshold")
    for dataset, data, calibration in (("HumanEval", human, "greedy/pass@1"), ("DS-1000", rows, "sampling/pass@5")):
        n_test = next(int(r["problems"]) for r in data if r["method"] == "full_proxy")
        for r in data:
            comparison.append(dict(dataset=dataset, test_split_problems=n_test, threshold_calibration=calibration,
                                   method=r.get("metric") or r["method"], status=r.get("status", "evaluated"),
                                   **{k: r.get(k) for k in fields}))
    write_csv(path / "humaneval-vs-ds1000.csv", comparison)
    plot_sampling(rows, path, "DS-1000")
    counts = dict(db.execute("SELECT verdict,count(*) FROM samples GROUP BY verdict"))
    seconds = db.execute("SELECT sum(seconds) FROM samples").fetchone()[0]
    started = json.loads(db.execute("SELECT value FROM meta WHERE key='started_at'").fetchone()[0])
    from .store import remember
    finished = db.execute("SELECT value FROM meta WHERE key='finished_at'").fetchone()
    end = json.loads(finished[0]) if finished else time.time()
    remember(db, "finished_at", end)
    save_json(path / "decision.json", dict(primary="pass@5", frozen=primary, methods=rows, verdicts=counts,
              generated=sum(counts.values()), graded=sum(counts.values()), generation_seconds=seconds,
              started_at=started, finished_at=end, elapsed_wall_seconds=end-started))
    print(f"Finished DS-1000: {sum(counts.values())} graded; {seconds:.1f}s generation; {end-started:.1f}s elapsed",
          flush=True)
