"""Selective proxy-tuning for code completion. The default stage only prints a plan."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
import shutil
import tarfile
import time
import zlib

import numpy as np
import torch

from eval.code.analysis import candidate, compare_full, report, select, summarize, write_csv
from eval.code.grader import Grader
from eval.code.frozen_sampling import read_reference, sampling_report
from eval.code.protocol import BASELINES, DATASETS, STOPS, Config, solution, stable_seed
from eval.code.store import KEY, ROOT, SAMPLE_COLUMNS, attach_baselines, directory, manifest, open_run, remember, save_json
from modeling.qwen_proxy import QwenProxy
from modeling.uncertainty import CODE_METRICS, Gate, score


def saved(db, key):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def inference_environment():
    return dict(gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                cuda=torch.version.cuda, packages={k: version(k) for k in
                ("torch", "transformers", "tokenizers", "numpy", "datasets")})


class Experiment:
    def __init__(self, cfg, dataset, path, db, tasks, split, defer_grading=False):
        self.cfg, self.dataset, self.path = cfg, dataset, path
        self.db, self.tasks, self.split = db, tasks, split
        self.defer_grading = defer_grading
        self.engine = self.grader = None
        self.warmed = set()
        self.shared_baselines = False

    def models(self):
        if self.engine is None:
            self.engine = QwenProxy(code=True)
            remember(self.db, "inference_environment", inference_environment())
        return self.engine

    def evaluator(self):
        if self.grader is None:
            if not shutil.which("docker"):
                raise RuntimeError("Docker CLI is required for grading. See README for the CPU grader images.")
            self.grader = Grader(self.dataset)
            remember(self.db, "grader_image", self.grader.image)
        return self.grader

    def generate(self, prompt, mode, gate, rng_seed, limit, prefix_ids=(), observe=None):
        engine = self.models()
        options = dict(gate=gate, alpha=self.cfg.alpha, stops=STOPS[self.dataset])
        generator = warm_rng = None
        if self.cfg.decoding == "sampling":
            options.update(temperature=self.cfg.temperature, top_p=self.cfg.top_p)
            generator = torch.Generator(device="cuda:0").manual_seed(rng_seed)
            warm_rng = torch.Generator(device="cuda:0").manual_seed(1)
        warm_key = (mode, gate.metric if gate else None)
        if warm_key not in self.warmed:
            engine.generate("def add(a, b):\n", mode, 4, generator=warm_rng, fixed=True, **options)
            self.warmed.add(warm_key)
        return engine.generate(prompt, mode, limit, generator=generator, prefix_ids=prefix_ids, observe=observe, **options)

    def one(self, key, gate, *, prefix_ids=()):
        phase, method, seed, task_id, draw = key
        task = self.tasks[task_id]
        row = self.db.execute(f"SELECT 1 FROM samples WHERE {KEY}", key).fetchone()
        if row:
            return
        share = self.shared_baselines and method in BASELINES and phase in ("test", "calibration")
        if share:
            copied = self.db.execute(f"INSERT OR IGNORE INTO samples ({SAMPLE_COLUMNS}) "
                                     f"SELECT {SAMPLE_COLUMNS} FROM shared.generations WHERE {KEY}", key)
            if copied.rowcount:
                return
        # Same draw seed across methods; independent draws, including after a restart.
        rng_seed = stable_seed(self.dataset, phase, seed, task_id, draw)
        mode = "adaptive_proxy" if gate else method
        # Keep references for one completion. All four reductions, transfers and
        # persistence happen after the synchronized inference timer, with no replay.
        collect = (self.cfg.decoding == "greedy" or self.cfg.subset_size is not None
                   ) and phase == "calibration" and method == "large_only"
        logits = []
        out = self.generate(task["prompt"], mode, gate, rng_seed,
                            self.cfg.max_new_tokens - len(prefix_ids), prefix_ids, logits.append if collect else None)
        scores = None
        if collect:
            values = torch.stack([torch.stack([score(base, m) for m in CODE_METRICS]) for base in logits])
            scores = zlib.compress(values.cpu().numpy().astype("<f4", copy=False).tobytes())
            logits.clear()
        ids = [*prefix_ids, *out.ids] if prefix_ids else out.ids
        raw = (self.engine.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
               if prefix_ids else out.text)
        code = solution(self.dataset, raw)
        self.db.execute("""
            INSERT INTO samples (phase,method,seed,task,draw,raw,solution,ids,seconds,n,
              on_steps,expert_tokens,anti_tokens,catchup_ms,scores) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (*key, raw, code, json.dumps(ids), out.seconds, len(out.ids), out.proxy_steps,
              out.expert_tokens, out.anti_tokens, out.catchup_ms, scores))
        if share:
            self.db.execute(f"INSERT OR IGNORE INTO shared.generations SELECT {SAMPLE_COLUMNS} "
                            f"FROM samples WHERE {KEY}", key)

    def grade(self, phase, methods=None):
        # Iterate the immutable rowid, so a retry resumes at ungraded samples.
        sql = "SELECT rowid,phase,method,seed,task,draw,solution FROM samples WHERE phase=? AND verdict IS NULL"
        params = [phase]
        if methods:
            sql += " AND method IN (" + ",".join("?" for _ in methods) + ")"
            params.extend(methods)
        print(f"Grading {phase}: {', '.join(methods) if methods else 'all methods'}", flush=True)
        rows = self.db.execute(sql + " ORDER BY rowid", params)
        if self.cfg.subset_size is not None:
            from eval.code.ds1000 import grade_pending
            grade_pending(self.db, self.evaluator(), self.tasks, rows, phase, methods or ["all"])
            return
        for row in rows:
            grader = self.evaluator()
            share = self.shared_baselines and row["method"] in BASELINES and phase in ("test", "calibration")
            key = (phase, row["method"], row["seed"], row["task"], row["draw"], grader.image)
            previous = self.db.execute(f"SELECT verdict FROM shared.grades WHERE {KEY} AND image=?", key).fetchone() if share else None
            if previous:
                verdict = previous["verdict"]
            else:
                verdict = grader.grade(self.tasks[row["task"]], row["solution"])
                if share:
                    self.db.execute("INSERT OR IGNORE INTO shared.grades VALUES (?,?,?,?,?,?,?)", (*key, verdict))
            self.db.execute("UPDATE samples SET verdict=? WHERE rowid=?", (verdict, row["rowid"]))

    def measure(self, phase, methods, seeds):
        print(f"{phase}: {', '.join(methods)}", flush=True)
        if not self.defer_grading:
            self.evaluator()
        for seed in seeds:
            tasks = list(self.split[phase])
            random.Random(stable_seed("order", self.dataset, phase, seed)).shuffle(tasks)
            for i, task in enumerate(tasks, 1):
                for draw in range(self.cfg.samples):
                    order = list(methods)
                    random.Random(stable_seed("order", self.dataset, phase, seed, task, draw)).shuffle(order)
                    for method in order:
                        self.one((phase, method, seed, task, draw), methods[method])
                if i % 10 == 0 or i == len(tasks):
                    print(f"{self.dataset} {phase} seed={seed} {', '.join(methods)}: {i}/{len(tasks)} problems", flush=True)

    def baselines(self, methods=BASELINES, phase="calibration"):
        if self.cfg.decoding == "greedy" and not self.shared_baselines:
            env = inference_environment() if torch.cuda.is_available() else saved(self.db, "inference_environment")
            if env:
                remember(self.db, "inference_environment", env)
                attach_baselines(self.db, self.cfg, self.dataset, env)
                self.shared_baselines = True
        seeds = [self.cfg.calibration_seed] if phase == "calibration" else self.cfg.test_seeds
        self.measure(phase, dict.fromkeys(methods), seeds)
        if not self.defer_grading:
            self.grade(phase, methods)
            tasks = self.split[phase]
            rows = []
            for seed in seeds:
                completed = self.db.execute("""
                    SELECT method FROM samples WHERE phase=? AND seed=?
                    GROUP BY method HAVING count(verdict)=?
                """, (phase, seed, len(tasks) * self.cfg.samples))
                results = {r["method"]: summarize(self.db, phase, seed, r["method"], tasks, self.cfg)
                           for r in completed if r["method"] in BASELINES}
                for values, row in results.values():
                    if "full_proxy" in results:
                        compare_full(values, row, *results["full_proxy"], self.cfg, stable_seed("ci", self.dataset, seed))
                    rows.append(row)
            filename = "baselines.csv" if phase == "calibration" else "test-baselines.csv"
            write_csv(self.path / filename, rows)

    def thresholds(self):
        existing = saved(self.db, "thresholds")
        if existing is not None:
            return existing
        # Replay the measured base samples outside the generation timer. One FP32
        # value per metric per token; no vocabulary-sized tensors stored on disk.
        columns = CODE_METRICS if self.cfg.decoding == "greedy" or self.cfg.subset_size else self.cfg.metrics
        chunks = []
        for task in self.split["calibration"]:
            for draw in range(self.cfg.samples):
                key = ("calibration", "large_only", self.cfg.calibration_seed, task, draw)
                row = self.db.execute(f"SELECT ids,scores FROM samples WHERE {KEY}", key).fetchone()
                if not row:
                    raise ValueError("Calibration base samples are incomplete")
                blob = row["scores"]
                if blob is None:
                    if self.cfg.subset_size is not None:
                        raise ValueError(f"Missing token uncertainties in saved DS-1000 base sample {key}")
                    trace = self.models().replay(self.tasks[task]["prompt"], json.loads(row["ids"]), with_proxy=False)
                    scores = [torch.stack([score(base, m) for m in columns]) for base, _ in trace]
                    arr = torch.stack(scores).cpu().numpy().astype("<f4", copy=False)
                    blob = zlib.compress(arr.tobytes())
                    self.db.execute(f"UPDATE samples SET scores=? WHERE {KEY}", (blob, *key))
                chunks.append(np.frombuffer(zlib.decompress(blob), dtype="<f4").reshape(-1, len(columns)))
        values = np.concatenate(chunks)
        thresholds = {candidate(m, rate): float(np.quantile(values[:, columns.index(m)], 1-rate))
                      for m in self.cfg.metrics for rate in self.cfg.target_rates}
        remember(self.db, "thresholds", thresholds)
        return thresholds

    def calibrate(self):
        frozen = saved(self.db, "frozen")
        if frozen is None:
            self.baselines()
            thresholds = self.thresholds()
            methods = {candidate(m, r): Gate(m, thresholds[candidate(m, r)])
                       for m in self.cfg.metrics for r in self.cfg.target_rates}
            self.measure("calibration", methods, [self.cfg.calibration_seed])
            if self.defer_grading:
                print("Calibration generations saved. Repeat calibrate with grading enabled to freeze.")
                return
            self.grade("calibration")
            frozen = select(self.db, self.cfg, self.split["calibration"], thresholds, self.path)
            remember(self.db, "frozen", frozen)
        save_json(self.path / "frozen.json", frozen)
        print("Frozen primary and matched-rate comparisons (null = no qualifying primary)", frozen)

    def run_calibrated(self):
        self.baselines()
        self.baselines(phase="test")
        thresholds = self.thresholds()
        merged = {"primary": {}, "matched": {str(r): {} for r in self.cfg.matched_rates}}
        for metric in self.cfg.metrics:
            key = "frozen:" + metric
            selection = saved(self.db, key)
            if selection is None:
                methods = {candidate(metric, rate): Gate(metric, thresholds[candidate(metric, rate)])
                           for rate in self.cfg.target_rates}
                self.measure("calibration", methods, [self.cfg.calibration_seed])
                self.grade("calibration", methods)
                selection = select(self.db, self.cfg, self.split["calibration"], thresholds,
                                   self.path, metric_only=metric)
                remember(self.db, key, selection)
            merged["primary"].update(selection["primary"])
            for rate, choices in selection["matched"].items():
                merged["matched"][rate].update(choices)
            save_json(self.path / "frozen.json", merged)
            print(f"Frozen {metric}: {selection['primary'][metric]}", flush=True)
            self.test_selection(selection, include_baselines=False)
        remember(self.db, "frozen", merged)
        select(self.db, self.cfg, self.split["calibration"], thresholds, self.path)
        self.summarize()
        if self.cfg.diagnostic_tasks:
            self.diagnostics()

    def frozen(self):
        frozen = saved(self.db, "frozen")
        if frozen is None:
            raise ValueError("Complete calibration and freeze thresholds before accessing test outcomes.")
        return frozen

    def test(self):
        self.test_selection(self.frozen(), include_baselines=True)

    def test_selection(self, frozen, *, include_baselines):
        methods = dict.fromkeys(BASELINES) if include_baselines else {}
        for choices in (frozen["primary"], *frozen["matched"].values()):
            for metric, selected in choices.items():
                if selected is not None:
                    methods[selected["method"]] = Gate(metric, selected["threshold"])
        if methods:
            self.measure("test", methods, self.cfg.test_seeds)
            if not self.defer_grading:
                self.grade("test", methods)

    def summarize(self):
        if self.cfg.subset_size is not None:
            from eval.code.ds1000 import report as ds_report
            ds_report(self)
            return
        report(self.db, self.cfg, self.dataset, self.split["test"], self.frozen(), self.path)

    def diagnostics(self):
        cfg = self.cfg
        if not cfg.diagnostic_tasks:
            return
        frozen = self.frozen()["primary"]
        thresholds = saved(self.db, "thresholds")
        nearest = min(cfg.target_rates, key=lambda r: abs(r-0.5))
        cuts = {m: (s["threshold"] if s else thresholds[candidate(m, nearest)]) for m, s in frozen.items()}
        # Selection depends only on IDs/seed, never on observed correctness.
        tasks = sorted(self.split["test"], key=lambda t: stable_seed("diagnose", self.dataset, t))[:cfg.diagnostic_tasks]
        complete = self.db.execute("SELECT count(verdict) FROM samples WHERE phase='test' AND method='large_only'").fetchone()[0]
        if complete != len(self.split["test"]) * len(cfg.test_seeds) * cfg.samples:
            raise ValueError("Complete test generation and grading before diagnostics.")
        cases, rollouts = [], []
        if cfg.rollout_pairs:
            self.evaluator()
        tmp = self.path / "prefixes.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "library", "seed", "draw", "prefix_generated_tokens", "base_top1",
                             "proxy_top1", "changed", "total_variation", *cfg.metrics])
            for task_id in tasks:
                task = self.tasks[task_id]
                for seed in cfg.test_seeds:
                    key = ("test", "large_only", seed, task_id, 0)
                    row = self.db.execute(f"SELECT ids,verdict,solution FROM samples WHERE {KEY}", key).fetchone()
                    ids = json.loads(row["ids"])
                    trace = self.models().replay(task["prompt"], ids, with_proxy=True, alpha=cfg.alpha)
                    low = Counter()
                    for step, (base, proxy) in enumerate(trace):
                        vals = [score(base, m) for m in cfg.metrics]
                        tv = (base.softmax(0) - proxy.softmax(0)).abs().sum() / 2
                        *uncertainties, distance = torch.stack([*vals, tv]).tolist()
                        b, p = base.argmax().item(), proxy.argmax().item()
                        writer.writerow([task_id, task["library"], seed, 0, step, b, p, int(b != p),
                                         distance, *uncertainties])
                        for m, val in zip(cfg.metrics, uncertainties):
                            low[m] += val <= cuts[m]
                    other_draws_pass_rate = self.db.execute("""
                        SELECT avg(verdict='passed') FROM samples WHERE phase='test' AND method='large_only'
                        AND seed=? AND task=? AND draw!=0
                    """, (seed, task_id)).fetchone()[0]
                    for m in cfg.metrics:
                        cases.append(dict(task=task_id, library=task["library"], seed=seed, draw=0,
                                          passed=row["verdict"] == "passed", tokens=len(ids), metric=m,
                                          threshold=cuts[m], threshold_source="frozen" if frozen[m] else "calibration_budget",
                                          confident_fraction=low[m]/len(ids), other_draws_pass_rate=other_draws_pass_rate,
                                          solution=row["solution"]))
                    if cfg.rollout_pairs:
                        prefix = ids[:len(ids)//2]
                        for draw in range(cfg.rollout_pairs):
                            for method in ("large_only", "full_proxy"):
                                key = ("rollout", method, seed, task_id, draw)
                                self.one(key, None, prefix_ids=prefix)
                            rollouts.append(dict(task=task_id, seed=seed, source_draw=0, prefix_tokens=len(prefix),
                                                 rollout=draw))
        tmp.replace(self.path / "prefixes.csv")
        cases.sort(key=lambda row: (row["metric"], row["passed"], -row["confident_fraction"]))
        write_csv(self.path / "confidence-and-outcomes.csv", cases)
        if rollouts:
            self.grade("rollout")
            for row in rollouts:
                for method in ("large_only", "full_proxy"):
                    key = ("rollout", method, row["seed"], row["task"], row["rollout"])
                    row[method] = self.db.execute(f"SELECT verdict FROM samples WHERE {KEY}", key).fetchone()[0]
            write_csv(self.path / "paired-rollouts.csv", rollouts)


def archive(path, dest):
    dest = dest.expanduser().resolve()
    if dest.is_relative_to(path.resolve()):
        raise ValueError("Choose an archive destination outside the run directory")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{path.parent.name}-{path.name}.tar.gz"
    tmp = target.with_suffix(".partial")
    with tarfile.open(tmp, "w:gz") as tar:
        for item in sorted(path.iterdir()):
            if item.is_file() and item.name != ".lock" and not item.name.endswith(".tmp"):
                tar.add(item, arcname=item.name)
    tmp.replace(target)
    print("Saved archive", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("plan", "prepare", "baselines", "calibrate", "test", "report", "diagnose", "run", "export")
    parser.add_argument("stage", nargs="?", choices=stages, default="plan")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selective_code.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/selective-code")
    parser.add_argument("--archive-dir", type=Path, help="Mounted Drive or local archive directory for export")
    parser.add_argument("--defer-grading", action="store_true",
                        help="Only save generations for this stage; rerun without this flag to grade/resume")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--metrics", nargs="+", choices=CODE_METRICS)
    parser.add_argument("--decoding", choices=("greedy", "sampling"))
    parser.add_argument("--evaluation", choices=("pass@1", "pass@5", "pass@10"))
    parser.add_argument("--methods", nargs="+", choices=BASELINES, help="Which calibration baselines to run")
    parser.add_argument("--seeds", dest="test_seeds", type=int, nargs="+")
    parser.add_argument("--target-rates", type=float, nargs="+")
    parser.add_argument("--matched-rates", type=float, nargs="*", help="Secondary matched-call-rate comparisons")
    for name in ("split-seed", "calibration-seed", "samples", "max-new-tokens", "calibration-limit",
                 "test-limit", "bootstrap-draws", "diagnostic-tasks", "rollout-pairs"):
        parser.add_argument("--" + name, type=int)
    for name in ("temperature", "top-p", "alpha", "allowed-drop", "calibration-fraction"):
        parser.add_argument("--" + name, type=float)
    args = parser.parse_args()
    try:
        cfg = Config.read(args)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.stage == "export" and args.archive_dir is None:
        parser.error("export requires --archive-dir")
    if args.defer_grading and args.stage not in ("baselines", "calibrate", "test"):
        parser.error("--defer-grading is available for baselines, calibrate and test")
    if args.methods and args.stage != "baselines":
        parser.error("--methods applies to the baselines stage")
    for dataset in cfg.datasets:
        spec = manifest(cfg, dataset)
        if cfg.subset_size is not None:
            spec["humaneval_summary_sha256"] = sha256((ROOT / cfg.humaneval_comparison).read_bytes()).hexdigest()
        reference = None
        if cfg.frozen_from:
            if args.stage in ("calibrate", "diagnose"):
                parser.error("Frozen sampling only uses the stored test split and thresholds")
            reference = read_reference(cfg, spec)
            spec["frozen_reference"] = reference.provenance
            spec["source_sha256"]["eval/code/frozen_sampling.py"] = sha256(
                (ROOT / "eval/code/frozen_sampling.py").read_bytes()).hexdigest()
        path = directory(args.output, dataset, spec)
        if reference and path.resolve().is_relative_to((ROOT / cfg.frozen_from).resolve()):
            parser.error("Choose an output directory outside the greedy reference run")
        print(dataset, path, flush=True)
        if args.stage == "plan":
            if reference:
                test = reference.provenance["test_problems"]
                per_method = test * cfg.samples * len(cfg.test_seeds)
                base = per_method * len(BASELINES)
                selective = per_method * len(reference.selection["primary"])
                print(f"{test} saved test problems × {cfg.samples} draws; {per_method} per method; "
                      f"0 calibration, {base:,} baseline and {selective:,} selective generations")
                print(f"Total generations: {base + selective:,}")
                continue
            n = cfg.subset_size or {"humaneval": 164, "ds1000": 1000}[dataset]
            cal = max(1, min(n-1, round(cfg.calibration_fraction*n)))
            test = min(n-cal, cfg.test_limit or n)
            cal = min(cal, cfg.calibration_limit or n)
            candidates = len(cfg.metrics) * len(cfg.target_rates)
            max_test_gates = len(cfg.metrics) * min(len(cfg.target_rates), 1 + len(cfg.matched_rates))
            cal_generations = cal * cfg.samples * (len(BASELINES) + candidates)
            max_test_generations = test * cfg.samples * len(cfg.test_seeds) * (len(BASELINES) + max_test_gates)
            print(json.dumps(spec["settings"], ensure_ascii=False))
            print(f"{cal} calibration / {test} test problems; "
                  f"{cal_generations:,} calibration generations; up to {max_test_generations:,} test generations")
            min_test_methods = len(BASELINES) + (len(cfg.metrics) if cfg.matched_rates else 0)
            min_total = cal_generations + test * cfg.samples * len(cfg.test_seeds) * min_test_methods
            if cfg.subset_size is not None:
                print(f"Calibration baselines: {cal*cfg.samples*len(BASELINES):,}; "
                      f"candidates: {cal*cfg.samples*candidates:,}; "
                      f"test baselines: {test*cfg.samples*len(BASELINES):,}; "
                      f"test selective: 0 to {test*cfg.samples*max_test_gates:,}")
            print(f"Total generations: {min_total:,} to {cal_generations + max_test_generations:,}")
            continue
        create = args.stage in ("prepare", "baselines", "calibrate", "run")
        with open_run(path, spec, cfg, dataset, create=create,
                      snapshot_bytes=reference.snapshot if reference else None) as (db, tasks, split):
            print("Library counts", {k: dict(Counter(tasks[i]["library"] for i in v)) for k, v in split.items()})
            exp = Experiment(cfg, dataset, path, db, tasks, split, args.defer_grading)
            if cfg.subset_size is not None:
                from eval.code.ds1000 import write_split
                write_split(path, tasks, split)
                if args.stage in ("run", "baselines", "calibrate", "test") and saved(db, "started_at") is None:
                    remember(db, "started_at", time.time())
            if reference:
                remember(db, "frozen", reference.selection)
                remember(db, "inference_environment", reference.provenance["inference_environment"])
                remember(db, "grader_image", reference.provenance["grader_image"])
                save_json(path / "frozen.json", reference.selection)
                if args.stage in ("run", "baselines", "test"):
                    if saved(db, "started_at") is None:
                        remember(db, "started_at", time.time())
                    exp.baselines(args.methods or BASELINES, phase="test")
                if args.stage in ("run", "test"):
                    for metric in cfg.metrics:
                        choice = reference.selection["primary"][metric]
                        print(f"Using greedy {metric} threshold {choice['threshold']}", flush=True)
                        exp.test_selection({"primary": {metric: choice}, "matched": {}}, include_baselines=False)
                if args.stage in ("run", "report"):
                    sampling_report(db, cfg, dataset, split["test"], reference, path)
                    if saved(db, "finished_at") is None:
                        remember(db, "finished_at", time.time())
                    print(f"Elapsed wall time: {saved(db, 'finished_at')-saved(db, 'started_at'):.1f} seconds", flush=True)
                if args.stage == "export":
                    archive(path, args.archive_dir)
                del exp
                continue
            if args.stage == "run" and (cfg.decoding == "greedy" or cfg.subset_size is not None):
                exp.run_calibrated()
                del exp
                continue
            if args.stage == "baselines":
                exp.baselines(args.methods or BASELINES)
                if cfg.decoding == "greedy":
                    exp.baselines(args.methods or BASELINES, phase="test")
            if args.stage in ("calibrate", "run"):
                exp.calibrate()
            if args.stage in ("test", "run"):
                exp.test()
            if args.stage in ("report", "run"):
                exp.summarize()
            if args.stage in ("diagnose", "run"):
                exp.diagnostics()
            if args.stage == "export":
                archive(path, args.archive_dir)
            del exp


if __name__ == "__main__":
    main()
