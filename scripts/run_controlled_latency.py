"""Paired, sampling-only HumanEval generation using a completed local reference."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import subprocess
import threading
import time
import tomllib
import traceback

os.environ["HF_HUB_OFFLINE"] = "1"

import torch

from eval.code.analysis import write_csv
from eval.code.protocol import BASELINES, STOPS, solution, stable_seed
from eval.code.store import ROOT, SCHEMA, SAMPLE_COLUMNS, remember, save_json
from modeling.qwen_proxy import CODE_REVISIONS, QwenProxy
from modeling.uncertainty import CODE_METRICS, Gate
from scripts.run_selective_code import inference_environment, saved

CONFIG = ROOT / "configs/humaneval_controlled_latency.toml"
GPU_FIELDS = {
    "utilization.gpu": "gpu_pct", "utilization.memory": "memory_pct",
    "clocks.current.graphics": "graphics_mhz", "clocks.current.sm": "sm_mhz",
    "clocks.current.memory": "memory_mhz", "temperature.gpu": "temperature_c",
    "power.draw": "power_w", "pstate": "pstate", "memory.used": "vram_mib",
}
EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
 id INTEGER PRIMARY KEY, start REAL NOT NULL, stop REAL, resume_at INTEGER, status TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS timings (
 seq INTEGER PRIMARY KEY, sample_rowid INTEGER UNIQUE NOT NULL REFERENCES samples(rowid),
 session INTEGER NOT NULL, position INTEGER, rng_seed INTEGER, start REAL, stop REAL,
 prompt_sha256 TEXT, prompt_tokens INTEGER);
CREATE VIEW IF NOT EXISTS answers AS
 SELECT s.*,t.seq,t.session,t.position,t.rng_seed,t.start,t.stop,t.prompt_sha256,t.prompt_tokens,
 n/seconds AS tokens_per_second,1.0*on_steps/n AS proxy_rate,
 CASE WHEN method='expert_only' THEN n ELSE on_steps END AS expert_forwards,
 on_steps AS anti_forwards,expert_tokens+anti_tokens AS small_tokens
 FROM samples s JOIN timings t ON s.rowid=t.sample_rowid;
"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def reference(config):
    ref = ROOT / config["reference"]
    snapshot = json.loads((ref / "problems.json").read_bytes())
    manifest = json.loads((ref / "manifest.json").read_bytes())
    settings = manifest["settings"]
    expected = dict(dataset="humaneval", decoding="sampling", evaluation="pass@5", test_seeds=[42],
                    samples=5, temperature=0.8, top_p=0.95, max_new_tokens=512, alpha=1.0)
    if any(settings[k] != v for k, v in expected.items()) or manifest["models"] != CODE_REVISIONS:
        raise ValueError("Reference differs from the requested sampling protocol")
    if list(STOPS["humaneval"]) != settings["stops"]:
        raise ValueError("Reference stop markers differ")
    for name in ("modeling/qwen_proxy.py", "modeling/lazy_cache.py", "modeling/uncertainty.py"):
        if manifest["source_sha256"][name] != digest(ROOT / name):
            raise ValueError(f"Reference inference source differs: {name}")
    frozen = json.loads((ref / "frozen.json").read_bytes())
    methods = [*BASELINES, *(frozen["primary"][m]["method"] for m in CODE_METRICS)]
    test = snapshot["splits"]["test"]
    with closing(readonly(ref / "samples.sqlite3")) as db:
        if (saved(db, "manifest") != manifest or saved(db, "frozen") != frozen
                or saved(db, "problems_sha256") != digest(ref / "problems.json")):
            raise ValueError("Reference files disagree with saved generation records")
        rows = db.execute("SELECT method,task,draw FROM samples WHERE phase='test' AND seed=42 ORDER BY rowid")
        keys = {(r["method"], r["task"], r["draw"]) for r in rows}
        if len(test) != 131 or keys != {(m,t,i) for m in methods for t in test for i in range(5)}:
            raise ValueError("Reference needs all seven methods and all five draws of 131 test tasks")
        environment = saved(db, "inference_environment")
    with (ref / "test-summary.csv").open() as f:
        summary = {r["method"]: r for r in csv.DictReader(f)}
    for item in frozen["primary"].values():
        if float(summary[item["method"]]["threshold"]) != item["threshold"]:
            raise ValueError("Reference test thresholds disagree")
    return snapshot, manifest, frozen, methods, environment


def balanced_orders(methods, blocks, seed):
    # Independently randomize a Latin square for every seven problem/draw blocks.
    rng = random.Random(seed)
    orders = []
    while len(orders) < blocks:
        labels = rng.sample(methods, len(methods))
        cols = rng.sample(range(len(labels)), len(labels))
        for offset in rng.sample(range(len(labels)), len(labels)):
            orders.append([labels[(col + offset) % len(labels)] for col in cols])
    return orders[:blocks]


def make_plan(config, out, snapshot, manifest, frozen, methods):
    tasks = random.Random(config["subset_seed"]).sample(snapshot["splits"]["test"], config["subset_size"])
    orders = iter(balanced_orders(methods, len(tasks)*5, config["order_seed"]))
    rows = []
    for task in tasks:
        for draw in range(5):
            for position, method in enumerate(next(orders), 1):
                rows.append(dict(seq=len(rows)+1, task=task, draw=draw, method=method, position=position,
                                 seed=42, rng_seed=stable_seed("humaneval", "test", 42, task, draw)))
    counts = Counter((r["method"], r["position"]) for r in rows)
    if (len(tasks), len(methods), len(rows)) != (30, 7, 1050) or set(counts.values()) != {21,22}:
        raise ValueError("Invalid run size or position balance")
    ref = ROOT / config["reference"]
    spec = dict(config=config, reference_files={f: digest(ref / f) for f in
                ("manifest.json","frozen.json","problems.json","test-summary.csv")},
                settings=manifest["settings"], models=manifest["models"], frozen=frozen,
                threshold_origin=manifest["settings"].get("frozen_from", config["reference"]),
                methods=methods, tasks=tasks, warmup="One sampled 4-token warm-up per method per session",
                timing="Original QwenProxy.generate synchronized internal seconds",
                runner_sha256=digest(Path(__file__)), plan_sha256=sha256(json.dumps(rows).encode()).hexdigest())
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError("Stored plan or generation protocol differs from the current run")
    save_json(path, spec)
    save_json(out / "selected-tasks.json", tasks)
    write_csv(out / "execution-plan.csv", rows)
    print("30 tasks × 5 draws × 7 methods = 1,050 measured generations; 150/method; "
          "450 baseline, 600 selective, 0 calibration. Positions per method: 21–22.", flush=True)
    return rows, spec


def smi(args):
    return subprocess.run(["nvidia-smi", "-i", "0", *args], capture_output=True,
                          text=True, timeout=8, check=True).stdout.strip()


def check_gpu():
    # WSL can omit compute process IDs. Also inspect active local inference entry points.
    processes = subprocess.check_output(["ps","-eo","pid=,comm=,args="], text=True).splitlines()
    for line in processes:
        pid, comm, *args = line.split(maxsplit=2)
        if int(pid) != os.getpid() and comm.startswith(("python","vllm","ollama","llama-server")) and args:
            if any(x in args[0] for x in ("scripts.run_", "run_selective_code.py", "run_gsm8k.py",
                                          "vllm", "ollama runner", "llama-server")):
                raise RuntimeError("Another inference process is active: " + line.strip())
    names = smi(["--query-compute-apps=pid,process_name","--format=csv,noheader"])
    if names and any(line.split(",")[0].strip().isdigit() for line in names.splitlines()):
        raise RuntimeError("GPU compute processes already active: " + names)


@contextmanager
def telemetry(out, session, period):
    path = out / f"gpu-session-{session}.csv"
    fields = list(GPU_FIELDS)
    def query(fields):
        return smi(["--query-gpu="+",".join(fields), "--format=csv,noheader,nounits"]).split(", ")
    try:
        query(fields)
    except (OSError, subprocess.SubprocessError):
        fields = []
        for field in GPU_FIELDS:
            try:
                query([field])
                fields.append(field)
            except (OSError, subprocess.SubprocessError):
                pass
    stop = threading.Event()
    def collect():
        with path.open("w", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", *(GPU_FIELDS[k] for k in fields), "query_error"])
            while fields and not stop.is_set():
                start = time.time()
                try:
                    values = query(fields)
                    writer.writerow([(start+time.time())/2, *values, ""])
                except (OSError, subprocess.SubprocessError) as exc:
                    writer.writerow([time.time(), *([""]*len(fields)), str(exc)])
                stop.wait(max(0.05, period-(time.time()-start)))
    worker = threading.Thread(target=collect, name="gpu-telemetry")
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()


def measure(db, out, plan, spec, tasks, environment):
    done = [v[0] for v in db.execute("SELECT seq FROM timings ORDER BY seq")]
    if done != list(range(1, len(done)+1)):
        raise ValueError("Saved timings are not a contiguous prefix of the execution plan")
    if len(done) == len(plan):
        return
    check_gpu()
    actual = json.loads(json.dumps(inference_environment()))
    if actual != environment:
        raise RuntimeError(f"Inference environment differs: current {actual}, reference {environment}")
    with db:
        remember(db, "inference_environment", actual)
        db.execute("UPDATE sessions SET status='interrupted' WHERE status='running'")
        session = db.execute("INSERT INTO sessions(start,resume_at,status) VALUES(?,?,'running')",
                             (time.time(),len(done)+1)).lastrowid
    current = "model loading"
    try:
        with telemetry(out, session, spec["config"]["telemetry_seconds"]):
            engine = QwenProxy(code=True)
            engine.prepare("full_proxy")
            settings = spec["settings"]
            options = dict(alpha=settings["alpha"], temperature=settings["temperature"],
                           top_p=settings["top_p"], stops=STOPS["humaneval"])
            gates = {v["method"]: Gate(m, v["threshold"]) for m,v in spec["frozen"]["primary"].items()}
            def generate(method, prompt, rng_seed, limit, warm=False):
                gate = gates.get(method)
                rng = torch.Generator(device="cuda:0").manual_seed(rng_seed)
                return engine.generate(prompt, "adaptive_proxy" if gate else method, limit, gate=gate,
                                       generator=rng, fixed=warm, **options)
            info = {}
            for task in spec["tasks"]:
                prompt = tasks[task]["prompt"]
                info[task] = (sha256(prompt.encode()).hexdigest(),
                              len(engine.tokenizer(prompt, add_special_tokens=False).input_ids))
            current = "warm-up"
            for method in spec["methods"]:
                generate(method, "def add(a, b):\n", 1, 4, warm=True)
            print(f"Session {session}, warm-up complete, starting at answer {len(done)+1}", flush=True)
            for row in plan[len(done):]:
                current = row
                task, method = row["task"], row["method"]
                start = time.time()
                result = generate(method, tasks[task]["prompt"], row["rng_seed"], settings["max_new_tokens"])
                stop = time.time()
                values = ("test", method, row["seed"], task, row["draw"], result.text, solution("humaneval",result.text),
                          json.dumps(result.ids), result.seconds, len(result.ids), result.proxy_steps,
                          result.expert_tokens, result.anti_tokens, result.catchup_ms, None)
                with db:
                    sample = db.execute(f"INSERT INTO samples({SAMPLE_COLUMNS}) VALUES ({','.join('?'*len(values))})",
                                        values).lastrowid
                    db.execute("INSERT INTO timings VALUES(?,?,?,?,?,?,?,?,?)",
                               (row["seq"],sample,session,row["position"],row["rng_seed"],start,stop,*info[task]))
                if row["seq"] % 35 == 0:
                    print(f'{row["seq"]}/1050 measured answers saved', flush=True)
        with db:
            db.execute("UPDATE sessions SET stop=?,status='complete' WHERE id=?", (time.time(),session))
    except BaseException:
        with db:
            db.execute("UPDATE sessions SET stop=?,status='interrupted',error=? WHERE id=?",
                       (time.time(), f"{current}\n{traceback.format_exc()}", session))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan","run","report"))
    args = parser.parse_args()
    config = tomllib.loads(CONFIG.read_text())
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot, manifest, frozen, methods, environment = reference(config)
        plan, spec = make_plan(config, out, snapshot, manifest, frozen, methods)
        if args.stage == "plan":
            return
        if args.stage == "run":
            def interrupt(signum, frame):
                raise KeyboardInterrupt(f"Received signal {signum}")
            for sig in (signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, interrupt)
            with closing(sqlite3.connect(out / "samples.sqlite3")) as db:
                db.executescript(SCHEMA + EXTRA_SCHEMA)
                with db:
                    remember(db, "manifest", spec)
                measure(db, out, plan, spec, snapshot["problems"], environment)
        from eval.code.controlled_latency_report import report
        report(out, ROOT / config["reference"], spec)


if __name__ == "__main__":
    main()
