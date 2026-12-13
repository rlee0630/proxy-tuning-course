"""One immutable experiment protocol per directory, one durable record per sample."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

from modeling.qwen_proxy import CODE_REVISIONS

from .protocol import get_tasks, sample_subset, split_tasks


ROOT = Path(__file__).resolve().parents[2]
KEY = "phase=? AND method=? AND seed=? AND task=? AND draw=?"
SAMPLE_COLUMNS = ("phase,method,seed,task,draw,raw,solution,ids,seconds,n,on_steps,"
                  "expert_tokens,anti_tokens,catchup_ms,scores")
SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
 phase TEXT, method TEXT, seed INTEGER, task TEXT, draw INTEGER,
 raw TEXT NOT NULL, solution TEXT NOT NULL, ids TEXT NOT NULL,
 seconds REAL NOT NULL, n INTEGER NOT NULL, on_steps INTEGER NOT NULL,
 expert_tokens INTEGER NOT NULL, anti_tokens INTEGER NOT NULL, catchup_ms REAL NOT NULL,
 verdict TEXT, scores BLOB, PRIMARY KEY (phase,method,seed,task,draw)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def manifest(config, dataset):
    files = ("modeling/qwen_proxy.py", "modeling/lazy_cache.py", "modeling/uncertainty.py",
             "eval/code/protocol.py", "eval/code/store.py", "eval/code/worker.py", "eval/code/grader.py",
             "eval/code/Dockerfile", "eval/code/analysis.py", "scripts/run_selective_code.py")
    if config.subset_size is not None:
        files += ("eval/code/ds1000.py", "eval/code/ds1000_worker.py", "eval/code/frozen_sampling.py")
    return dict(protocol=1, settings=config.settings(dataset), models=CODE_REVISIONS,
                source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})


def directory(output, dataset, spec):
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if spec["settings"].get("subset_size"):
        parent = output / dataset / "sampling-pass5"
        matches = [p.parent for p in parent.glob("*/manifest.json")
                   if same_ds_generation(json.loads(p.read_bytes()), spec)]
        if len(matches) > 1:
            raise ValueError("Multiple compatible DS-1000 snapshots under this output")
        return matches[0] if matches else parent / digest[:16]
    if spec.get("frozen_reference"):
        return output / dataset / "sampling-pass5" / digest[:16]
    if spec["settings"].get("decoding") == "greedy":
        return output / dataset / "greedy" / digest[:16]
    return output / dataset / digest[:16]


def same_ds_generation(first, second):
    # Grader/report repairs may resume the exact same saved generations.
    # Keep all configuration, model, split, inference and selection hashes.
    revisable = {"eval/code/grader.py", "eval/code/ds1000_worker.py", "eval/code/ds1000.py",
                 "eval/code/store.py", "eval/code/Dockerfile"}
    def identity(spec):
        return dict(spec, source_sha256={p: h for p, h in spec["source_sha256"].items() if p not in revisable})
    return json.dumps(identity(first), sort_keys=True) == json.dumps(identity(second), sort_keys=True)


def attach_baselines(db, cfg, dataset, environment):
    # Baseline logits do not depend on a selective gate, evaluation k or output
    # directory. Use the same measured sample for every compatible greedy run.
    spec = manifest(cfg, dataset)
    signature = dict(decoding=cfg.decoding, models=spec["models"], environment=environment,
                     source=spec["settings"]["source"], stops=spec["settings"]["stops"],
                     alpha=cfg.alpha, max_new_tokens=cfg.max_new_tokens, version=1,
                     implementation={k: spec["source_sha256"][k] for k in
                                     ("modeling/qwen_proxy.py", "modeling/lazy_cache.py",
                                      "modeling/uncertainty.py", "eval/code/protocol.py")})
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / "results/selective-code/greedy-baselines" / dataset / (digest + ".sqlite3")
    cache.parent.mkdir(parents=True, exist_ok=True)
    db.execute("ATTACH DATABASE ? AS shared", (str(cache),))
    db.execute(f"CREATE TABLE IF NOT EXISTS shared.generations AS SELECT {SAMPLE_COLUMNS} FROM main.samples WHERE 0")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS shared.sample_key ON generations(phase,method,seed,task,draw)")
    db.execute("""CREATE TABLE IF NOT EXISTS shared.grades (
        phase TEXT, method TEXT, seed INTEGER, task TEXT, draw INTEGER, image TEXT, verdict TEXT,
        PRIMARY KEY (phase,method,seed,task,draw,image))""")


def remember(db, key, data):
    value = json.dumps(data, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO meta VALUES (?,?)", (key, value))
    previous = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0]
    if previous == value:
        return
    if key == "grader_image":
        stored = json.loads(db.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()[0])
        if stored["settings"].get("subset_size") and stored["settings"]["dataset"] == "ds1000":
            # Keep the original image on every already-graded answer; a new
            # worker can resolve pending environment/native exceptions.
            if "grader_image" not in {r[1] for r in db.execute("PRAGMA table_info(samples)")}:
                db.execute("ALTER TABLE samples ADD COLUMN grader_image TEXT")
            db.execute("UPDATE samples SET grader_image=? WHERE verdict IS NOT NULL AND grader_image IS NULL",
                       (json.loads(previous),))
            db.execute("UPDATE meta SET value=? WHERE key=?", (value, key))
            return
    raise ValueError(f"Saved {key} differs from this environment. Use a separate --output.")


@contextmanager
def open_run(path, spec, config, dataset, *, create, snapshot_bytes=None):
    if not create and not (path / "samples.sqlite3").is_file():
        raise ValueError(f"No prepared run at {path}. Check the configuration or prepare this run.")
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(path / "samples.sqlite3", isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.executescript(SCHEMA)
            manifest_key = "manifest"
            if config.subset_size and (path / "manifest.json").exists():
                original = json.loads((path / "manifest.json").read_bytes())
                if not same_ds_generation(original, spec):
                    raise ValueError("DS-1000 generation protocol differs from the stored run")
                if original != json.loads(json.dumps(spec)):
                    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
                    manifest_key = "revision:" + digest
                    revision_path = path / f"revision-{digest}.json"
                    if not revision_path.exists():
                        save_json(revision_path, spec)
            remember(db, manifest_key, spec)
            if not (path / "manifest.json").exists():
                save_json(path / "manifest.json", spec)
            snapshot = path / "problems.json"
            if not snapshot.exists():
                if snapshot_bytes is not None:
                    tmp = snapshot.with_suffix(".tmp")
                    tmp.write_bytes(snapshot_bytes)
                    tmp.replace(snapshot)
                else:
                    tasks = get_tasks(dataset)
                    if config.subset_size is not None:
                        tasks = sample_subset(tasks, config, dataset)
                    splits = split_tasks(tasks, config, dataset)
                    save_json(snapshot, dict(problems=tasks, splits=splits))
            contents = snapshot.read_bytes()
            if snapshot_bytes is not None and contents != snapshot_bytes:
                raise ValueError("Sampling problem snapshot differs from the frozen source")
            remember(db, "problems_sha256", hashlib.sha256(contents).hexdigest())
            data = json.loads(contents)
            yield db, data["problems"], data["splits"]
        finally:
            db.close()
