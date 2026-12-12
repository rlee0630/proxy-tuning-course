"""Fixed code-completion protocols and deterministic problem-level splits."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import random
import tomllib

from modeling.uncertainty import CODE_METRICS


DATASETS = {
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"),
    "ds1000": ("xlangai/DS-1000", "5971d92ccc491efd513c72e5f80e1e97a07a269b"),
}
BASELINES = ("large_only", "expert_only", "full_proxy")
STOPS = {
    "humaneval": ("\ndef ", "\nclass ", "\nif __name__", "\nprint("),
    "ds1000": ("</code>", "\nEND SOLUTION"),
}


@dataclass(frozen=True)
class Config:
    datasets: list[str]
    metrics: list[str]
    test_seeds: list[int]
    split_seed: int
    calibration_seed: int
    calibration_fraction: float
    target_rates: list[float]
    matched_rates: list[float]
    samples: int
    temperature: float | None
    top_p: float | None
    max_new_tokens: int
    alpha: float
    allowed_drop: float
    calibration_limit: int
    test_limit: int
    bootstrap_draws: int
    diagnostic_tasks: int
    rollout_pairs: int
    decoding: str = "sampling"
    evaluation: str = "pass@10"
    frozen_from: str | None = None
    subset_size: int | None = None
    subset_seed: int | None = None
    humaneval_comparison: str | None = None

    @property
    def score_key(self):
        return self.evaluation.replace("@", "_at_")

    @classmethod
    def read(cls, args):
        with args.config.open("rb") as stream:
            data = tomllib.load(stream)
        for key in cls.__dataclass_fields__:
            if getattr(args, key, None) is not None:
                data[key] = getattr(args, key)
        if data.get("decoding") == "greedy":
            data.update(temperature=None, top_p=None)
        c = cls(**data)
        if c.subset_size is not None and (c.datasets != ["ds1000"] or not 1 < c.subset_size < 1000
                or type(c.subset_seed) is not int or c.frozen_from or c.samples != 5
                or c.decoding != "sampling" or c.evaluation != "pass@5" or len(c.test_seeds) != 1
                or any((c.calibration_limit, c.test_limit, c.matched_rates, c.diagnostic_tasks, c.rollout_pairs))):
            raise ValueError("DS-1000 subset requires calibrated sampling/pass@5 and a single test seed")
        lists = [(c.datasets, "datasets"), (c.metrics, "metrics"), (c.test_seeds, "test_seeds")]
        if not c.frozen_from:
            lists.append((c.target_rates, "target_rates"))
        for values, name in lists:
            if not isinstance(values, list) or not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be a nonempty list of unique values")
        if set(c.datasets) - DATASETS.keys() or set(c.metrics) - set(CODE_METRICS):
            raise ValueError("Unknown dataset or uncertainty metric")
        if not isinstance(c.matched_rates, list) or len(set(c.matched_rates)) != len(c.matched_rates):
            raise ValueError("matched_rates must be a list of unique rates")
        integer_fields = [c.samples, c.max_new_tokens, c.diagnostic_tasks, c.rollout_pairs, c.bootstrap_draws,
                          c.calibration_limit, c.test_limit, c.split_seed, c.calibration_seed, *c.test_seeds]
        if any(type(n) is not int for n in integer_fields):
            raise ValueError("Seeds, counts and limits must be integers")
        if c.decoding not in ("greedy", "sampling") or c.evaluation not in ("pass@1", "pass@5", "pass@10"):
            raise ValueError("Unsupported decoding or evaluation")
        minimum = int(c.evaluation.split("@")[1])
        if c.frozen_from and (c.decoding != "sampling" or c.evaluation != "pass@5" or c.samples != 5
                              or len(c.test_seeds) != 1 or c.target_rates or c.matched_rates
                              or any((c.diagnostic_tasks, c.rollout_pairs, c.calibration_limit, c.test_limit))):
            raise ValueError("Frozen pass@5 uses five test draws, one seed, and no calibration or diagnostics")
        if c.samples < minimum or c.max_new_tokens < 1 or c.bootstrap_draws < 1:
            raise ValueError(f"{c.evaluation} needs at least {minimum} sample(s); limits must be positive")
        if min(c.calibration_limit, c.test_limit, c.diagnostic_tasks, c.rollout_pairs) < 0:
            raise ValueError("Limits must be nonnegative")
        if c.decoding == "sampling" and not (0 < c.top_p <= 1 and math.isfinite(c.temperature) and c.temperature > 0):
            raise ValueError("Invalid sampling temperature or top_p")
        if not (0 < c.calibration_fraction < 1 and 0 <= c.allowed_drop <= 1 and math.isfinite(c.alpha)
                and all(0 < rate < 1 for rate in [*c.target_rates, *c.matched_rates])):
            raise ValueError("Invalid sampling, gate budget, or selection parameters")
        return c

    def settings(self, dataset):
        data = asdict(self)
        data.pop("datasets")  # Selecting a second dataset does not invalidate the first.
        if not self.frozen_from:
            data.pop("frozen_from")
        if self.subset_size is None:
            for key in ("subset_size", "subset_seed", "humaneval_comparison"):
                data.pop(key)
        return dict(data, dataset=dataset, source=DATASETS[dataset], stops=STOPS[dataset])


def stable_seed(*parts):
    data = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % (2**63)


def get_tasks(dataset):
    from datasets import load_dataset

    source, revision = DATASETS[dataset]
    table = load_dataset(source, revision=revision, split="test")
    tasks = {}
    for row in table:
        if dataset == "humaneval":
            task = {k: row[k] for k in ("task_id", "prompt", "entry_point", "test")}
            task["library"] = "Python"
        else:
            meta = row["metadata"]
            if isinstance(meta, str):
                meta = json.loads(meta)
            task = dict(task_id=str(meta["problem_id"]), library=meta["library"],
                        metadata=meta, prompt=row["prompt"], code_context=row["code_context"])
        if task["task_id"] in tasks:
            raise ValueError(f"Duplicate problem ID {task['task_id']}")
        tasks[task["task_id"]] = task
    return tasks


def split_tasks(tasks, config, dataset):
    """Largest-remainder allocation gives the requested total across library strata."""
    groups = defaultdict(list)
    for key, task in sorted(tasks.items()):
        groups[task["library"]].append(key)
    quota = {lib: len(ids) * config.calibration_fraction for lib, ids in groups.items()}
    counts = {lib: int(n) for lib, n in quota.items()}
    target = min(len(tasks)-1, max(1, round(len(tasks) * config.calibration_fraction)))
    remainder = sorted(groups, key=lambda lib: (-(quota[lib] - counts[lib]), lib))
    for lib in remainder[:target - sum(counts.values())]:
        counts[lib] += 1
    cal, test = [], []
    for lib, ids in sorted(groups.items()):
        random.Random(stable_seed(config.split_seed, dataset, lib)).shuffle(ids)
        cal.extend(ids[:counts[lib]])
        test.extend(ids[counts[lib]:])
    for name, ids in (("calibration", cal), ("test", test)):
        random.Random(stable_seed(config.split_seed, dataset, name)).shuffle(ids)
    return {"calibration": cal[:config.calibration_limit or None], "test": test[:config.test_limit or None]}


def sample_subset(tasks, cfg, dataset):
    if len(tasks) != 1000:
        raise ValueError(f"Expected 1,000 DS-1000 tasks, found {len(tasks)}")
    sampling = replace(cfg, calibration_fraction=cfg.subset_size / len(tasks), split_seed=cfg.subset_seed)
    ids = split_tasks(tasks, sampling, dataset + "/subset")["calibration"]
    return {i: tasks[i] for i in ids}


def solution(dataset, raw):
    # Preserve HumanEval function-body indentation and DS-1000 assignment syntax.
    code = raw
    first, newline, rest = raw.lstrip().partition("\n")
    if newline and first.strip().lower() in ("```", "```py", "```python"):
        code = rest
    code = code.split("```", 1)[0]
    for marker in STOPS[dataset]:
        code = code.split(marker, 1)[0]
    if dataset == "ds1000":
        code = code.replace("<code>", "")
    return code


def test_program(dataset, task, code):
    if dataset == "humaneval":
        return task["prompt"] + code + "\n" + task["test"] + "\ncheck(" + task["entry_point"] + ")\n"
    context = task["code_context"]
    program = context + "\ncode = " + repr(code) + "\ntest_execution(code)\n"
    if "test_string(" in context:
        program += "test_string(code)\n"
    return program
