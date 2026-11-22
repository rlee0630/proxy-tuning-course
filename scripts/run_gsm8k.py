"""Paired GSM8K pilot followed by selected full-test runs on one CUDA device."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import random

import torch

from eval.gsm.scoring import score_answer
from modeling.qwen_proxy import QwenProxy, REVISIONS
from modeling.uncertainty import Gate, METRICS, score


DATA_REVISION = "740312add88f781978c0658806c59bc2815b9866"
BASELINES = ("large_only", "full_proxy")
METHODS = (*BASELINES, *METRICS)
FIXED_QUESTIONS = 5
FIXED_LENGTH = 64
CALIBRATION_SIZE = 16
SEED = 42


def calibrate(engine, train, indices, limit, target):
    samples = []

    def observe(logits):
        samples.append(torch.stack([score(logits, name) for name in METRICS]))

    for index in indices:
        engine.generate(train[index]["question"], "large_only", limit, observe=observe)
    values = torch.stack(samples).cpu()
    thresholds = {}
    for column, metric in enumerate(METRICS):
        quantile = 1 - target if metric == "entropy" else target
        thresholds[metric] = values[:, column].quantile(quantile).item()
    return thresholds


def record(stream, row):
    stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
    stream.flush()


def read_journal(stream):
    # A newline commits one completed generation. A killed writer can leave a partial tail.
    stream.seek(0)
    rows = []
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            if line:
                stream.truncate(start)
            return rows
        rows.append(json.loads(line))


def decode(engine, question, method, thresholds, limit, fixed=False):
    if method in BASELINES:
        return engine.generate(question, method, limit, fixed=fixed)
    gate = Gate(method, thresholds[method])
    return engine.generate(question, "adaptive_proxy", limit, fixed=fixed, gate=gate)


def measure(engine, test, indices, methods, thresholds, limit, kind, stream, results):
    fixed = kind == "fixed"
    for i in indices:
        # Rotate which model goes first on each paired question.
        offset = i % len(methods)
        for method in methods[offset:] + methods[:offset]:
            key = (kind, i, method)
            if key in results:
                continue
            item = test[i]
            output = decode(engine, item["question"], method, thresholds, limit, fixed)
            row = dict(kind=kind, index=i, method=method, seconds=output.seconds,
                       tokens=len(output.ids), proxy_steps=output.proxy_steps,
                       small_tokens=output.small_tokens, catchup_ms=output.catchup_ms)
            if not fixed:
                prediction, gold, correct = score_answer(output.text, item["answer"])
                row.update(text=output.text, prediction=prediction, gold=gold, correct=correct)
            record(stream, row)
            results[key] = row
        if (i + 1) % 10 == 0:
            print(f"{kind}: {i + 1}/{indices.stop} questions", flush=True)


def summarize(indices, methods, results, kind="task"):
    table = {}
    for method in methods:
        sums = Counter()
        for i in indices:
            row = results[kind, i, method]
            for field in ("correct", "seconds", "tokens", "proxy_steps", "small_tokens", "catchup_ms"):
                sums[field] += row.get(field, 0)
        n = len(indices)
        table[method] = dict(correct=sums["correct"], accuracy=100 * sums["correct"] / n,
                             seconds=sums["seconds"] / n, tokens=sums["tokens"] / n,
                             proxy=100 * sums["proxy_steps"] / sums["tokens"],
                             small_tokens=sums["small_tokens"] / n, catchup_ms=sums["catchup_ms"] / n)
    return table


def show_table(title, table, fixed=False):
    print(f"\n{title}\nmethod              acc(%)   sec/q   speedup   ON(%)   tok/q   small tok/q   catch-up ms/q")
    full = table["full_proxy"]["seconds"]
    for name, m in table.items():
        acc = "—" if fixed else f"{m['accuracy']:.2f}"
        print(f"{name:17} {acc:>8} {m['seconds']:7.3f} {full/m['seconds']:8.3f} "
              f"{m['proxy']:7.2f} {m['tokens']:7.1f} {m['small_tokens']:13.1f} {m['catchup_ms']:15.2f}")


def plot(panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False,
                             constrained_layout=True)
    for axis, (title, table) in zip(axes.flat, panels):
        for name, m in table.items():
            axis.scatter(m["seconds"], m["accuracy"], color=colors[name], label=name, s=60)
        axis.set(title=title, xlabel="Mean end-to-end latency (s/question)", ylabel="GSM8K accuracy (%)")
        axis.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(args):
    engine = QwenProxy()
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", revision=DATA_REVISION)
    train, test = data["train"], data["test"]
    calibration_indices = random.Random(SEED).sample(range(len(train)), CALIBRATION_SIZE)
    settings = dict(kind="settings", protocol=1, models=REVISIONS, gsm8k=DATA_REVISION,
                    gpu=torch.cuda.get_device_name(), torch=version("torch"), cuda=torch.version.cuda,
                    transformers=version("transformers"), datasets=version("datasets"),
                    pilot_size=args.pilot_size, max_new_tokens=args.max_new_tokens, target=args.target_rate,
                    calibration_train_indices=calibration_indices, fixed_length=FIXED_LENGTH)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "gsm8k.jsonl").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_journal(stream)
        if rows and rows[0] != settings:
            raise ValueError("Settings differ from the saved run. Choose a new --output directory.")
        if not rows:
            record(stream, settings)
        if len(rows) >= 2:
            thresholds = rows[1]["thresholds"]
        else:
            thresholds = calibrate(engine, train, calibration_indices, args.max_new_tokens, args.target_rate)
            record(stream, dict(kind="calibration", thresholds=thresholds))
        print("Train-calibrated thresholds", thresholds, flush=True)
        results = {(r["kind"], r["index"], r["method"]): r for r in rows[2:]}
        for method in METHODS:
            decode(engine, "What is three times four?", method, thresholds, 8, fixed=True)

        pilot_ids = range(args.pilot_size)
        fixed_ids = range(FIXED_QUESTIONS)
        measure(engine, test, pilot_ids, METHODS, thresholds, args.max_new_tokens, "task", stream, results)
        measure(engine, test, fixed_ids, METHODS, thresholds, FIXED_LENGTH, "fixed", stream, results)
        pilot = summarize(pilot_ids, METHODS, results)
        fixed = summarize(fixed_ids, METHODS, results, "fixed")
        show_table(f"Pilot (n={len(pilot_ids)})", pilot)
        show_table(f"Fixed {FIXED_LENGTH} tokens (n={len(fixed_ids)})", fixed, fixed=True)
        panels = [(f"Pilot (n={len(pilot_ids)})", pilot)]
        figure = args.output / "accuracy-latency.png"
        plot(panels, figure)
        full = pilot["full_proxy"]
        viable = [m for m in METRICS if pilot[m]["seconds"] < full["seconds"]
                  and pilot[m]["correct"] >= full["correct"] - 1
                  and fixed[m]["seconds"] < fixed["full_proxy"]["seconds"]]
        if not viable:
            print("No adaptive method qualified for full evaluation.")
            return
        best = min(viable, key=lambda m: (pilot[m]["seconds"], -pilot[m]["correct"]))
        print("Selected adaptive method:", best, flush=True)
        if args.pilot_only:
            return
        selected = (*BASELINES, best)
        remaining = range(args.pilot_size, len(test))
        measure(engine, test, remaining, selected, thresholds, args.max_new_tokens, "task", stream, results)
        overall = summarize(range(len(test)), selected, results)
        show_table(f"Full test (n={len(test)})", overall)
        show_table(f"Excluding selection pilot (n={len(remaining)})", summarize(remaining, selected, results))
        plot([*panels, (f"Full test (n={len(test)})", overall)], figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-size", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--target-rate", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("results/gsm8k"))
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if not 50 <= args.pilot_size <= 100 or args.max_new_tokens < 1 or not 0 < args.target_rate < 1:
        parser.error("Use 50–100 pilot questions, a positive token limit, and a target rate in (0, 1).")
    run(args)


if __name__ == "__main__":
    main()
