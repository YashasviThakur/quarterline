"""Re-grade every saved answer and add 95% ranges: python -m benchmark.verify

Needs no model, database or download. Fails if a saved mark differs from the grader's.
Ranges are bootstrap intervals over questions (10,000 resamples, fixed seed).
"""
import json

import numpy as np

from quarterline.data import ROOT

from . import score


def interval(values, rng):
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (10_000, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return values.mean(), low, high


def retrieval(path):
    """The 10-K files hold the passages each arm ranked; the score is recomputed from those."""
    runs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for k in (5, 10, 20):
            recall = len(set(row["top"][:k]) & set(row["gold"])) / len(set(row["gold"]))
            if abs(recall - row[f"recall@{k}"]) > 1e-9:
                raise SystemExit(f"{path.name}: saved recall differs for {row['arm']} question {row['id']}")
        runs.setdefault(row["arm"], {})[row["id"]] = row["recall@10"]
    rng = np.random.default_rng(0)
    print(f"\n{path.name}\n\n| arm | recall@10 (95% range) | graph minus this arm (95% range) |\n| --- | --- | --- |")
    for arm, marks in runs.items():
        ids = sorted(marks)
        mean, low, high = interval([marks[i] for i in ids], rng)
        gain = "-"
        if arm != "graph" and "graph" in runs:
            d, d_low, d_high = interval([runs["graph"][i] - marks[i] for i in ids], rng)
            gain = f"{d * 100:+.1f} ({d_low * 100:+.1f} to {d_high * 100:+.1f}) points"
        print(f"| {arm} | {mean * 100:.1f}% ({low * 100:.1f} to {high * 100:.1f}) | {gain} |")


def main():
    for path in sorted((ROOT / "benchmark" / "results").glob("*.jsonl")):
        if path.name.startswith("multihop"):
            retrieval(path)
            continue
        runs = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            marks = score.score(row["gold"], row["answer"])
            if any(abs(marks[k] - row[k]) > 1e-9 for k in marks):
                raise SystemExit(f"{path.name}: saved mark differs for {row['arm']} question {row['n']}")
            runs.setdefault((row["budget"], row["arm"]), {})[row["n"]] = marks["correct"]
        rng = np.random.default_rng(0)
        print(f"\n{path.name}\n\n| budget | arm | correct (95% range) | graph minus this arm (95% range) |")
        print("| --- | --- | --- | --- |")
        for (budget, arm), marks in runs.items():
            numbers = sorted(marks)
            mean, low, high = interval([marks[n] for n in numbers], rng)
            gain = "-"
            if arm != "graph" and (budget, "graph") in runs:
                d, d_low, d_high = interval([runs[budget, "graph"][n] - marks[n] for n in numbers], rng)
                gain = f"{d * 100:+.1f} ({d_low * 100:+.1f} to {d_high * 100:+.1f}) points"
            print(f"| {budget} | {arm} | {mean * 100:.1f}% ({low * 100:.1f} to {high * 100:.1f}) | {gain} |")


if __name__ == "__main__":
    main()
