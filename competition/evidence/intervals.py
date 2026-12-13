"""Paired accuracy comparisons by source dataset. Run beside verify.py with NumPy."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .verify import read_decisions, require
else:
    from verify import read_decisions, require

ORDER = ["base-1210", "tuned-1210", "opus", "astra", "qwen2", "qwen4", "gemma", "medgemma"]
COMPARATORS = [0, 2, 3]
KINDS = ["whole", "box", "count", "outline", "location"]
DRAWS = 10000
SEED = 6250


def discordance(x, y):
    wins = int(sum((x == 1) & (y == 0)))
    losses = int(sum((x == 0) & (y == 1)))
    n = wins + losses
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return [wins, losses, p]


def percentiles(x):
    return np.percentile(100 * x, [2.5, 97.5], axis=0).T.round(2).tolist()


def bounds(weights, assignment, observations):
    means = weights @ (assignment @ observations) / (weights @ assignment.sum(axis=1))[:, None]
    return {"CI": percentiles(means), "diffCI": percentiles(means[:, 1, None] - means[:, COMPARATORS])}


def analyze(root, groups):
    with (root / "sources.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    tasks = {q for q, r in groups[ORDER[0]].items() if r["kind"] != "context"}
    require(len(rows) == 750 and {r["question"] for r in rows} == tasks, "Wrong source map")
    for r in rows:
        require(groups[ORDER[0]][r["question"]]["kind"] == r["kind"], "Incorrect task group")
        require(r["prompt_group"] in {"single", "constant", "varied"}, "Invalid prompt group")
        require(r["training_source"] in ("0", "1") and r["wording_match"] in ("0", "1"), "Invalid flag")

    x = np.array([[int(groups[tag][r["question"]]["grade"]) for tag in ORDER] for r in rows])
    context = {
        tag: {
            r["picture"]: sum(map(int, r["grade"])) / len(r["grade"])
            for r in groups[tag].values()
            if r["kind"] == "context"
        }
        for tag in ORDER
    }
    c = np.array([[context[tag][groups[tag][r["question"]]["picture"]] for tag in ORDER] for r in rows])
    rng = np.random.default_rng(SEED)
    report = {"modelOrder": ORDER, "diffOrder": [ORDER[i] for i in COMPARATORS], "seed": SEED, "draws": DRAWS}
    pvalues = {}
    for kind in ["all", *KINDS]:
        keep = [kind == "all" or r["kind"] == kind for r in rows]
        ds = [r["source"] for r, yes in zip(rows, keep, strict=True) if yes]
        sources = sorted(set(ds))
        m = x[keep]
        assignment = np.array([[int(source == s) for source in ds] for s in sources])
        n = len(sources)
        weights = rng.multinomial(n, [1 / n] * n, size=DRAWS).astype(float)
        pairs = [discordance(m[:, 1], m[:, i]) for i in COMPARATORS]
        report[kind] = dict(
            n=len(ds), sources=n, count=m.sum(axis=0).tolist(), paired=pairs, **bounds(weights, assignment, m)
        )
        if kind == "all":
            report["weighted"] = bounds(weights, assignment, (x + c) / 2)
            report["context"] = dict(n=len(ds), sources=n, **bounds(weights, assignment, c))
        else:
            for i in (1, 2):
                pvalues[kind, i] = pairs[i][2]

    # Holm adjustment for the five task groups and two frontier models.
    highest = 0
    for step, (kind, i) in enumerate(sorted(pvalues, key=pvalues.get)):
        highest = max(highest, min(1, pvalues[kind, i] * (len(pvalues) - step)))
        report[kind].setdefault("adj", {})[str(i)] = highest

    subsets = {
        "constant": [r["prompt_group"] == "constant" for r in rows],
        "excludingConstant": [r["prompt_group"] != "constant" for r in rows],
        "newSource": [r["training_source"] == "0" for r in rows],
        "matched": [r["wording_match"] == "1" for r in rows],
        "different": [r["wording_match"] == "0" for r in rows],
        "countExcludingKvasir": [r["kind"] == "count" and r["source"] != "kvasir-instrument" for r in rows],
    }
    for label, keep in subsets.items():
        report[label] = {"n": sum(keep), "count": x[keep].sum(axis=0).tolist()}
    return report


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    result = analyze(folder, read_decisions(folder))
    require(result == json.loads((folder / "statistics.json").read_text()), "Different statistical estimates")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    sys.stderr.write("Source bootstrap and paired task checks reproduced.\n")
