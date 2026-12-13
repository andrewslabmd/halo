"""Offline check of the recorded grades. Python 3.10 or newer, standard library only."""

import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

SEEDS = (1210, 1211, 1212)
EVAL_KINDS = {"whole": 425, "outline": 126, "box": 83, "count": 63, "location": 53}
MAIN = [f"{side}-{seed}" for seed in SEEDS for side in ("base", "tuned")]
REFERENCES = ["opus", "astra", "qwen2", "qwen4", "gemma", "medgemma"]
HALO = MAIN + REFERENCES + ["continuation"]
FIELDS = {"modality", "submodality", "specimen", "body part", "stain", "medical domain"}
COLUMNS = "run question picture kind mode fields prompts iou grade".split()
DIGEST = re.compile("[0-9a-f]{64}")


def require(ok, error):
    if not ok:
        raise ValueError(error)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_decisions(root):
    """Reject missing passes, inconsistent pairings and conflicting prompt grades."""
    groups = defaultdict(dict)
    verdicts = {}
    with gzip.open(root / "decisions.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == COLUMNS, "Incorrect decision columns")
        for row in reader:
            name = row["run"]
            q = row["question"]
            require(DIGEST.fullmatch(q) and re.fullmatch("[0-9a-f]{24}", row["picture"]), "Invalid ID")
            require(q not in groups[name], "Duplicate question")
            require(row["mode"] in ("json", "raw"), "Invalid parse mode")
            if row["kind"] == "context":
                fields = row["fields"].split("|")
                require(len(fields) == len(set(fields)) and set(fields) <= FIELDS, "Bad field list")
                n = len(fields)
            else:
                require(not row["fields"], "Unexpected task fields")
                n = 1
            require(len(row["grade"]) == n and set(row["grade"]) <= {"0", "1"}, "Invalid grades")
            if row["kind"] == "location":
                overlap = float(row["iou"])
                require(not row["prompts"] and 0 <= overlap <= 1, "Invalid IoU")
                require(int(row["grade"]) == int(overlap >= 0.5), "Inconsistent localization grade")
            else:
                keys = row["prompts"].split("|")
                require(not row["iou"] and len(keys) == n, "Incorrect judge prompt count")
                for key, bit in zip(keys, row["grade"], strict=True):
                    require(DIGEST.fullmatch(key), "Invalid judge prompt hash")
                    require(verdicts.setdefault(key, bit) == bit, "Conflicting grade for prompt")
            groups[name][q] = row
    require(set(HALO) == groups.keys(), "Unexpected model passes")
    expected = EVAL_KINDS
    common = None
    for name, run in groups.items():
        require(
            Counter(r["kind"] for r in run.values()) == {**expected, "context": sum(expected.values())},
            f"Incorrect task totals for {name}",
        )
        pictures = Counter(r["picture"] for r in run.values() if r["kind"] == "context")
        tasks = Counter(r["picture"] for r in run.values() if r["kind"] != "context")
        require(pictures == tasks and max(pictures.values()) == 1, "Each picture needs a task and context")
        identity = {(q, r["picture"], r["kind"], r["fields"]) for q, r in run.items()}
        if common is None:
            common = identity
        require(common == identity, "Questions differ between runs")
    return groups


def measure(run, name):
    tasks, context, by_kind, counts = {}, {}, defaultdict(list), defaultdict(list)
    for row in run.values():
        if row["kind"] == "context":
            bits = list(map(int, row["grade"]))
            context[row["picture"]] = mean(bits)
            for field, bit in zip(row["fields"].split("|"), bits, strict=True):
                counts[field].append((bit, bit / len(bits)))
        else:
            tasks[row["picture"]] = int(row["grade"])
            by_kind[row["kind"]].append(int(row["grade"]))
    task = 100 * mean(tasks.values())
    ctx = 100 * mean(context.values())
    score = (task + ctx) / 2
    stats = {"task": task, "context": ctx, "score": score, "correct": sum(tasks.values()), "images": len(tasks)}
    stats["by_kind"] = {k: {"correct": sum(v), "n": len(v), "accuracy": 100 * mean(v)} for k, v in by_kind.items()}
    stats["by_kind"]["context"] = {"n": len(context), "accuracy": ctx}
    stats["fields"] = {
        k: {
            "correct": sum(i for i, _ in v),
            "n": len(v),
            "points": 50 * math.fsum(x for _, x in v) / len(context),
        }
        for k, v in counts.items()
    }
    return stats


def summarize(groups):
    runs = {}
    for name, run in groups.items():
        raw = Counter("context" if r["kind"] == "context" else "task" for r in run.values() if r["mode"] == "raw")
        runs[name] = measure(run, name) | {"rawFallback": dict(raw)}
    means = {
        tag: {k: mean(runs[f"{tag}-{seed}"][k] for seed in SEEDS) for k in ("task", "context", "score", "correct")}
        for tag in ("base", "tuned")
    }
    gain = means["tuned"]["score"] - means["base"]["score"]
    prompts = {
        key for run in groups.values() for row in run.values() if row["prompts"] for key in row["prompts"].split("|")
    }
    return {
        "means": means,
        "gain": gain,
        "runs": runs,
        "uniquePrompts": len(prompts),
        "replies": sum(map(len, groups.values())),
    }


def verify(root):
    meta = json.loads((root / "manifest.json").read_text())
    files = {
        "decisions.csv.gz",
        "sources.csv",
        "summary.json",
        "statistics.json",
        "grade.py",
        "intervals.py",
        "verify.py",
        "inference.json",
        "training.csv",
        "README.md",
    }
    require(set(meta["sha256"]) == files, "Unexpected evidence files")
    for file in files:
        require(sha(root / file) == meta["sha256"][file], f"Checksum differs for {file}")
    groups = read_decisions(root)
    require(groups.keys() == meta["predictions"].keys(), "Prediction manifest differs from decision file")
    require(set(groups) == set(HALO), "Incomplete run manifest")
    observed = summarize(groups)
    expected = json.loads((root / "summary.json").read_text())
    require(observed == expected, "Different aggregate scores")
    return observed


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    report = verify(folder)
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2) + "\n")
    sys.stderr.write(f"Verified {len(report['runs'])} passes against the saved decisions.\n")
