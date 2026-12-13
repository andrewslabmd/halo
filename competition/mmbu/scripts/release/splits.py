"""Verify selected items against the frozen holdout and publish its grouping and selection summary."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from .records import checked_text, sha, verify


def split_report(root, pool):
    by_source = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(Counter)
    seeds = defaultdict(set)
    for split in ("train", "eval"):
        folder = root / split
        coverage = json.loads((folder / "coverage.json").read_text())
        index = folder / "index.jsonl.gz"
        verify(index.read_bytes(), coverage["index_sha256"], split)
        with gzip.open(index, "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                by_source[row["dataset"]][split].add(row["item_id"])
                counts[split][row["kind"]] += 1
                seeds[split].add(row["seed"])
        if counts[split] != coverage["tasks"] or len(seeds[split]) != 1:
            raise ValueError("Release tasks or selection seeds do not match")
    settings = (pool / "test-set-groups.json").read_bytes()
    config = json.loads(settings)
    sources = {}
    for name in sorted(by_source):
        split = by_source[name]
        entry = config["datasets"][name]
        payload = (pool / "test-pool" / f"{name}.txt.gz").read_bytes()
        verify(payload, entry["pool_file"]["sha256"], name)
        held = set(gzip.decompress(payload).decode().splitlines())
        if len(held) != entry["pool_records"] or held & split["train"] or split["eval"] - held:
            raise ValueError(f"Frozen holdout does not match the release for {name}")
        sources[name] = {
            "train_pictures": len(split["train"]),
            "eval_pictures": len(split["eval"]),
            "grouping": entry["grouping"],
            "group_field": entry["source"],
            "selection": entry["pool"],
            "holdout_items": len(held),
            "holdout_groups": entry["pool_groups"],
            "holdout_sha256": sha(payload),
            "non_holdout_source_items_sharing_holdout_group": entry.get("train_pictures_sharing_a_test_group"),
        }
    shared = {k for k, v in sources.items() if v["train_pictures"] and v["eval_pictures"]}
    common = {
        "holdout_version": config["version"],
        "holdout_manifest_sha256": sha(settings),
        "publisher_rules_sha256": sha((pool / "official-test-splits.json").read_bytes()),
        "shared_sources": len(shared),
        "total_sources": len(sources),
        "shared_sources_with_group_overlap_in_publisher_pool": sum(
            bool(sources[k]["non_holdout_source_items_sharing_holdout_group"]) for k in shared
        ),
        "method": (
            "The holdout uses the publisher test partition where recorded, otherwise a deterministic "
            "10% group sample. The group field varies by source. All evaluation items were checked for "
            "membership and all training items for exclusion. Some publisher partitions share groups "
            "across splits. Candidate counts refer to the full source collection before sampling. "
            "They do not establish which patients, videos or slides occur on both sides of this release."
        ),
    }
    for split in counts:
        subset = {name: r for name, r in sources.items() if r[f"{split}_pictures"]}
        result = {
            **common,
            "split": split,
            "selection_seed": next(iter(seeds[split])),
            "kinds": counts[split],
            "pairing": "One description and a task or context question per picture."
            if split == "train"
            else "One task and one context question per picture.",
            "source_count_by_holdout": Counter(row["selection"] for row in subset.values()),
            "source_count_by_grouping": Counter(row["grouping"] for row in subset.values()),
            "sources": subset,
        }
        (root / split / "splits.json").write_text(checked_text(json.dumps(result, indent=2, sort_keys=True) + "\n"))
    return common


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(split_report(args.data, args.pool)))  # noqa: T201
