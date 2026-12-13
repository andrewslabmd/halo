"""Audit every indexed row against its source and list or locate exact publisher inputs."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from itertools import repeat
from pathlib import Path
from urllib.parse import urlparse


def audit(root, source=None, folder=None, row_id=None):
    report = json.loads((root / "coverage.json").read_bytes())
    checks = [("index.jsonl.gz", "index_sha256"), ("sources.csv", "sources_sha256")]
    has_text = "conversations_sha256" in report
    if has_text:
        checks.extend(
            [("conversations.jsonl.gz", "conversations_sha256"), ("caption-credits.csv", "caption_credits_sha256")]
        )
    for name, key in checks:
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report[key]:
                raise ValueError(f"Digest mismatch for {name}")
    with (root / "sources.csv").open(encoding="utf-8") as stream:
        sources = {row["dataset"]: row for row in csv.DictReader(stream)}
    if source and source not in sources:
        raise ValueError("Unknown source")
    if folder and not source:
        raise ValueError("Use --source with --originals")
    rows, missing, identifiers, located, seen = Counter(), Counter(), set(), {}, set()
    missing_answers = Counter()
    archive = gzip.open(root / "conversations.jsonl.gz") if has_text else nullcontext(repeat(None, report["rows"]))  # noqa: SIM115
    with gzip.open(root / "index.jsonl.gz", "rt", encoding="utf-8") as stream, archive as texts:
        for line, raw in zip(stream, texts, strict=True):
            item = json.loads(line)
            key, name = item["id"], item["dataset"]
            url = sources[name]["publisher"]
            parsed = urlparse(url)
            if not parsed.hostname or parsed.scheme not in {"http", "https"} or item["publisher"] != url:
                raise ValueError(f"Publisher mismatch for {name}")
            if key in identifiers or item["split"] != report["split"]:
                raise ValueError("Duplicate or unexpected split")
            identifiers.add(key)
            rows[name] += 1
            missing[name] += item["image_status"] != "included"
            missing_answers[name] += item["answer_status"] != "included"
            if has_text:
                if hashlib.sha256(raw).hexdigest() != item["text_sha256"]:
                    raise ValueError(f"Text mismatch for {key}")
                text = json.loads(raw)
                fields = (
                    "id",
                    "dataset",
                    "item_id",
                    "publisher",
                    "source_path_or_id",
                    "image_status",
                    "answer_status",
                )
                if any(text[k] != item.get(k) for k in fields):
                    raise ValueError(f"Source or status mismatch for {key}")
                available = item["answer_status"] == "included"
                if not text["messages"] or not text["question"] or bool(text["answer"]) != available:
                    raise ValueError(f"Inconsistent conversation for {key}")
            if (source and source != name) or (row_id and key != row_id):
                continue
            if source or row_id:
                record = {
                    k: item.get(k)
                    for k in (
                        "id",
                        "dataset",
                        "version",
                        "publisher",
                        "source_path_or_id",
                        "native_id",
                        "native_view",
                        "view",
                        "media_sha256",
                        "image_sha256",
                        "answer_status",
                        "image_status",
                        "marked",
                    )
                }
                if has_text and row_id:
                    record.update(text)
                if folder:
                    relative = item.get("source_path_or_id") or ""
                    file = (folder / relative).resolve()
                    if not relative or not file.is_relative_to(folder.resolve()) or not file.is_file():
                        record["local"] = "missing or requires source-specific extraction"
                    else:
                        if file not in located:
                            with file.open("rb") as data:
                                located[file] = hashlib.file_digest(data, "sha256").hexdigest()
                        record["local"] = "matched" if located[file] == item.get("media_sha256") else "different bytes"
                print(json.dumps(record, ensure_ascii=False))  # noqa: T201
                seen.add(key)
    if row_id and not seen:
        raise ValueError("Row not in selected split or source")
    if len(identifiers) != report["rows"] or rows != Counter({n: int(r[report["split"]]) for n, r in sources.items()}):
        raise ValueError("Unexpected source counts")
    total = sum(missing_answers.values())
    if has_text and (
        report["questions_included"] != len(identifiers)
        or report["local_answers_by_row"]["included"] != len(identifiers) - total
    ):
        raise ValueError("Unexpected text coverage")
    if not (source or row_id):
        for n, r in sorted(sources.items()):
            print(  # noqa: T201
                json.dumps(
                    {
                        "dataset": n,
                        "rows": rows[n],
                        "rows_needing_images": missing[n],
                        "source_only_answers": missing_answers[n],
                        "publisher": r["publisher"],
                        "access": r["access"],
                    }
                )
            )
    return {
        "sources": len(rows),
        "rows": len(identifiers),
        "rows_needing_images": sum(missing.values()),
        "source_only_answers": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--row")
    parser.add_argument("--originals", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.source, args.originals, args.row)))  # noqa: T201
