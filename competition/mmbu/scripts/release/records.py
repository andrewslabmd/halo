"""Portable record encoding, source policy and integrity checks."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter

LICENSES = {
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
}
RECHECK = {
    "avt": "KiTS and RIDER scans have upstream terms. Resolve by native series before releasing those views.",
    "medseg-covid1": "Deposit states CC0. Check upstream SIRM and Radiopaedia image rights separately from MedSeg masks.",
    "medseg-covid2": "Deposit states CC0. Check upstream SIRM and Radiopaedia image rights separately from MedSeg masks.",
    "octa500": "Match the acquired encrypted research release and its terms to the IEEE release for images and masks.",
    "lnq": "Verify the challenge scans and annotations against the TCIA collection. Do not assume validation data are covered.",
    "otitis-media": "The acquired repository lacks a grant. Match files to the CC0 DOI deposit before relying on it.",
}
PRIVATE = re.compile(
    r"s3://|mmbu-raw-data-|/Users/|/private/tmp/|/(?:home|mnt)/|standard-v1/|training-examples/|"
    r"context-normalized-v1/|collect-g\d+/|questions-v3/|X-Amz-|AWSAccessKeyId|Bearer |hf_[A-Za-z0-9]{20,}",
    re.IGNORECASE,
)
MANIFEST_DIGEST = "4d9c6e6c32c5f19c4eea35a5568098b4f9b272b07362dcfd9abb6f46ecf3f66e"
EVAL_DIGEST = "5f54972fa1366640fa3d7fbb975eeac2c30dcfe3592f7d9ae6abfcb0538b7840"
PROOF_DIGEST = "eb2bfcb68e45f65746bda7f828769448aa78c361e8258244ab23daeadfff49b4"


def checked_text(text):
    if PRIVATE.search(text):
        raise ValueError("Private address or credential in release field")
    return text


def packed(obj):
    return checked_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))).encode()


def write_gzip(path, chunks):
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=3) as stream,
    ):
        for chunk in chunks:
            stream.write(chunk)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(data, expected, name):
    if sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def by_dataset(rows):
    return Counter(r["dataset"] for r in rows)


def write_index(root, split, sources, rows, evidence):
    directory = root / split
    directory.mkdir(exist_ok=True, parents=True)
    counts = by_dataset(rows)
    expected = {d: s[split] for d, s in sources.items() if s[split]}
    if counts != expected or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Source counts or question IDs disagree for {split}")
    index = directory / "index.jsonl.gz"
    write_gzip(index, (packed(row) + b"\n" for row in rows))
    with (directory / "sources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(sources.values()))))
        writer.writeheader()
        writer.writerows(sources[d] for d in sorted(counts))
    included = [r for r in rows if r["image_status"] == "included"]
    report = {
        "included_sources": len(by_dataset(included)),
        "included_images": len({r["item_id"] for r in included}),
        "included_marked_views": sum(bool(r.get("marked")) for r in included),
        "included_tasks": Counter(r["kind"] for r in included),
        "reference_only_pending_scope": {d: counts[d] for d in sorted(RECHECK) if d in counts},
        "split": split,
        "sources": len(counts),
        "rows": len(rows),
        "images": len({r["item_id"] for r in rows}),
        "tasks": Counter(r["kind"] for r in rows),
        "index_sha256": sha(index.read_bytes()),
        "sources_sha256": sha((directory / "sources.csv").read_bytes()),
        "distribution_review_by_rows": Counter(sources[r["dataset"]]["picture_class"] for r in rows),
        "local_images_by_row": Counter(r["image_status"] for r in rows),
        "local_answers_by_row": Counter(r["answer_status"] for r in rows),
        **evidence,
    }
    (directory / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def eligible(source):
    return (
        source.get("dataset") not in RECHECK
        and source["picture_class"] in ("Yes", "Yes, with conditions")
        and source["terms"] in LICENSES
    )
