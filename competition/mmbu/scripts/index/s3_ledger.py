from __future__ import annotations

import csv
import io

from competition.mmbu.scripts.index.build_datasets_index import BUCKET

ROOT = f"s3://{BUCKET}/"

LEDGER = "index/datasets-index.csv"


def key_of(uri):
    if not isinstance(uri, str) or not uri.startswith(ROOT):
        raise ValueError(f"Expected a path in the private MMBU bucket: {uri!r}")
    # Media URIs can refer to members of an archive.
    return uri[len(ROOT) :].split("#", 1)[0]


def read_ledger(payload):
    csv.field_size_limit(16 * 1024 * 1024)
    reader = csv.DictReader(io.StringIO(payload.decode(), newline=""))
    rows = list(reader)
    ids = [row["dataset"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Dataset ledger is empty or contains duplicate dataset IDs")
    return reader.fieldnames, rows
