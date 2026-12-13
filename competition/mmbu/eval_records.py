"""Read model replies and verify the identity of evaluation inputs."""

import gzip
import hashlib
import json

from .mmbu.common import digest

# The sealed file contains private source locators. The reconstruction omits
# them but must match every scorer input and the rendering seed in order.
SEALED_MANIFEST = "5f54972fa1366640fa3d7fbb975eeac2c30dcfe3592f7d9ae6abfcb0538b7840"
SEALED_INPUTS = "b8c415a5ae53804377d23c7f123adeeb9bb57346138413f1cd4ecb137b6a1ca0"


def input_hash(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        release = json.load(source)
    context = {"medical_domain", "modality", "specimen", "submodality", "body_part", "status"}
    return digest(
        {
            "seed": release["seed"],
            "rows": [{k: v for k, v in row.items() if k not in context} for row in release["rows"]],
            "pictures": [
                {k: p[k] for k in ("picture_id", "dataset", "item_id", "display")} for p in release["pictures"]
            ],
        }
    )


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_records(path, expected):
    records = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            key = record["id"]
            if key in records or not isinstance(record["raw"], str):
                raise ValueError(f"Duplicate or invalid response for {key}")
            records[key] = record
    if records.keys() != set(expected):
        raise ValueError(f"{path.name} does not cover the expected IDs exactly")
    return records
