"""Copy only approved images and conversations into a new SQLite file. No source URIs are copied."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sqlite3
import zlib
from collections import Counter
from contextlib import closing
from pathlib import Path

from .records import PRIVATE, checked_text, eligible, packed, verify, write_index

DB_SHA = "70667f5d5603e007debffad7574666e5fdab131b0c7246756f5bbd9eec7df6f7"
SCHEMA = """
CREATE TABLE metadata(name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE pictures(item TEXT PRIMARY KEY, pixel_sha256 TEXT NOT NULL, width INTEGER NOT NULL,
                      height INTEGER NOT NULL, clean_jpeg BLOB NOT NULL, clean_sha256 TEXT NOT NULL);
CREATE TABLE examples(position INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, item TEXT NOT NULL REFERENCES pictures(item),
                      marked_jpeg BLOB, jpeg_sha256 TEXT NOT NULL, conversation BLOB NOT NULL,
                      conversation_sha256 TEXT NOT NULL);
"""


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def details(blob):
    """Only preserve publisher-native filenames, frame numbers and view selectors."""
    info = json.loads(zlib.decompress(blob))
    locator = info.get("locator") or {}
    fields = {}
    for key in (
        "member",
        "source_member",
        "native_slice_index",
        "native_slice_axis",
        "native_reconstruction",
        "zip_member",
        "row",
        "resolution",
        "frame_index",
        "slice_index",
        "channel",
        "tile_index",
    ):
        value = locator.get(key)
        if (
            isinstance(value, (int, str))
            and "://" not in str(value)
            and not str(value).startswith("/")
            and not PRIVATE.search(str(value))
        ):
            fields[key] = value
    packed(fields)
    return fields


def export_records(src, dest, rows, sources):
    meta = dict(src.execute("SELECT name,value FROM metadata"))
    if meta["complete"] != "1" or int(meta["size"]) != len(rows):
        raise ValueError("Incomplete training database")
    pictures = {r["item_id"]: r for r in rows if r["kind"] == "description"}
    selected = {name for name, source in sources.items() if eligible(source)}
    dest.executescript(SCHEMA)
    dest.execute("PRAGMA foreign_keys=ON")
    dest.execute("PRAGMA synchronous=OFF")
    dest.execute("PRAGMA journal_mode=OFF")
    lookup = {}
    for item, rgb, width, height, data, checksum, provenance in src.execute(
        "SELECT item,pixel_sha256,width,height,clean_jpeg,clean_sha256,provenance FROM pictures"
    ):
        row = pictures[item]
        if rgb != row["rgb_sha256"] or checksum != row["image_sha256"]:
            raise ValueError("Source identity differs from the index")
        verify(data, checksum, item)
        lookup[item] = ([width, height], details(provenance))
        if row["dataset"] in selected:
            dest.execute("INSERT INTO pictures VALUES(?,?,?,?,?,?)", (item, rgb, width, height, data, checksum))
    if lookup.keys() != pictures.keys():
        raise ValueError("Not all training pictures are present")
    print(f"Verified {len(lookup)} source images", flush=True)  # noqa: T201
    count = 0
    for pos, name, item, marked, checksum, text, text_sha in src.execute(
        "SELECT position,id,item,marked_jpeg,jpeg_sha256,conversation,conversation_sha256 FROM examples ORDER BY position"
    ):
        row = rows[pos]
        if (pos, name, item, checksum) != (count, row["id"], row["item_id"], row["image_sha256"]):
            raise ValueError(f"Example identity mismatch at {pos}")
        if marked is not None:
            verify(marked, checksum, name)
        elif checksum != pictures[item]["image_sha256"]:
            raise ValueError(f"Missing marked image at {pos}")
        verify(text, text_sha, name)
        messages, target = json.loads(text)
        if not messages or not isinstance(target, str) or not target:
            raise ValueError(f"Empty training conversation at {pos}")
        row["source_size"], row["native_view"] = lookup[item]
        row["conversation_sha256"] = text_sha
        row["image_status"], row["answer_status"] = "publisher_unverified", "withheld"
        if row["dataset"] in selected:
            checked_text(text.decode())
            dest.execute(
                "INSERT INTO examples VALUES(?,?,?,?,?,?,?)", (pos, name, item, marked, checksum, text, text_sha)
            )
            row["image_status"] = row["answer_status"] = "included"
        count += 1
    if count != len(rows):
        raise ValueError("Not all positions are present")
    meta["complete"] = "1" if all(r["answer_status"] == "included" for r in rows) else "0"
    dest.executemany("INSERT INTO metadata VALUES(?,?)", meta.items())
    dest.commit()
    if (
        dest.execute("PRAGMA quick_check").fetchall() != [("ok",)]
        or dest.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("Output database failed integrity checks")
    counts = Counter(r["dataset"] for r in rows if r["answer_status"] == "included")
    if dest.execute("SELECT count(*) FROM examples").fetchone()[0] != counts.total():
        raise ValueError("Output row count mismatch")
    return counts


def export(db, root, output):
    if db.stat().st_size != 8911818752 or digest(db) != DB_SHA:
        raise ValueError("The staged training data changed")
    print(f"Verified source SHA-256 {DB_SHA}", flush=True)  # noqa: T201
    source_report = json.loads((root / "coverage.json").read_bytes())
    for name, field in (("sources.csv", "sources_sha256"), ("index.jsonl.gz", "index_sha256")):
        verify((root / name).read_bytes(), source_report[field], name)
    with (root / "sources.csv").open(encoding="utf-8") as file:
        sources = {
            row["dataset"]: {**row, "train": int(row["train"]), "eval": int(row["eval"])}
            for row in csv.DictReader(file)
        }
    with gzip.open(root / "index.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    if len(rows) != 200000 or len(sources) != 274:
        raise ValueError("Wrong training list")
    target = output / "train"
    target.mkdir(parents=True, exist_ok=False)
    path = target / "pictures.sqlite"
    with (
        closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as src,
        closing(sqlite3.connect(path)) as dest,
    ):
        src.execute("PRAGMA mmap_size=1073741824")
        counts = export_records(src, dest, rows, sources)
    evidence = {
        key: source_report[key]
        for key in ("original_manifest_sha256", "original_overlap_proof_sha256", "eval_overlap_id_rgb_jpeg")
    }
    evidence.update(
        {
            "staged_sha256": DB_SHA,
            "verified_staged_examples": len(rows),
            "included_sources": len(counts),
            "included_images": counts.total() // 2,
            "pictures_sha256": digest(path),
            "pictures_bytes": path.stat().st_size,
        }
    )
    for filename in ("splits.json", "hpa-attribution.csv"):
        if (root / filename).is_file():
            shutil.copyfile(root / filename, target / filename)
    report = write_index(output, "train", sources, rows, evidence)
    print(json.dumps(report, sort_keys=True), flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.database, args.index, args.output)
