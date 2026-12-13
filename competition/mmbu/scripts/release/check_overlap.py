"""Repeat the evaluation copy check directly on rendered training JPEGs, offline."""

import argparse
import json
import sqlite3
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

from competition.mmbu.mmbu.collect.fingerprints import fingerprint, fingerprint_bytes
from competition.mmbu.scripts.training.fingerprints import IndexedDevExclusion

from .records import verify


def check_partition(job):
    db, images, first, step = job
    refs = [{"ref": path.name, **fingerprint(path, image=True)} for path in sorted(images.glob("*.jpg"))]
    if len(refs) != 750 or any(ref["ref"] != ref["sha256"] + ".jpg" for ref in refs):
        raise ValueError("Expected the 750 verified evaluation context JPEGs")
    checker = IndexedDevExclusion(refs, dev_directory=images, media_loader=lambda media: media["payload"])
    checked = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        for table, photo, checksum in (
            ("pictures", "clean_jpeg", "clean_sha256"),
            ("examples", "marked_jpeg", "jpeg_sha256"),
        ):
            count = 0
            for payload, digest in source.execute(
                f"SELECT {photo}, {checksum} FROM {table} WHERE rowid % ? = ? AND {photo} IS NOT NULL", (step, first)
            ):
                verify(payload, digest, "training JPEG")
                entry = {
                    "media_id": digest,
                    "payload": payload,
                    "fingerprints": fingerprint_bytes(payload, image=True),
                }
                if checker.check({"media": [entry]})["status"] == "exclude":
                    raise ValueError(f"Evaluation copy in training at JPEG {digest}")
                count += 1
            checked[photo] = count
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.database, args.images, i, args.workers) for i in range(args.workers)]
    with get_context("spawn").Pool(args.workers) as workers:
        results = workers.map(check_partition, jobs)
    counts = {key: sum(row[key] for row in results) for key in ("clean_jpeg", "marked_jpeg")}
    if not counts["clean_jpeg"]:
        raise ValueError("No training JPEGs were checked")
    print(json.dumps({**counts, "evaluation_pictures": 750, "copies": 0}))  # noqa: T201


if __name__ == "__main__":
    main()
