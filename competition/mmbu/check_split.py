"""Prove no image is in both the training and the test set.

Checks item IDs, pixel hashes and image file contents. Exits 1 and lists the overlaps if there are any.

  python competition/mmbu/check_split.py OUT_DIR/train.jsonl OUT_DIR/test.jsonl
"""
import hashlib
import json
import sys
from pathlib import Path


def keys(path):
    ids, pixels, files = set(), set(), set()
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            ids.add(row["item_id"])
            pixels.add(row["pixel_sha256"])
            image = row["prompt"][0]["content"][0]["image"]
            files.add(hashlib.sha256(Path(image).read_bytes()).hexdigest())
    return {"item_id": ids, "pixel_sha256": pixels, "file_sha256": files}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    train, test = keys(sys.argv[1]), keys(sys.argv[2])
    overlaps = {kind: sorted(train[kind] & test[kind]) for kind in train}
    print(json.dumps({"train_images": len(train["pixel_sha256"]), "test_images": len(test["pixel_sha256"]),  # noqa: T201
                      "overlap": {kind: len(found) for kind, found in overlaps.items()}}))
    if any(overlaps.values()):
        for kind, found in overlaps.items():
            for value in found[:20]:
                print(f"in both: {kind} {value}")  # noqa: T201
        sys.exit(1)


if __name__ == "__main__":
    main()
