"""Turn MMBU verified descriptions into Halo SFT-VLM rows, split into train and test by image.

Input: one or more MMBU descriptions.jsonl files (one row per unique image: item_id, image, description)
and the folder that holds their image files. Output: train.jsonl and test.jsonl in Halo's SFT-VLM form:
  {"prompt": [{"role": "user", "content": [{"type": "image", "image": <path>}, {"type": "text", "text": ...}]},
              {"role": "assistant", "content": <verified description>}], "item_id": ..., "pixel_sha256": ...}

Rows are split by the image's pixel hash, so identical pixels always land on the same side.

  python competition/mmbu/to_chat.py --images IMAGE_DIR --out OUT_DIR --test-percent 10 descriptions.jsonl [...]
"""
import argparse
import hashlib
import json
from pathlib import Path

QUESTION = "Describe this medical image."


def pixel_key(row):
    """The image's decoded-pixel hash from MMBU's fingerprints, or its file hash when that is missing."""
    fingerprints = row["image"]["fingerprints"]
    frames = fingerprints.get("image", {}).get("frames") or []
    return frames[0]["pixel_sha256"] if frames else fingerprints["sha256"]


def side(key, test_percent):
    """Stable split: the same pixels always go to the same side, on any machine."""
    return "test" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100 < test_percent else "train"


def chat_row(row, images):
    path = images / row["image"]["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"{row['item_id']}: image {path} is missing")
    return {
        "prompt": [
            {"role": "user", "content": [{"type": "image", "image": str(path)}, {"type": "text", "text": QUESTION}]},
            {"role": "assistant", "content": row["description"]},
        ],
        "item_id": row["item_id"],
        "pixel_sha256": pixel_key(row),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("descriptions", nargs="+", type=Path)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-percent", type=int, default=10)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "test": 0}
    seen = set()
    with (args.out / "train.jsonl").open("w") as train, (args.out / "test.jsonl").open("w") as test:
        for source in args.descriptions:
            for line in source.open():
                row = json.loads(line)
                key = pixel_key(row)
                if key in seen:  # the same pixels already written from another file
                    continue
                seen.add(key)
                which = side(key, args.test_percent)
                (test if which == "test" else train).write(json.dumps(chat_row(row, args.images), ensure_ascii=False) + "\n")
                counts[which] += 1
    print(json.dumps(counts))  # noqa: T201


if __name__ == "__main__":
    main()
