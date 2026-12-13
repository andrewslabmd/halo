"""Restore the source-only answers from the original MultiCaRe and MedICaT metadata."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from .records import packed, sha, verify

MULTICARE = "https://zenodo.org/records/20416562/files/captions_and_labels.csv"
MEDICAT = "https://ai2-s2-medicat.s3.us-west-2.amazonaws.com/2020-10-05/medicat_release.tar.gz"
MEDICAT_TABLE = "release/s2_full_figures_oa_nonroco_combined_medical_top4_public.jsonl"
TABLE_HASHES = {
    "medicat": "2ab8c2ea3a36f58034b746670211be625035f6a25eac84a80898cd7c99fd50f6",
    "multicare": "1e56ae1922ca2672a35aafbd583f0af79681a2d87985f448971475b6ee6a5728",
}


def download_medicat(path):
    """Read the independently decodable DEFLATE blocks containing the tar member at the end."""
    offset, size = 111_651_843_469, 111_719_962_690
    request = Request(MEDICAT, headers={"Range": f"bytes={offset}-"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
            raise ValueError("MedICaT archive range unavailable. Supply the extracted JSONL with --medicat.")
        tail = response.read(size - offset + 1)
    verify(tail, "4d6cb377745730174c77a3b957efe87910106c193eabca8aa1f289d97241ebc3", "MedICaT archive range")
    # This byte-aligned block starts before the tar header and needs no preceding dictionary.
    stream = zlib.decompressobj(-zlib.MAX_WBITS)
    header = 1_307_656
    start = header + 512
    end = start + 317_617_137
    position = 0
    with path.open("xb") as output:
        for index in range(0, len(tail), 2**20):
            block = stream.decompress(tail[index : index + 2**20])
            if position <= header < position + len(block) and not block.startswith(
                MEDICAT_TABLE.encode(), header - position
            ):
                raise ValueError("Missing MedICaT table header")
            if position + len(block) > start and position < end:
                output.write(block[max(start - position, 0) : end - position])
            position += len(block)


def checked_table(name, path, scratch):
    if path is None:
        path = scratch / name
        if name == "medicat":
            download_medicat(path)
        else:
            with urlopen(MULTICARE, timeout=90) as response:
                path.write_bytes(response.read(53_580_945 + 1))
    with path.open("rb") as table:
        if hashlib.file_digest(table, "sha256").hexdigest() != TABLE_HASHES[name]:
            raise ValueError(f"Wrong publisher table for {name}")
    return path


def source_rows(root):
    """Check both release streams and retain only the passages absent from the public split."""
    report = json.loads((root / "coverage.json").read_bytes())
    index, conversations = root / "index.jsonl.gz", root / "conversations.jsonl.gz"
    for path, key in ((index, "index_sha256"), (conversations, "conversations_sha256")):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report[key]:
                raise ValueError(f"Digest mismatch for {path.name}")
    selected = {}
    count = 0
    with gzip.open(index) as items, gzip.open(conversations) as texts:
        for count, (record, raw) in enumerate(zip(items, texts, strict=True), 1):
            item = json.loads(record)
            verify(raw, item["text_sha256"], item["id"])
            if item["answer_status"] == "included":
                continue
            text = json.loads(raw)
            fields = ("id", "dataset", "native_id", "kind", "item_id", "answer_status")
            if (
                item["split"] != report["split"]
                or item["answer_status"] != "source_only"
                or item["id"] in selected
                or any(item[key] != text[key] for key in fields)
                or text["position"] != count - 1
                or text["answer"] is not None
                or text["text_provenance"] != "source_caption"
            ):
                raise ValueError(f"Invalid source-only row {item['id']}")
            selected[item["id"]] = item, text
    counts = Counter(item["dataset"] for item, _ in selected.values())
    if (
        report["split"] not in {"train", "eval"}
        or count != report["rows"]
        or not counts
        or counts != report["source_only_answers_by_dataset"]
        or counts.keys() - TABLE_HASHES.keys()
    ):
        raise ValueError("Unexpected passage coverage")
    return selected


def captions(name, path, wanted):
    found = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as source:
        if name == "multicare":
            for row in csv.DictReader(source):
                if row["file"] in wanted:
                    found[row["file"]].add(row["caption"])
        else:
            for row in map(json.loads, source):
                key = f"release/figures/{row['pdf_hash']}_{row['fig_uri']}"
                if key in wanted:
                    found[key].update(row[k] for k in ("s2_caption", "s2orc_caption") if row.get(k))
    if found.keys() != wanted:
        raise ValueError(f"Missing publisher captions for {name}")
    return found


def description(prefix, caption):
    """Append the selected finding to the released MultiCaRe description stem."""
    clause = " ".join(caption.split()).rstrip(".")
    _, finding = re.split(
        r"\b(?:showing|demonstrating|shows|demonstrates|showed|reveals|revealing|outlining)\b ",
        clause,
        maxsplit=1,
        flags=re.I,
    )
    finding = re.split(
        r" (?:on the day of presentation|at presentation|during the initial examination)\b",
        finding,
        maxsplit=1,
        flags=re.I,
    )[0]
    sentence = re.match(r"^([^.!?]+)\. (?:Note |There (?:is|are) |The arrow )", finding, re.I)
    return prefix + (sentence[1] if sentence else finding).rstrip(".") + "."


def restore(item, text, candidates):
    """Select an original transcription only when the complete training or evaluation digest agrees."""
    for caption in candidates:
        if item["split"] == "train":
            if item["kind"] == "whole":
                answer = json.dumps({"answer": caption}, ensure_ascii=False)
            elif item["dataset"] == "multicare":
                answer = description(text["answer_prefix"], caption)
            else:
                answer = caption
            data = json.dumps([text["messages"], answer], ensure_ascii=False).encode()
            if sha(data) == item["conversation_sha256"]:
                return answer
        else:
            fields = ("id", "item_id", "dataset", "picture_id", "kind", "image_sha256", "source_size", "shown_size")
            row = {k: item[k] for k in fields}
            signature = [item["dataset"], 0, item["item_id"], None, caption]
            row.update(
                task_kind=item["kind"],
                question_id=sha(json.dumps(signature, sort_keys=True).encode()),
                image=f"images/{item['image_sha256']}.jpg",
                messages=text["messages"],
                answer=caption,
            )
            if sha(packed(row)) == item["example_sha256"]:
                return caption
    raise ValueError(f"No exact passage matches {item['id']}")


def rebuild(root, output, *, multicare=None, medicat=None, download=False):
    if output.exists():
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    selected = source_rows(root)
    sources = {}
    with TemporaryDirectory() as temp:
        for name, path in (("multicare", multicare), ("medicat", medicat)):
            wanted = {item["native_id"] for item, _ in selected.values() if item["dataset"] == name}
            if not wanted:
                continue
            if path is None and not download:
                raise ValueError(f"Supply --{name} or use --download")
            sources[name] = captions(name, checked_table(name, path, Path(temp)), wanted)
    answers = []
    for key, (item, text) in selected.items():
        answer = restore(item, text, sources[item["dataset"]][item["native_id"]])
        answers.append(packed({"id": key, "answer": answer}) + b"\n")
    with open(output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.writelines(answers)
    return len(answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="MedMinistral-Train or MedMinistral-Eval directory")
    parser.add_argument("output", type=Path, help="New local JSONL file, one id and answer per restored row")
    parser.add_argument("--multicare", type=Path, help="MultiCaRe 3.0.1 captions_and_labels.csv")
    parser.add_argument("--medicat", type=Path, help=f"MedICaT 2020-10-05 {MEDICAT_TABLE}")
    parser.add_argument("--download", action="store_true", help="Fetch missing caption tables from their publishers")
    args = parser.parse_args()
    count = rebuild(
        args.directory, args.output, multicare=args.multicare, medicat=args.medicat, download=args.download
    )
    print(f"Verified and restored {count} answers.")  # noqa: T201


if __name__ == "__main__":
    main()
