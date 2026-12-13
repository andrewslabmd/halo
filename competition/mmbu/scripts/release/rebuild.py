"""Rebuild rendered inputs from publisher files without storage credentials."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from competition.mmbu.eval_data import open_image, png_data, render_task
from competition.mmbu.mmbu.common import messages
from competition.mmbu.scripts.overlays.draw_overlays import draw_question_input, stroke_mask
from competition.mmbu.scripts.training.live_examples import TASKS, fit, jpeg, picture_sha256

from .records import packed, verify, write_gzip

ENDOVIS = (
    "https://huggingface.co/datasets/maxhallan7/robotic-scene-segmentation-miccai-2018/"
    "resolve/e1eeb66be4c9b1ee8d2616d2e40ee87fa35e7c34/"
)


def evaluation_fit(image):
    """Evaluation resampled twice whereas training applied its final size directly."""
    if image.width * image.height > 512**2:
        size = tuple(max(32, round(edge / 32) * 32) for edge in image.size)
        if math.prod(size) > 512**2:
            scale = math.sqrt(image.width * image.height / 512**2)
            size = tuple(max(32, math.floor(edge / scale / 32) * 32) for edge in image.size)
        image = image.resize(size, Image.Resampling.BICUBIC)
    if max(image.size) > 512:
        size = tuple(max(1, round(edge * 512 / max(image.size))) for edge in image.size)
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def original_view(source, item):
    """Input is a decoded raster or a lossless export of the indicated view."""
    with Image.open(io.BytesIO(source)) as image:
        original = image.convert("RGB")
    if picture_sha256(original) != item["rgb_sha256"]:
        raise ValueError(f"Wrong source view for {item['item_id']}")
    return evaluation_fit(original) if item["split"] == "eval" else fit(original)


def marked_jpeg(shown, overlay, seed):
    question = overlay["question"]
    record = {"item_id": question["item_id"], "media": [{"role": "input", "media_id": question["input_media_id"]}]}
    areas = [(shape, open_image(base64.b64decode(data, validate=True), "L")) for shape, data in overlay["footprints"]]
    marked, text = draw_question_input(
        None, record, question, shown, seed=seed, footprints=areas, **overlay.get("style", {})
    )
    return jpeg(marked), text


def verify_overlay(row, overlay, seed):
    """Check the JPEG bytes as well as the actual evaluator's prompt and decoded pixels."""
    shown = open_image(base64.b64decode(overlay["clean"], validate=True), "RGB")
    data, _ = marked_jpeg(shown, overlay, seed)
    verify(data, row["image_sha256"], row["id"])
    if open_image(data, "RGB").tobytes() != render_task(row, overlay, seed).tobytes():
        raise ValueError(f"Decoded pixels changed for {row['id']}")
    return data


@lru_cache(maxsize=8)
def endovis_file(path):
    with urlopen(ENDOVIS + path, timeout=60) as response:
        return response.read()


def endovis_view(item, fetch=endovis_file):
    """Recreate one left frame, and its projected class mask when marked, from the pinned release."""
    match = re.fullmatch(r"(test|training)/(seq_\d+)/(frame\d+\.png)", item["native_id"])
    if item["dataset"] != "endovis2018" or not match:
        raise ValueError("Invalid EndoVis 2018 frame")
    split, sequence, name = match.groups()
    root = f"{split}/{sequence}/"
    source = verify(fetch(root + "left_frames/" + name), item["media_sha256"], name)
    shown = original_view(source, item)
    if not item.get("selector"):
        return verify(jpeg(shown), item["image_sha256"], name), None
    selector = item["selector"]
    palette = json.loads(fetch("training/labels.json"))
    (category,) = [v for v in palette if str(v["classid"]) == selector["object_id"]]
    mask = open_image(fetch(root + "labels/" + name), "RGB")
    region = stroke_mask((np.asarray(mask) == category["color"]).all(axis=-1))
    x, y, right, bottom = region.getbbox()
    projected = stroke_mask(np.asarray(region.convert("F").resize(shown.size, Image.Resampling.BOX)) > 0)
    question = {
        **selector,
        "dataset": item["dataset"],
        "item_id": item["item_id"],
        "input_media_id": "input",
        "source_box": [x, y, right - x, bottom - y],
        "source_value": category["name"],
        "answer": category["name"].replace("-", " "),
        "type": "outline",
        "region_display": "outline",
    }
    overlay = {"question": question, "clean": png_data(shown), "footprints": [["mask", png_data(projected)]]}
    data, _ = marked_jpeg(shown, overlay, item["seed"])
    return verify(data, item["image_sha256"], name), overlay


def recovered_task(item, overlay=None, *, task_kind=None, fetch=endovis_file):
    """Regenerate the message text and answer from a recovered publisher annotation."""
    keys = ("id", "item_id", "dataset", "picture_id", "kind", "image_sha256", "source_size", "shown_size")
    row = {k: item[k] for k in keys}
    path = f"images/{item['image_sha256']}.jpg"
    if item["kind"] == "context":
        # Collection-level facts from the EndoVis 2018 data descriptor (arXiv:2001.11190)
        # and the publisher collection record, using the benchmark's context vocabulary.
        facts = {
            "modality": "endoscopy",
            "submodality": "laparoscopy",
            "specimen": "pig",
            "body part": "Abdomen",
            "medical domain": "Surgery",
        }
        metadata = {"metadata_" + k.replace(" ", "_"): v for k, v in facts.items()}
        row.update(
            image=path,
            messages=messages(metadata, "context", path),
            answer=facts,
            question_id=None,
            task_kind=task_kind,
        )
    else:
        if overlay:
            shown = open_image(base64.b64decode(overlay["clean"], validate=True), "RGB")
            _, question = marked_jpeg(shown, overlay, item["seed"])
            answer = overlay["question"]["answer"]
            question_id = overlay["question"]["id"]
        else:
            split, sequence, name = item["native_id"].split("/")
            mask = open_image(fetch(f"{split}/{sequence}/labels/{name}"), "RGB")
            palette = json.loads(fetch("training/labels.json"))
            colors = {rgb for _, rgb in mask.getcolors(len(palette))}
            answer = sorted(
                category["name"].replace("-", " ")
                for category in palette
                if category["classid"] != 0 and tuple(category["color"]) in colors
            )
            question = "Which structures or instrument parts are present in this left-view robotic laparoscopy frame?"
            signature = [item["dataset"], 0, item["item_id"], None, answer]
            question_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        row.update(
            image=path,
            messages=messages({"task": TASKS[item["kind"]], "question": question}, "task", path),
            answer=answer,
            question_id=question_id,
            task_kind=item["kind"],
        )
    return verify(packed(row), item["example_sha256"], item["id"])


def endovis_supplement(rows, output):
    """Recreate every selected EndoVis example in the incremental supplement layout."""
    selected = [row for row in rows if row["dataset"] == "endovis2018" and row["split"] == "eval"]
    paired = {r["item_id"]: r["kind"] for r in selected if r["kind"] != "context"}
    if len(selected) != 18 or len(paired) != 9 or sum(r["marked"] for r in selected) != 5:
        raise ValueError("Expected 18 selected EndoVis rows with five marked tasks")
    examples, overlays, images = [], {}, {}
    for item in selected:
        data, overlay = endovis_view(item)
        examples.append(recovered_task(item, overlay, task_kind=paired[item["item_id"]]) + b"\n")
        if overlay:
            overlays[item["id"]] = overlay
        else:
            images[item["image_sha256"]] = data
    if len(images) != 9 or len(overlays) != 5:
        raise ValueError("Incomplete EndoVis image or overlay inventory")
    (output / "images").mkdir(parents=True, exist_ok=False)
    for digest, data in images.items():
        (output / "images" / (digest + ".jpg")).write_bytes(data)
    write_gzip(output / "examples.jsonl.gz", examples)
    write_gzip(output / "overlays.json.gz", [json.dumps(overlays, sort_keys=True).encode()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("row_id", help="Row ID or endovis2018 for the full 18-row supplement")
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Publisher image or decoded lossless raster of the indexed view")
    args = parser.parse_args()
    with gzip.open(args.index, "rt", encoding="utf-8") as stream:
        if args.row_id == "endovis2018" and not args.source:
            endovis_supplement(map(json.loads, stream), args.output)
            return
        (item,) = [row for row in map(json.loads, stream) if row["id"] == args.row_id]
    overlay = None
    if args.source:
        shown = original_view(args.source.read_bytes(), item)
        data = verify(jpeg(shown), item["image_sha256"], item["id"])
    elif item["dataset"] == "endovis2018" and item["split"] == "eval":
        data, overlay = endovis_view(item)
    else:
        parser.error("Supply --source for an unmarked view. Other marked views require their specified geometry.")
    args.output.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch("[0-9a-f]{64}", item["image_sha256"]):
        parser.error("Invalid output digest")
    (args.output / (item["image_sha256"] + ".jpg")).write_bytes(data)
    if overlay:
        row = recovered_task(item, overlay)
        (args.output / "images").mkdir(exist_ok=True)
        (args.output / "images" / (item["image_sha256"] + ".jpg")).write_bytes(data)
        (args.output / "overlay.json").write_text(json.dumps(overlay))
        (args.output / "example.json").write_bytes(row)


if __name__ == "__main__":
    main()
