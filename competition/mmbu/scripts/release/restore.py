"""Assemble both supplements from indexed publisher views, source annotations and recovered passages."""

import argparse
import gzip
import json
import os
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from competition.mmbu.eval_data import png_data
from competition.mmbu.scripts.overlays.draw_overlays import question_footprints, stroke_mask
from competition.mmbu.scripts.training.live_examples import fit, jpeg, picture_sha256
from competition.mmbu.scripts.training.staged_examples import FORMAT

from .export_train import SCHEMA, digest
from .holdout import Holdout
from .prepare import list_document, read_index, resolve
from .rebuild import endovis_view, evaluation_fit, marked_jpeg, verify_overlay
from .records import packed, verify, write_gzip


def conversations(root, rows, passages):
    answers = {}
    if passages:
        with passages.open("rb") as file:
            for line in file:
                entry = json.loads(line)
                if entry["id"] in answers or not isinstance(entry["answer"], str):
                    raise ValueError("Invalid or repeated recovered passage")
                answers[entry["id"]] = entry["answer"]
    if answers.keys() != {r["id"] for r in rows if r["answer_status"] == "source_only"}:
        raise ValueError("Run the passages command for this exact split first")
    with gzip.open(root / "conversations.jsonl.gz") as file:
        for pos, (r, line) in enumerate(zip(rows, file, strict=True)):
            t = json.loads(verify(line, r["text_sha256"], r["id"]))
            if (t["position"], t["id"], t["item_id"]) != (pos, r["id"], r["item_id"]):
                raise ValueError(f"Wrong conversation at {pos}")
            value = answers.get(r["id"], t["answer"])
            yield r, t["messages"], json.loads(value) if t["answer_is_json"] else value


def recipes(root, report, rows):
    for row in rows:
        if not all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("image_sha256", "rgb_sha256")):
            raise ValueError("Invalid source hash in index")
    table = root / "recovery.jsonl.gz"
    verify(table.read_bytes(), report["recovery_sha256"], table.name)
    verify((root / "splits.json").read_bytes(), report["splits_sha256"], "splits.json")
    with gzip.open(table) as f:
        records = list(map(json.loads, f))
    positions = [
        i for i, r in enumerate(rows) if r["image_status"] != "included" and (report["split"] == "eval" or r["marked"])
    ]
    if positions != [r["position"] for r in records]:
        raise ValueError("Recovery positions differ from the split")
    return dict(zip(positions, records, strict=True))


def original_path(folder, row):
    # Use the decoded view for an archive, a rendered derived array or a non-raster source.
    view = folder / "views" / (row["rgb_sha256"] + ".png")
    if view.is_file():
        return view
    path = (folder / row["dataset"] / row["source_path_or_id"]).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise FileNotFoundError(f"{row['item_id']}: supply {view} or the extracted publisher file")
    return path


def shown_image(folder, row):
    cached = folder / "fitted" / (row["rgb_sha256"] + ".png")
    if cached.is_file():
        with Image.open(cached) as image:
            return image.convert("RGB")
    path = original_path(folder, row)
    if path.suffix.lower() == ".png" and path.parent == folder / "views":
        with Image.open(path) as image:
            original = image.convert("RGB")
    else:
        original = decode(path, row)
    if original.size != tuple(row["source_size"]) or picture_sha256(original) != row["rgb_sha256"]:
        raise ValueError(f"Wrong source view for {row['item_id']}")
    return evaluation_fit(original) if row["split"] == "eval" else fit(original)


def decode(path, row):
    view = {**(row.get("view") or {}), **(row.get("native_view") or {})}
    name = path.name.lower()
    if name.endswith((".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".webm")):
        from competition.mmbu.scripts.audit.sample_images import (  # noqa: PLC0415
            render_video,
        )

        with path.open("rb") as stream:
            return render_video(stream, view["frame_index"], {})
    if name.endswith((".dcm", ".dicom", ".ima")):
        from pydicom import dcmread  # noqa: PLC0415
        from pydicom.pixels import (  # noqa: PLC0415
            apply_modality_lut,
            apply_voi_lut,
            pixel_array,
        )

        from competition.mmbu.scripts.audit.sample_images import (  # noqa: PLC0415
            rgb,
        )

        info = dcmread(path, force=True, stop_before_pixels=True)
        pixels = pixel_array(path, index=view.get("frame_index", 0))
        if info.SamplesPerPixel == 1:
            pixels = apply_voi_lut(apply_modality_lut(pixels, info), info)
            if info.PhotometricInterpretation == "MONOCHROME1":
                pixels = -pixels.astype(float)
        return rgb(pixels)
    if name.endswith((".nii", ".nii.gz")):
        from competition.mmbu.scripts.audit.sample_images import (  # noqa: PLC0415
            rgb,
        )
        from competition.mmbu.scripts.standardize.image_input import (  # noqa: PLC0415
            read_nifti_slice,
        )

        with path.open("rb") as stream:
            return rgb(read_nifti_slice(stream, name, view["native_slice_index"], view["native_slice_axis"]))
    if name.endswith((".svs", ".tif", ".tiff")) and "tile" in view:
        from competition.mmbu.scripts.audit.sample_images import (  # noqa: PLC0415
            render_tile,
        )

        with path.open("rb") as stream:
            return render_tile(stream, **view["tile"])
    if name.endswith(".npy") and "row" in view:
        return Image.fromarray(np.load(path, mmap_mode="r", allow_pickle=False)[view["row"]]).convert("RGB")
    with Image.open(path) as image:
        if "frame_index" in view:
            image.seek(view["frame_index"])
        if image.mode in {"I", "F"} or image.mode.startswith("I;16"):
            from competition.mmbu.scripts.audit.sample_images import (  # noqa: PLC0415
                rgb,
            )

            return rgb(np.asarray(image, dtype=np.float32))
        return image.convert("RGB")


def overlay(folder, row, mark, shown=None):
    """Only the drawing style and hashes ship. Read the annotation from the local source."""
    if shown is None:
        shown = shown_image(folder, row)
    qid = mark["id"]
    if not re.fullmatch("[0-9a-f]{64}", qid):
        raise ValueError("Invalid question identifier")
    question = {
        "id": qid,
        "item_id": row["item_id"],
        "input_media_id": "input",
        "type": row["kind"],
        "region_display": mark["display"],
        "question": mark["question"],
    }
    path = folder / "marks" / (qid + ".png")
    if path.is_file():
        with Image.open(path) as image:
            area = stroke_mask(np.asarray(image.convert("L")) > 0)
        if area.size != shown.size:
            if area.size != tuple(row["source_size"]):
                raise ValueError(f"Wrong annotation grid for {qid}")
            area = stroke_mask(np.asarray(area.convert("F").resize(shown.size, Image.Resampling.BOX)) > 0)
    elif mark["display"] == "box":
        box = json.loads(path.with_suffix(".json").read_bytes())
        ((_, area),) = question_footprints(
            None, {}, dict(question, source_box=box), tuple(row["source_size"]), shown.size
        )
    else:
        raise FileNotFoundError(path)
    verify(area.tobytes(), mark["mask_sha256"], qid)
    return {
        "clean": png_data(shown),
        "footprints": [[mark["shape"], png_data(area)]],
        "question": question,
        "style": mark["style"],
    }


def cached_jpeg(folder, row):
    cache = folder / "images" / (row["image_sha256"] + ".jpg")
    if cache.is_file():
        return verify(cache.read_bytes(), row["image_sha256"], row["id"])
    return None


def rendered(folder, row, mark=None):
    cached = cached_jpeg(folder, row)
    if cached is not None:
        return cached
    if mark:
        shown = shown_image(folder, row)
        data, _ = marked_jpeg(shown, overlay(folder, row, mark, shown), row["seed"])
    else:
        data = jpeg(shown_image(folder, row))
    return verify(data, row["image_sha256"], row["id"])


def evaluation(folder, output, rows, stream, meta, download=False):
    paired = {r["picture_id"]: r["kind"] for r in rows if r["kind"] != "context"}
    examples = []
    overlays = {}
    images = output / "images"
    images.mkdir()
    for i, (r, messages, answer) in enumerate(stream):
        if i not in meta:
            continue
        record = {
            k: r[k]
            for k in ("id", "item_id", "dataset", "picture_id", "kind", "image_sha256", "source_size", "shown_size")
        }
        path = f"images/{r['image_sha256']}.jpg"
        record.update(
            image=path,
            messages=messages,
            answer=answer,
            question_id=meta[i]["question_id"],
            task_kind=paired[r["picture_id"]],
        )
        examples.append(verify(packed(record), r["example_sha256"], r["id"]) + b"\n")
        if download and r["dataset"] == "endovis2018":
            data, item = endovis_view(r)
            if item:
                verify_overlay(record, item, r["seed"])
                overlays[r["id"]] = item
            else:
                (output / path).write_bytes(data)
        elif r["marked"]:
            item = overlay(folder, r, meta[i]["mark"])
            verify_overlay(record, item, r["seed"])
            overlays[r["id"]] = item
        else:
            target = output / path
            if not target.exists():
                target.write_bytes(rendered(folder, r))
    write_gzip(output / "examples.jsonl.gz", examples)
    write_gzip(output / "overlays.json.gz", [json.dumps(overlays, sort_keys=True).encode()])


def training(root, folder, output, report, rows, stream, meta):
    public = root / "pictures.sqlite"
    if digest(public) != report["pictures_sha256"]:
        raise ValueError("Published database checksum changed")
    split = json.loads((root / "splits.json").read_bytes())
    document = list_document(rows, split["holdout_manifest_sha256"])
    Holdout(root / "holdout.zip", document["test_pool_sha256"])
    shutil.copyfile(root / "holdout.zip", output / "holdout.zip")
    with closing(sqlite3.connect(output / "pictures.sqlite", uri=True)) as db:
        db.executescript(SCHEMA)
        db.execute("CREATE INDEX picture_examples ON examples(item)")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN")
        db.execute("PRAGMA defer_foreign_keys=ON")
        db.execute("ATTACH DATABASE ? AS bundled", (public.resolve().as_uri() + "?mode=ro&immutable=1",))
        db.execute(
            "INSERT INTO pictures SELECT item,pixel_sha256,width,height,clean_jpeg,clean_sha256 FROM bundled.pictures"
        )
        db.execute("INSERT INTO examples SELECT * FROM bundled.examples")
        for i, (r, messages, answer) in enumerate(stream):
            text = json.dumps([messages, answer], ensure_ascii=False).encode()
            verify(text, r["conversation_sha256"], r["id"])
            if r["image_status"] == "included":
                continue
            if r["kind"] == "description":
                db.execute(
                    "INSERT INTO pictures VALUES(?,?,?,?,?,?)",
                    (r["item_id"], r["rgb_sha256"], *r["source_size"], rendered(folder, r), r["image_sha256"]),
                )
            marked = rendered(folder, r, meta[i]["mark"]) if r["marked"] else None
            db.execute(
                "INSERT INTO examples VALUES(?,?,?,?,?,?,?)",
                (i, r["id"], r["item_id"], marked, r["image_sha256"], text, r["conversation_sha256"]),
            )
        if (
            db.execute("SELECT count(*) FROM examples").fetchone()[0] != len(rows)
            or db.execute(
                "SELECT 1 FROM examples e JOIN pictures p ON e.item=p.item WHERE e.marked_jpeg IS NULL AND e.jpeg_sha256!=p.clean_sha256 LIMIT 1"
            ).fetchone()
        ):
            raise ValueError("Training pictures differ from index")
        data = {
            "format": FORMAT,
            "list_sha256": document["sha256"],
            "size": str(len(rows)),
            "epoch": "0",
            "complete": "1",
        }
        db.executemany("INSERT INTO metadata VALUES(?,?)", data.items())
        db.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--originals", type=Path)
    parser.add_argument(
        "--download-endovis",
        action="store_true",
        help="Fetch the selected evaluation frames from the pinned publisher archive",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Write a JSONL list of local inputs instead of a supplement"
    )
    parser.add_argument("--passages", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = resolve(args.data)
    report, rows = read_index(root)
    meta = recipes(root, report, rows)
    if args.plan:
        with args.output.open("xb") as out:
            for i, r in enumerate(rows):
                if r["image_status"] == "included":
                    continue
                request = {
                    k: r.get(k)
                    for k in (
                        "id",
                        "dataset",
                        "version",
                        "publisher",
                        "native_id",
                        "source_path_or_id",
                        "native_view",
                        "view",
                        "source_size",
                        "rgb_sha256",
                        "image_sha256",
                    )
                }
                request["raster"] = f"views/{r['rgb_sha256']}.png"
                if r["marked"]:
                    mark = meta[i]["mark"]
                    request.update(
                        annotation=f"marks/{mark['id']}.png",
                        object_id=mark["object_id"],
                        shape=mark["shape"],
                        mask_sha256=mark["mask_sha256"],
                    )
                out.write(packed(request) + b"\n")
        return
    if args.originals is None:
        parser.error("--originals is required to rebuild the split")
    if args.download_endovis and report["split"] != "eval":
        parser.error("--download-endovis is only for the evaluation split")
    stream = conversations(root, rows, args.passages)
    args.output.mkdir(parents=True, exist_ok=False)
    if report["split"] == "eval":
        evaluation(args.originals, args.output, rows, stream, meta, args.download_endovis)
    elif report["split"] == "train":
        training(root, args.originals, args.output, report, rows, stream, meta)
    else:
        raise ValueError("Unknown split")


if __name__ == "__main__":
    main()
