import csv
import io
import json
import math
import random
import re
import zipfile
from contextlib import closing
from functools import lru_cache
from itertools import combinations

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from scipy.ndimage import distance_transform_cdt, distance_transform_edt

from competition.mmbu.mmbu.figure_cues import drawing_identity, figure_text
from competition.mmbu.scripts.standardize.bbbc038 import rle_mask
from competition.mmbu.scripts.standardize.common import BUCKET, S3Seekable, bbox, key
from competition.mmbu.scripts.standardize.g5 import label_equal_value_components
from competition.mmbu.scripts.standardize.image_input import ImageInput, locate_image, open_input, read_nifti_slice
from competition.mmbu.scripts.standardize.volumes import unrle

MARK_COLOURS = {
    "red": (255, 48, 48),
    "green": (36, 220, 99),
    "yellow": (255, 225, 59),
    "cyan": (0, 255, 240),
    "magenta": (255, 64, 255),
}

COLOUR_WORD_SHARE = 0.25

QUESTION_MARK_WIDTH = 2

TINY_QUESTION_EDGE = 128

CROWDED_BOX_GAP = 4

QUESTION_STROKE_ALPHA = round(255 * 0.65)

REGION_FILL_ALPHA = round(255 * 0.33)

REGION_FILL_SHARE = 128 / 187

_NOUNS = "boxes|box|outlines|outline|contours|contour|lines|line"

_MARK_NOUN = re.compile(rf"\b(the|by|with|many) ((?:outlined|highlighted) regions?|{_NOUNS})\b", re.I)

_STYLED_NOUN = re.compile(
    r"\bthe (outlined|highlighted) ((?:[\w-]+ ){0,2}(?:regions?|cells?|lesions?|findings?|nuclei|nucleus))\b",
    re.I,
)

_MARK_PARTICIPLE = re.compile(r"\b(outlined|highlighted|marked|circled)(?= (?:in|on|within|at)\b|\?)", re.I)

_NAMED_COLOUR = re.compile(
    rf"\b(?:{'|'.join(MARK_COLOURS)}|blue|orange|white|black)[- ](?:{_NOUNS}|outlined|highlighted|mask|marked|circled)\b"
    rf"|\b(?:outlined|highlighted|marked|circled|drawn) in (?:{'|'.join(MARK_COLOURS)}|blue|orange|white|black)\b",
    re.I,
)

REGION_WORDING = (
    (
        r"\bmarked in the (?:outlined|highlighted) ((?:[\w-]+ )?regions?)\b",
        r"shown in the outlined \1",
        r"shown in the highlighted \1",
    ),
    (
        r"\b(?:highlighted|traced|marked|identified|indicated) by the (?:outline|contour|mask|mark|line)\b",
        "outlined",
        "highlighted",
    ),
    (
        r"\bdoes the (?:outline|contour|mask|mark|line) (?:identify|show|mark|highlight|trace|indicate)\b",
        "is outlined",
        "is highlighted",
    ),
    (
        r"\b(?:inside|within|in) the (?:outline|contour|mask|outlined region|highlighted region)\b",
        "inside the outline",
        "in the highlighted region",
    ),
    (r"\b(?:outlined|highlighted|masked|shaded) regions\b", "outlined regions", "highlighted regions"),
    (r"\b(?:outlined|highlighted|masked|shaded) region\b", "outlined region", "highlighted region"),
    (r"\bthe (?:outlines|contours|masks|marks)\b", "the outlines", "the highlighted regions"),
    (r"\bthe (?:outline|contour|mask|mark)\b", "the outline", "the highlighted region"),
    (r"\b(?:outlined|highlighted|shaded|marked)\b", "outlined", "highlighted"),
)


def mark_choice(question, seed=None):
    """Pick the colour of one draw and whether the prompt names it.

    With a seed the choice is fixed for each question (tests, replays); without one it
    changes on every draw, so the same question is seen in different colours across epochs.
    """
    if seed is None:
        rng = random.SystemRandom()
    else:
        rng = random.Random(json.dumps([seed, question], sort_keys=True, ensure_ascii=False))
    name = rng.choice(sorted(MARK_COLOURS))
    return name, rng.random() < COLOUR_WORD_SHARE


def colour_prompt(text, name):
    """The stored question with the drawn colour named before its mark ("the box" -> "the red box")."""
    if match := _STYLED_NOUN.search(text):
        return f"{text[: match.start(1)]}{match[2]} {match[1]} in {name}{text[match.end() :]}"
    if match := _MARK_NOUN.search(text):
        return f"{text[: match.start(2)]}{name} {text[match.start(2) :]}"
    if match := _MARK_PARTICIPLE.search(text):
        return f"{text[: match.end()]} in {name}{text[match.end() :]}"
    return text


def region_fill_choice(question, seed):
    rng = (
        random.SystemRandom()
        if seed is None
        else random.Random(json.dumps(["region fill", seed, question], sort_keys=True, ensure_ascii=False))
    )
    return rng.random() < REGION_FILL_SHARE


def region_prompt(text, *, filled, plural):
    if not text:
        return text
    for pattern, outline, fill in REGION_WORDING:
        if match := re.search(pattern, text, re.I):
            replacement = match.expand(fill if filled else outline)
            if match.group()[0].isupper():
                replacement = replacement[0].upper() + replacement[1:]
            return f"{text[: match.start()]}{replacement}{text[match.end() :]}"
    style = "highlighted" if filled else "outlined"
    return f"{text} Look at the {style} {'regions' if plural else 'region'}."


def read_image(s3, record, medium=None):
    if medium is not None:
        record = dict(record, media=[dict(medium, role="input")])
    picture = locate_image(record)
    if picture.media.get("kind") == "dicom":
        return _read_dicom(s3, picture)
    if record.get("source") == "soop" and picture.name.endswith((".nii", ".nii.gz")):
        raw = record["raw"]
        _, index, axis = picture.selector
        display_axis = ("sagittal", "coronal", "axial").index(raw["plane"])
        with open_input(s3, picture) as stream:
            pixels = read_nifti_slice(stream, picture.name, index, axis, display_axis=display_axis)
        low, high = raw["window"]
        gray = np.clip(np.nan_to_num((pixels - low) / (high - low)) * 255, 0, 255).astype("uint8")
        return Image.fromarray(gray)
    if picture.format:
        raise ValueError(f"Expected a stored still or TIFF page: {picture.name}")
    with open_input(s3, picture) as stream, Image.open(stream) as image:
        if picture.selector:
            image.seek(picture.selector[1])
        elif getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Input has no selected frame: {picture.name}")
        return image.copy()


def _read_dicom(s3, picture):
    from pydicom import dcmread  # noqa: PLC0415 - only source DICOMs need pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut, pixel_array  # noqa: PLC0415

    with open_input(s3, picture) as stream:
        dataset = dcmread(stream, force=True, stop_before_pixels=True)
        if picture.selector is None and int(dataset.get("NumberOfFrames", 1)) != 1:
            raise ValueError("DICOM has no selected frame")
        stream.seek(0)
        pixels = pixel_array(stream, index=picture.selector[1] if picture.selector else 0)
    if dataset.PhotometricInterpretation in ("MONOCHROME1", "MONOCHROME2"):
        displayed = apply_voi_lut(apply_modality_lut(pixels, dataset), dataset, index=0).astype(float)
        low, high = float(displayed.min()), float(displayed.max())
        gray = (
            ((displayed - low) * (255 / (high - low))).astype("uint8")
            if high > low
            else np.zeros_like(pixels, dtype="uint8")
        )
        return Image.fromarray(255 - gray if dataset.PhotometricInterpretation == "MONOCHROME1" else gray)
    return Image.fromarray(pixels)


def mask_medium(record, mask):
    if "kind" in mask and "uri" in mask:
        return mask
    if "media_id" in mask:
        matches = [m for m in record["media"] if m["media_id"] == mask["media_id"]]
    else:
        matches = [m for m in record["media"] if m["uri"] == mask.get("uri")]
        if "provenance" in mask:
            matches = [m for m in matches if m.get("provenance") == mask["provenance"]]
    if len(matches) != 1:
        raise ValueError(f"Mask locator matches {len(matches)} media entries")
    medium = matches[0]
    if mask.get("uri", medium["uri"]) != medium["uri"]:
        raise ValueError("Mask media ID and URI disagree")
    if "sha256" in mask and mask["sha256"] != medium.get("fingerprints", {}).get("sha256"):
        raise ValueError("Mask and media hashes disagree")
    if mask.get("encoding") == "native-multipage-tif":
        medium = dict(medium, provenance={**medium.get("provenance", {}), "frame_index": mask["page"]})
    return medium


def mask_pixels(s3, record, mask, size=None):
    if mask.get("encoding") == "row-runs":
        width, height = size
        pixels = np.zeros((height, width), dtype=bool)
        for y, start, stop in mask["runs"]:
            if not (0 <= y < height and 0 <= start < stop <= width):
                raise ValueError("Mask run exceeds the image grid")
            pixels[y, start:stop] = True
        return pixels
    if "raster" in mask:
        raster = mask["raster"]
        if raster.get("encoding") != "binary-rle-c-order-zero-based":
            raise ValueError(f"Unsupported inline mask encoding: {raster.get('encoding')}")
        return unrle(raster)
    if mask.get("encoding") == "kaggle-rle":
        return _kaggle_mask(s3, mask)
    if isinstance(mask.get("source_coco_segmentation"), dict):
        return _coco_mask(mask["source_coco_segmentation"])
    if mask.get("encoding") == "npy-instance-mask":
        return _npy_mask(s3, record, mask)
    if mask.get("encoding") == "native-npy-binary-stack":
        return _npy_stack_mask(s3, record, mask)
    media = mask_medium(record, mask)
    image = read_image(s3, record, media)
    if mask.get("encoding") == "native-masked-radiograph":
        area = np.asarray(image.convert("L")) != mask["background_value"]
        if "crop_xyxy" in mask:
            left, top, right, bottom = mask["crop_xyxy"]
            cropped = area[top:bottom, left:right]
            if cropped.sum() != area.sum():
                raise ValueError("Masked radiograph crop would drop marked pixels")
            return cropped
        return area
    pixels = np.asarray(image)
    if "colour" in mask:
        return np.all(np.asarray(image.convert("RGB")) == mask["colour"], axis=2)
    selector = mask.get("selector", {})
    component_encoding = mask.get("encoding") == "equal-value-connected-components-v1"
    if not component_encoding and not selector.keys() <= {"channel", "foreground", "value", "class_id"}:
        raise ValueError(f"Unsupported mask selector: {selector}")
    if "channel" in selector:
        pixels = pixels[:, :, selector["channel"]]
    elif pixels.ndim == 3:
        rgb = pixels[:, :, :3]
        if not np.all(rgb == rgb[:, :, :1]):
            raise ValueError("Color mask requires an explicit channel or inline geometry")
        pixels = rgb[:, :, 0]
    if component_encoding:
        if (
            selector["decoder"] != mask["encoding"]
            or selector["connectivity"] != 2
            or not selector["value"]
            or selector["component"] < 1
        ):
            raise ValueError(f"Invalid equal-value component selector: {selector}")
        labels, count = label_equal_value_components(pixels, selector["value"])
        if selector["component"] > count:
            raise ValueError("Mask component is not present in the source image")
        return labels == selector["component"]
    value = selector.get("value", selector.get("class_id", mask.get("value", mask.get("label_value"))))
    if value is not None:
        return pixels == value
    if selector.get("foreground", mask.get("foreground", "nonzero")) != "nonzero":
        raise ValueError(f"Unsupported foreground selector: {selector}")
    return pixels != 0


def _coco_mask(rle):
    height, width = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, str):
        # COCO's compressed RLE uses signed 5-bit groups and a two-run delta.
        decoded = []
        value = bits = 0
        for char in counts:
            code = ord(char) - 48
            if not 0 <= code < 64:
                raise ValueError("Invalid COCO RLE character")
            value |= (code & 31) << bits
            bits += 5
            if code & 32:
                continue
            if code & 16:
                value -= 1 << bits
            decoded.append(value + decoded[-2] if len(decoded) > 2 else value)
            value = bits = 0
        if bits:
            raise ValueError("Truncated COCO RLE")
        counts = decoded
    if any(length < 0 for length in counts) or sum(counts) != width * height:
        raise ValueError("COCO RLE does not match its image grid")
    return np.repeat(np.arange(len(counts)) % 2 != 0, counts).reshape((height, width), order="F")


@lru_cache(maxsize=2)
def _solution_rows(s3, uri):
    with closing(s3.get_object(Bucket=BUCKET, Key=key(uri))["Body"]) as body:
        return list(csv.DictReader(io.StringIO(body.read().decode())))


def _kaggle_mask(s3, mask):
    selector = mask["selector"]
    row = _solution_rows(s3, mask["uri"])[selector["row"]]
    if (row["ImageId"], int(row["Width"]), int(row["Height"])) != (
        selector["ImageId"],
        mask["width"],
        mask["height"],
    ):
        raise ValueError("Kaggle RLE selector disagrees with the solution row")
    return rle_mask(row[selector["field"]], mask["width"], mask["height"]) != 0


def _npy_mask(s3, record, mask):
    selector = mask["selector"]
    if "member" in mask:
        with (
            S3Seekable(s3, mask["uri"]) as parent,
            zipfile.ZipFile(parent) as archive,
            archive.open(mask["member"]) as stream,
        ):
            version = np.lib.format.read_magic(stream)
            read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[
                version
            ]
            shape, fortran_order, dtype = read_header(stream)
            row, channel = selector["row"], selector["channel"]
            if (
                len(shape) != 4
                or fortran_order
                or dtype.hasobject
                or not 0 <= row < shape[0]
                or not 0 <= channel < shape[3]
            ):
                raise ValueError("NPY member does not match the native mask selector")
            width_bytes = math.prod(shape[1:]) * dtype.itemsize
            stream.seek(stream.tell() + row * width_bytes)
            pixels = np.frombuffer(stream.read(width_bytes), dtype=dtype).reshape(shape[1:])[:, :, channel]
    else:
        medium = mask_medium(record, mask)
        provenance = medium.get("provenance", {})
        mode = "tar" if "tar_offset" in provenance else "zip-range" if "zip_data_offset" in provenance else "object"
        locator = ImageInput(medium, mode, None, None, "", medium["filename"])
        with open_input(s3, locator) as stream:
            pixels = np.load(stream, allow_pickle=False)
    return pixels == selector["value"]


def _npy_stack_mask(s3, record, mask):
    """One binary mask per instance stacked on the first axis (Endoscapes-Seg50 insseg/*.npy)."""
    medium = mask_medium(record, mask)
    provenance = medium.get("provenance", {})
    mode = "tar" if "tar_offset" in provenance else "zip-range" if "zip_data_offset" in provenance else "object"
    locator = ImageInput(medium, mode, None, None, "", medium["filename"])
    with open_input(s3, locator) as stream:
        stack = np.load(stream, allow_pickle=False)
    if stack.ndim != 3 or not 0 <= mask["index"] < stack.shape[0]:
        raise ValueError("NPY stack does not hold the native instance index")
    return stack[mask["index"]] != 0


def polygon_rings(obj, mask, size):
    if polygons := obj["properties"].get("polygons"):
        return [ring for part in polygons for ring in [part["exterior"], *part.get("holes", [])]]
    if vertices := mask.get("vertices") or obj.get("polygon"):
        if isinstance(vertices[0], dict):
            return [[(point["x"], point["y"]) for point in vertices]]
        if mask.get("encoding") == "source-yolo-polygon-normalized":
            width, height = size
            return [[(x * width, y * height) for x, y in vertices]]
        return [vertices]
    if mask.get("encoding") == "source-LabelMe-shape" and obj["properties"].get("shape_type") == "polygon":
        return [mask["points"]]
    segmentation = mask.get("segmentation", mask.get("source_coco_segmentation", mask.get("source_polygon")))
    if parts := mask.get("source_polygons"):
        return parts
    if isinstance(segmentation, list):
        return [list(zip(coords[::2], coords[1::2], strict=True)) for coords in segmentation]
    if obj["properties"].get("annotation_kind") == "source Supervisely polygon":
        return [mask["exterior"], *obj["properties"].get("interior", [])]
    return []


def pixel_box(box, size):
    x, y, w, h = box
    width, height = size
    # Snap only numerical noise from source floating-point conversions.
    bounds = [round(v) if abs(v - round(v)) < 1e-9 else v for v in (x, y, x + w, y + h)]
    x1, y1, x2, y2 = bounds
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Box {bounds} lies outside {size} or is empty")
    return bounds


def source_polyline_segments(record, mask):
    if mask.get("encoding") == "source-polyline-segments":
        return mask["segments"]
    if mask.get("encoding") != "source-row-per-column":
        return None
    values = record["raw"]["boundaries"][mask["variable"]][mask["boundary_index"] - 1]
    segments, run = [], []
    for x, y in enumerate(values):
        if y is not None:
            run.append((x, y))
        elif run:
            segments.append(run)
            run = []
    if run:
        segments.append(run)
    return segments


def via_outline(shape, draw, *, footprint=False):
    kind = shape["name"]
    if kind in {"polygon", "polyline"}:
        points = list(zip(shape["all_points_x"], shape["all_points_y"], strict=True))
        if len(points) < (3 if kind == "polygon" else 2):
            raise ValueError("VIA outline has too few vertices")
        if kind == "polygon" and footprint:
            draw.polygon(points, fill=255)
        else:
            draw.line(points + points[:1] if kind == "polygon" else points, fill=255)
        return kind
    if kind == "circle":
        x, y, radius = shape["cx"], shape["cy"], shape["r"]
        if radius <= 0:
            raise ValueError("VIA circle radius is not positive")
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=255, fill=255 if footprint else None)
        return kind
    if kind == "ellipse":
        x, y, a, b = (shape[k] for k in ("cx", "cy", "rx", "ry"))
        angle = shape.get("theta", 0)
        if min(a, b) <= 0:
            raise ValueError("VIA ellipse radii are not positive")
        steps = max(12, math.ceil(math.tau * max(a, b)))
        points = []
        for step in range(steps):
            t = math.tau * step / steps
            dx, dy = a * math.cos(t), b * math.sin(t)
            points.append(
                (x + dx * math.cos(angle) - dy * math.sin(angle), y + dx * math.sin(angle) + dy * math.cos(angle))
            )
        if footprint:
            draw.polygon(points, fill=255)
        else:
            draw.line(points + points[:1], fill=255)
        return kind
    return None


def region_edge(s3, record, obj, size, *, footprint=False):
    """Get the native edge, or the full area that a question mark must leave clear."""
    mask = obj.get("mask") or {}
    edge = Image.new("L", size)
    draw = ImageDraw.Draw(edge)
    width, height = size
    if mask.get("encoding") == "source-VIA-shape":
        kind = via_outline(mask["shape"], draw, footprint=footprint)
        if kind:
            return kind, edge
    segments = source_polyline_segments(record, mask)
    if segments is not None:
        if not segments:
            raise ValueError("Polyline has no segments")
        for segment in segments:
            points = [tuple(point) for point in segment]
            if not points or any(not (0 <= x < width and 0 <= y < height) for x, y in points):
                raise ValueError("Polyline is empty or lies outside the image")
            if len(points) == 1:
                draw.point(points[0], fill=255)
            else:
                draw.line(points, fill=255, width=1)
        return "polyline", edge
    rings = polygon_rings(obj, mask, size)
    if rings:
        points_by_ring = []
        for ring in rings:
            if len(ring) < 3 or any(not (math.isfinite(x) and math.isfinite(y)) for x, y in ring):
                raise ValueError("Polygon needs at least three finite vertices")
            # Pillow clips the original segments at the image edge. Preserve this
            # intersection instead of drawing an invented segment along the border.
            points = [
                (
                    min(width - 1, round(x)) if x <= width else round(x),
                    min(height - 1, round(y)) if y <= height else round(y),
                )
                for x, y in ring
            ]
            points_by_ring.append(points)
        if not footprint:
            for points in points_by_ring:
                draw.line(points + [points[0]], fill=255, width=1)
        else:
            # Only these source formats identify inner rings as holes. Other
            # multipart polygons supply separate exteriors.
            parts = obj["properties"].get("polygons")
            if parts:
                groups = [1 + len(part.get("holes", [])) for part in parts]
            elif obj["properties"].get("annotation_kind") == "source Supervisely polygon":
                groups = [len(points_by_ring)]
            else:
                groups = [1] * len(points_by_ring)
            offset = 0
            for count in groups:
                exterior, *holes = points_by_ring[offset : offset + count]
                part = Image.new("L", size) if holes else edge
                raster = ImageDraw.Draw(part)
                raster.polygon(exterior, fill=255)
                for hole in holes:
                    raster.polygon(hole, fill=0, outline=255)
                if holes:
                    edge = ImageChops.lighter(edge, part)
                offset += count
        if not edge.getbbox():
            raise ValueError("The polygon outline does not intersect this image")
        return "polygon", edge
    rectangle = (
        obj["properties"].get("annotation_kind") == "source Supervisely rectangle"
        or (mask.get("encoding") == "source-VIA-shape" and mask["shape"]["name"] == "rect")
        or (mask.get("encoding") == "source-LabelMe-shape" and obj["properties"].get("shape_type") == "rectangle")
    )
    if mask and not rectangle:
        label_value = obj["properties"].get("label_value")
        selector = mask.get("selector") or {}
        if label_value is not None and not selector and mask.get("value") is None and mask.get("label_value") is None:
            mask = {**mask, "label_value": label_value}
        foreground = mask_pixels(s3, record, mask, size)
        if foreground.shape != (height, width) or bbox(foreground) != obj["box"]:
            raise ValueError(f"Mask shape or bounds disagree with {size} / {obj['box']}")
        if footprint and mask.get("encoding") == "native-binary-outline-image":
            # Treat the interiors of the publisher's closed contours as protected too.
            padded = ImageOps.expand(Image.fromarray(foreground.astype(np.uint8) * 255), 1)
            ImageDraw.floodfill(padded, (0, 0), 128)
            return "mask", padded.crop((1, 1, width + 1, height + 1)).point(lambda value: 0 if value == 128 else 255)
        if footprint or mask.get("encoding") == "native-binary-outline-image":
            boundary = foreground
        else:
            padded = np.pad(foreground, 1)
            interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
            boundary = foreground & ~interior
        return "mask", Image.fromarray(boundary.astype(np.uint8) * 255)
    x1, y1, x2, y2 = pixel_box(obj["box"], size)
    draw.rectangle(
        (math.floor(x1), math.floor(y1), math.ceil(x2) - 1, math.ceil(y2) - 1),
        outline=255,
        fill=255 if footprint else None,
    )
    return "box", edge


def question_footprints(s3, record, question, source_size, shown_size):
    """Project the source geometry and carry its kind onto the delivered grid."""
    display = question["region_display"]
    counted = display == "boxes"
    if counted:
        identifiers = question["source_value"]
        if not identifiers or len(identifiers) != len(set(identifiers)) or len(identifiers) != question["answer"]:
            raise ValueError("Count and source instance IDs disagree")
    else:
        identifiers = [question.get("object_id")]

    objects = {obj["id"]: obj for obj in record.get("objects") or []}
    width, height = source_size
    scale_x, scale_y = shown_size[0] / width, shown_size[1] / height
    for identifier in identifiers:
        if display in {"box", "boxes"} or (display == "count-region" and question.get("count_region")):
            area = Image.new("L", shown_size)
            kind = "box"
            if display == "count-region":
                region = question["count_region"]
                if tuple(region["image_size"]) != source_size:
                    raise ValueError("Count region differs from the publisher's image grid")
                box = region["box"]
                kind = "mask"
            else:
                box = objects[identifier]["box"] if counted else question["source_box"]
            x1, y1, x2, y2 = pixel_box(box, source_size)
            ImageDraw.Draw(area).rectangle(
                (
                    math.floor(x1 * scale_x),
                    math.floor(y1 * scale_y),
                    math.ceil(x2 * scale_x) - 1,
                    math.ceil(y2 * scale_y) - 1,
                ),
                fill=255,
            )
            yield kind, area
        elif display in {"outline", "count-region"}:
            kind, area = region_edge(s3, record, objects[identifier], source_size, footprint=True)
            if kind == "box" or not area.getbbox():
                raise ValueError(f"Question cue has no supported display geometry: {display}")
            if source_size != shown_size:
                # Keep any source pixel covered by the expert annotation.
                coverage = area.convert("F").resize(shown_size, Image.Resampling.BOX)
                area = stroke_mask(np.asarray(coverage) > 0)
            yield kind, area
        else:
            raise ValueError(f"Question cue has no supported display geometry: {display}")


def stroke_mask(pixels):
    return Image.fromarray(pixels.astype(np.uint8) * 255)


def outside_strokes(areas, size, width, *, square=False):
    protected = Image.new("L", size)
    marks = []
    for area in areas:
        left, top, right, bottom = area.getbbox()
        bounds = (max(0, left - width), max(0, top - width), min(size[0], right + width), min(size[1], bottom + width))
        patch = area.crop(bounds)
        outside = np.asarray(patch) == 0
        distance = distance_transform_cdt(outside, metric="chessboard") if square else distance_transform_edt(outside)
        core = stroke_mask((distance > 0) & (distance <= 1))
        band = stroke_mask((distance > 1) & (distance <= width))
        marks.append((bounds, core, band))
        protected.paste(ImageChops.lighter(protected.crop(bounds), patch), bounds)

    stroke = ImageChops.subtract(join_strokes(marks, size, width), protected)
    if not stroke.getbbox():
        raise ValueError("Region has no visible edge outside the answer at the delivered size")
    if any(
        not ImageChops.darker(stroke.crop(bounds), ImageChops.lighter(core, band)).getbbox()
        for bounds, core, band in marks
    ):
        raise ValueError("Count instance has no drawable outline outside the answer at the delivered size")
    return stroke


def join_strokes(marks, size, width):
    """Keep every thin contour and omit the second pixel near adjacent contours."""
    layer = Image.new("L", size)
    neighbors = np.zeros(size[::-1], dtype=np.int32)
    if width > 1 and len(marks) > 1:
        for (left, top, right, bottom), core, _ in marks:
            neighbors[top:bottom, left:right] += np.asarray(core.filter(ImageFilter.MaxFilter(3))) > 0
    for bounds, core, band in marks:
        if width > 1 and len(marks) > 1:
            left, top, right, bottom = bounds
            own = np.asarray(core.filter(ImageFilter.MaxFilter(3))) > 0
            band = ImageChops.darker(band, stroke_mask(neighbors[top:bottom, left:right] == own))
        stroke = ImageChops.lighter(core, band)
        layer.paste(ImageChops.lighter(layer.crop(bounds), stroke), bounds)
    return layer


def counted_box_strokes(areas, size, width):
    rectangles = [area.getbbox() for area in areas]
    crowded = any(
        max(left - other_right, other_left - right, top - other_bottom, other_top - bottom) <= CROWDED_BOX_GAP
        for (left, top, right, bottom), (other_left, other_top, other_right, other_bottom) in combinations(
            rectangles, 2
        )
    )
    if not crowded:
        return outside_strokes(areas, size, width, square=True)

    # Draw every box in a crowded picture with the same boundary stroke.
    stroke = Image.new("L", size)
    draw = ImageDraw.Draw(stroke)
    for left, top, right, bottom in rectangles:
        draw.rectangle((left, top, right - 1, bottom - 1), outline=255)
    return stroke


def draw_question_input(
    s3, record, question, original, seed=None, *, shown=None, region_style=None, footprints=None, mark_style=None
):
    """Mark the fitted picture from source annotations or their exported footprints."""
    inputs = [medium["media_id"] for medium in record["media"] if medium["role"] == "input"]
    if record["item_id"] != question["item_id"] or inputs != [question["input_media_id"]]:
        raise ValueError("Question does not refer to this record's input media")
    shown = original if shown is None else shown
    display = question.get("region_display")
    if display is None:
        return shown, figure_text(question) if question.get("figure_cues") else question.get("question")
    if display in {"point", "points"}:
        raise ValueError("Point annotations are excluded from question inputs")
    if question.get("type") == "count" and display != "count-region":
        raise ValueError("Counted objects cannot be marked in question inputs")
    text = question.get("question") or ""
    if _NAMED_COLOUR.search(text):
        raise ValueError("Stored question names a mark colour; the colour is chosen when drawing")
    identity = drawing_identity(question)
    name, named = mark_choice(identity, seed) if mark_style is None else mark_style
    width = 1 if max(shown.size) < TINY_QUESTION_EDGE else QUESTION_MARK_WIDTH
    geometry = list(
        question_footprints(s3, record, question, original.size, shown.size) if footprints is None else footprints
    )
    areas = [area for _, area in geometry]
    if not areas or any(area.mode != "L" or area.size != shown.size for area in areas):
        raise ValueError("Question footprints do not match the displayed image grid")
    closed_region = all(kind in {"polygon", "mask", "circle", "ellipse"} for kind, _ in geometry)
    if display == "count-region" and not closed_region:
        raise ValueError("A count region requires a source mask or closed region")
    filled = closed_region and (
        display == "count-region"
        or (region_fill_choice(identity, seed) if region_style is None else region_style == "fill")
    )
    if closed_region:
        text = region_prompt(text, filled=filled, plural=len(areas) > 1)
    prompt = colour_prompt(text, name) if named and text else text or question.get("question")
    overlay = shown.copy() if shown.mode in {"RGB", "RGBA"} else shown.convert("RGB")
    colour = (*MARK_COLOURS[name], 255) if overlay.mode == "RGBA" else MARK_COLOURS[name]
    if filled:
        area = areas[0]
        edge = ImageChops.subtract(
            area,
            ImageOps.expand(area, 1).filter(ImageFilter.MinFilter(3)).crop((1, 1, area.width + 1, area.height + 1)),
        )
        interior = ImageChops.subtract(area, edge)
        overlay.paste(colour, mask=interior.point([0] * 255 + [REGION_FILL_ALPHA]))
        stroke = edge
    elif display == "boxes":
        stroke = counted_box_strokes(areas, shown.size, width)
    else:
        stroke = outside_strokes(areas, shown.size, width, square=display == "box")
    overlay.paste(colour, mask=stroke.point([0] * 255 + [QUESTION_STROKE_ALPHA]))
    return overlay, prompt
