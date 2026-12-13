import io
import zipfile
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from gzip import GzipFile

import numpy as np

from competition.mmbu.mmbu.collect.archive_media import decode_zip_media, zip_read_args

from .common import BUCKET, S3Seekable, digest, key
from .slice_samples import orient_plane

ARCHIVE = "archive only"

VOLUME = "whole volume"

SLIDE = "whole slide"

VIDEO = "whole video"

OTHER = "other"

ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".rar", ".7z", ".npz")

SLIDES = (".svs", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".vmu")

VOLUMES = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd", ".mnc", ".mgz", ".npy", ".h5", ".hdf5", ".mat", ".zarr", ".aim")

VIDEOS = (".mp4", ".mov", ".avi", ".mpeg", ".mpg", ".mkv", ".webm", ".wmv", ".m4v", ".mts")

STILLS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".jp2",
    ".j2k",
    ".jpf",
    ".jpx",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".webp",
    ".ppm",
    ".pgm",
    ".pbm",
    ".dcm",
    ".dicom",
    ".ima",
    ".jpe",
    ".avif",
    ".heic",
    ".ico",
)

TIFF = (".tif", ".tiff")

SLIDE_TIFF_SOURCES = {"camelyon16", "camelyon17"}


class ImageInputError(ValueError):
    def __init__(self, reason, detail):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason} — {detail}")


@dataclass(frozen=True)
class ImageInput:
    media: dict
    mode: str
    member: str | None
    selector: tuple | None
    format: str
    name: str


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def container(name, kind="", mime="", source=""):
    name = name.lower()
    if (
        name.endswith(SLIDES)
        or kind in ("slide", "wsi", "whole-slide")
        or "aperio" in mime
        or (name.endswith(TIFF) and kind == "other" and source in SLIDE_TIFF_SOURCES)
    ):
        return SLIDE
    if name.endswith(VOLUMES) or kind == "volume":
        return VOLUME
    if name.endswith(VIDEOS) or kind == "video" or mime.startswith("video/"):
        return VIDEO
    if name.endswith(ARCHIVES) or kind == "archive" or mime in ("application/zip", "application/x-tar"):
        return ARCHIVE
    return None


def locate_image(record):
    """Validate the explicit input role, byte locator and optional pixel selector."""
    media = record.get("media")
    if not isinstance(media, list) or any(not isinstance(m, dict) for m in media):
        raise ImageInputError(OTHER, "Missing or invalid media list")
    inputs = [m for m in media if str(m.get("role", "")).split(":", 1)[0] == "input"]
    if not inputs:
        archives = [m for m in media if m.get("role") == "archive" or container(m.get("filename") or "") == ARCHIVE]
        if archives:
            raise ImageInputError(ARCHIVE, "No input media entry selects a single image from the archive")
        raise ImageInputError(OTHER, "No input media entry")
    if len(inputs) != 1:
        if all(m.get("kind") == "dicom" for m in inputs):
            raise ImageInputError(VOLUME, f"{len(inputs)} input DICOM instances with no single instance selected")
        reasons = {container(m.get("filename") or "", m.get("kind"), m.get("mime_type") or "") for m in inputs}
        if len(reasons) == 1 and None not in reasons:
            raise ImageInputError(reasons.pop(), f"{len(inputs)} inputs with no single image selected")
        raise ImageInputError(OTHER, f"Expected one input, found {len(inputs)}")
    medium = inputs[0]
    uri = medium.get("uri")
    if not isinstance(uri, str) or not uri.startswith(f"s3://{BUCKET}/") or not key(uri):
        raise ImageInputError(OTHER, "Input lacks a valid S3 object URI")
    path, _, fragment = uri.partition("#")
    provenance = medium.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise ImageInputError(OTHER, "Invalid input provenance")
    filename = medium.get("filename") or ""
    underlying = path.rsplit("/", 1)[-1].lower()
    mode, member = "object", None
    has_tar = "tar_offset" in provenance or "tar_length" in provenance
    has_zip = any(field in provenance for field in ("zip_data_offset", "zip_compressed_length", "zip_compression"))
    if has_tar and has_zip:
        raise ImageInputError(OTHER, "Conflicting TAR and ZIP byte ranges")
    if has_tar:
        if not integer(provenance.get("tar_offset")) or not integer(provenance.get("tar_length"), 1):
            raise ImageInputError(OTHER, "Invalid TAR byte range")
        mode = "tar"
    elif has_zip:
        if (
            not integer(provenance.get("zip_data_offset"))
            or not integer(provenance.get("zip_compressed_length"), 1)
            or not integer(provenance.get("zip_compression"))
            or not integer(provenance.get("zip_member_size", (medium.get("fingerprints") or {}).get("size_bytes")), 1)
        ):
            raise ImageInputError(OTHER, "Incomplete ZIP byte range or missing uncompressed size")
        mode = "zip-range"
    elif underlying.endswith((".zip", ".npz")):
        member = next(
            (
                provenance[field]
                for field in ("zip_member", "member", "source_member", "original_member")
                if provenance.get(field)
            ),
            fragment,
        )
        if isinstance(member, str) and member.strip() and not member.endswith("/"):
            if fragment and fragment != member:
                raise ImageInputError(OTHER, "Conflicting ZIP member names")
            mode, filename = "zip-member", member
        else:
            raise ImageInputError(ARCHIVE, "ZIP object has no image member selector")
    elif underlying.endswith(ARCHIVES):
        raise ImageInputError(ARCHIVE, "Archive object has no readable image byte range")
    elif fragment:
        raise ImageInputError(OTHER, "Object URI fragment has no supported byte locator")

    mime = medium.get("mime_type") or ""
    name = filename if mode != "object" else filename or underlying
    declared = container(name, medium.get("kind"), mime, record.get("source", ""))
    if mode == "object":
        declared = container(underlying) or declared
    selectors = [field for field in ("slice_index", "frame_index", "tile") if field in provenance]
    # These older collectors put source-frame lineage on materialized stills.
    fingerprints = (medium.get("fingerprints") or {}).get("image") or {}
    frames = fingerprints.get("frames") or []
    if (
        not declared
        and (provenance.get("operation") or provenance.get("conversion"))
        and len(frames) == 1
        and not fingerprints.get("unreadable_mpo_frames")
    ):
        selectors = [field for field in selectors if field != "frame_index"]
    if len(selectors) > 1:
        raise ImageInputError(OTHER, "Conflicting pixel selectors")
    selector = None
    if selectors:
        field = selectors[0]
        value = provenance[field]
        if field == "tile":
            if (
                not isinstance(value, dict)
                or set(value) != {"level", "x", "y"}
                or not all(integer(value[k]) for k in ("level", "x", "y"))
            ):
                raise ImageInputError(OTHER, "Tile requires nonnegative level, x and y tile indices")
            selector = (field, value["level"], value["x"], value["y"])
        else:
            axis = provenance.get("slice_axis", 2)
            if not integer(value) or (field == "slice_index" and not integer(axis)):
                raise ImageInputError(OTHER, "Invalid zero-based slice or frame index")
            selector = (field, value, axis) if field == "slice_index" else (field, value)
    expected = {VOLUME: "slice_index", SLIDE: "tile", VIDEO: "frame_index"}
    if declared == ARCHIVE:
        raise ImageInputError(ARCHIVE, "Input selects an archive rather than image bytes")
    if declared in expected and (selector is None or selector[0] != expected[declared]):
        raise ImageInputError(declared, f"Input lacks a {expected[declared]} selector")
    if selector and (
        (selector[0] == "tile" and declared != SLIDE and not name.lower().endswith(TIFF))
        or (selector[0] == "slice_index" and declared != VOLUME and not name.lower().endswith(TIFF))
    ):
        raise ImageInputError(OTHER, "Pixel selector is incompatible with the input format")
    if not selector and (len(frames) > 1 or fingerprints.get("unreadable_mpo_frames")):
        reason = VOLUME if name.lower().endswith(TIFF) else OTHER
        raise ImageInputError(reason, "Input contains multiple image pages or frames")
    if not (
        declared
        or medium.get("kind") in ("image", "dicom")
        or mime.startswith("image/")
        or mime == "application/dicom"
        or name.lower().endswith(STILLS)
    ):
        raise ImageInputError(OTHER, "Input does not identify a supported image or selected plane")
    return ImageInput(medium, mode, member, selector, declared or "", name.lower())


@contextmanager
def open_input(s3, picture):
    """Read a single member or expose its parent as a bounded, seekable stream."""
    medium = picture.media
    uri = medium["uri"]
    provenance = medium.get("provenance") or {}
    options = {"Bucket": BUCKET, "Key": key(uri)}
    if picture.mode == "object" and picture.selector:
        with S3Seekable(s3, uri) as stream:
            yield stream
        return
    if picture.mode == "zip-member":
        with S3Seekable(s3, uri) as parent, zipfile.ZipFile(parent) as archive:
            if sum(info.filename == picture.member for info in archive.infolist()) != 1:
                raise ImageInputError(OTHER, "ZIP member is missing or ambiguous")
            with archive.open(picture.member) as stream:
                yield stream
        return
    if picture.mode == "tar":
        start, length = provenance["tar_offset"], provenance["tar_length"]
        options["Range"] = f"bytes={start}-{start + length - 1}"
    elif picture.mode == "zip-range":
        options["Range"] = zip_read_args(medium)
        length = provenance["zip_compressed_length"]
    response = s3.get_object(**options)
    with closing(response["Body"]) as body:
        payload = body.read()
    if "Range" in options and len(payload) != length:
        raise ImageInputError(OTHER, "Input byte range does not exist in full")
    if picture.mode == "zip-range":
        payload = decode_zip_media(payload, medium)
    expected_sha = (medium.get("fingerprints") or {}).get("sha256")
    if expected_sha and digest(payload) != expected_sha:
        raise ImageInputError(OTHER, "Input bytes differ from the stored SHA-256")
    with io.BytesIO(payload) as stream:
        yield stream


def read_nifti_slice(stream, name, index, axis, *, display_axis=None):
    import nibabel as nib  # noqa: PLC0415 - only source NIfTI volumes need nibabel

    compressed = GzipFile(fileobj=stream) if name.endswith(".gz") else nullcontext(stream)
    with compressed as native:
        sizeof_hdr = native.read(4)
        native.seek(0)
        image_type = (
            nib.Nifti2Image
            if 540 in (int.from_bytes(sizeof_hdr, "little"), int.from_bytes(sizeof_hdr, "big"))
            else nib.Nifti1Image
        )
        image = image_type.from_file_map({"image": nib.FileHolder(fileobj=native)})
        if len(image.shape) != 3 or axis >= 3 or index >= image.shape[axis]:
            raise ValueError("Slice must select exactly one plane of a 3D volume")
        selector = [slice(None)] * 3
        selector[axis] = index
        pixels = np.asanyarray(image.dataobj[tuple(selector)])
        if not pixels.size:
            raise ValueError("Empty volume plane")
        if display_axis is None:
            return pixels
        orientation = nib.orientations.io_orientation(image.affine)
        if not np.isfinite(orientation).all() or orientation[axis, 0] != display_axis:
            raise ValueError("Recorded plane disagrees with source NIfTI directions")

        in_plane = np.delete(orientation, axis, axis=0)
        for dimension in np.flatnonzero(in_plane[:, 1] < 0):
            pixels = np.flip(pixels, axis=dimension)
        ras_plane = pixels.transpose(np.argsort(in_plane[:, 0]))
        return orient_plane(ras_plane, display_axis, radiological=True)
