import hashlib
import io
from pathlib import Path

from PIL import Image, ImageOps


def fingerprint(path, *, image=False):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    result = {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}
    if image:
        result["image"] = _image_fingerprints(path)
    return result


def fingerprint_bytes(payload, *, image=False):
    """Same fingerprints as fingerprint(path), without a temporary media file."""
    result = {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}
    if image:
        result["image"] = _image_fingerprints(io.BytesIO(payload))
    return result


def _image_fingerprints(source):
    with Image.open(source) as original:
        # All frames are checked; animated images are never silently frame zero.
        frames = []
        unreadable = []
        for index in range(getattr(original, "n_frames", 1)):
            try:
                original.seek(index)
            except SyntaxError:
                # Some camera JPEGs carry an MPO index pointing at a missing or
                # corrupt secondary image. Frame 0 is the displayed picture;
                # record the broken entries explicitly instead of hiding them.
                if original.format != "MPO" or index == 0:
                    raise
                unreadable.append(index)
                continue
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            pixels = hashlib.sha256()
            pixels.update(f"rgb-v1:{rgb.width}:{rgb.height}:".encode())
            pixels.update(rgb.tobytes())
            gray = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            values = gray.tobytes()
            bits = 0
            for y in range(8):
                for x in range(8):
                    bits = (bits << 1) | (values[y * 9 + x] > values[y * 9 + x + 1])
            frames.append(
                {
                    "frame": index,
                    "width": rgb.width,
                    "height": rgb.height,
                    "pixel_sha256": pixels.hexdigest(),
                    "dhash64": f"{bits:016x}",
                }
            )
        result = {"algorithm": "rgb-v1+dhash64-v1", "frames": frames}
        if unreadable:
            result["unreadable_mpo_frames"] = unreadable
        return result
