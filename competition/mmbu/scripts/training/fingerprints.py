import hashlib
from pathlib import Path
from urllib.parse import urlsplit

import boto3

from competition.mmbu.mmbu.collect.archive_media import decode_zip_media, zip_read_args
from competition.mmbu.mmbu.collect.fingerprints import fingerprint

from .copies import COPY_REASON, is_copy


class DevExclusion:
    """Input pixels only: exact or pixel-confirmed copies exclude; all else clears."""

    def __init__(self, references, *, dev_directory=None, media_loader=None):
        self.references = references
        self.dev_directory = (
            Path(dev_directory) if dev_directory else Path(__file__).resolve().parents[2] / "data/mmbu-public/images"
        )
        self.media_loader = media_loader or self._read_media

    def _read_media(self, media):
        uri = media["uri"]
        if uri.startswith("s3://"):
            parsed = urlsplit(uri)
            args = {"Bucket": parsed.netloc, "Key": parsed.path.lstrip("/")}
            p = media.get("provenance", {})
            if "tar_offset" in p:
                args["Range"] = f"bytes={p['tar_offset']}-{p['tar_offset'] + p['tar_length'] - 1}"
            elif "zip_data_offset" in p:
                args["Range"] = zip_read_args(media)
            if not hasattr(self, "_s3"):
                self._s3 = boto3.Session(profile_name="agents", region_name="us-east-1").client("s3")
            data = self._s3.get_object(**args)["Body"].read()
            if "zip_data_offset" in p:
                data = decode_zip_media(data, media)
        else:
            data = Path(uri.removeprefix("file://")).read_bytes()
        if hashlib.sha256(data).hexdigest() != media["fingerprints"]["sha256"]:
            raise ValueError("Copy-check input SHA mismatch")
        return data

    def _confirm(self, media, reference):
        path = self.dev_directory / reference["ref"]
        if path.parent != self.dev_directory or not path.is_file():
            raise ValueError("Strict copy check requires local dev image pixels: " + reference["ref"])
        data = self.media_loader(media)
        if hashlib.sha256(data).hexdigest() != media["fingerprints"]["sha256"]:
            raise ValueError("Copy-check input SHA mismatch")
        if fingerprint(path)["sha256"] != reference["sha256"]:
            raise ValueError("Copy-check dev image SHA mismatch")
        return is_copy(data, path)

    @classmethod
    def from_directory(cls, directory):
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"dev image directory missing: {directory}")
        references = []
        for path in sorted(directory.iterdir()):
            if path.is_file() and not path.name.startswith("."):
                references.append({"ref": path.name, **fingerprint(path, image=True)})
        if not references:
            raise ValueError("empty dev image reference set")
        return cls(references, dev_directory=directory)

    def check(self, record, *, max_distance=4):
        if not 0 <= max_distance <= 64:
            raise ValueError("max_distance must be between 0 and 64")
        return self._check(record, self.references, max_distance)

    def _check(self, record, references, max_distance):
        matches = []
        for media in record["media"]:
            if media.get("role", "input") != "input" or media.get("kind", "image") != "image":
                continue
            fp = media["fingerprints"]
            for reference in references:
                reason = None
                distance = None
                if fp["sha256"] == reference["sha256"]:
                    reason = "sha256"
                for frame in fp.get("image", {}).get("frames", []):
                    for other in reference.get("image", {}).get("frames", []):
                        if frame["pixel_sha256"] == other["pixel_sha256"]:
                            reason = reason or "pixel_sha256"
                        current = (int(frame["dhash64"], 16) ^ int(other["dhash64"], 16)).bit_count()
                        distance = min(distance, current) if distance is not None else current
                if (
                    reason is None
                    and distance is not None
                    and distance <= max_distance
                    and self._confirm(media, reference)
                ):
                    reason = "pixel_copy"
                if reason:
                    matches.append(
                        {
                            "media_id": media["media_id"],
                            "dev_ref": reference["ref"],
                            "reason": reason,
                            "distance": distance,
                        }
                    )

        result = {
            "status": "exclude" if matches else "clear",
            "reference_count": len(self.references),
            "max_distance": max_distance,
            "matches": matches,
        }
        if matches:
            result["reason"] = COPY_REASON
        return result


class IndexedDevExclusion(DevExclusion):
    """Equivalent distance-4 check with indexed exact hashes and dHash bands.

    Five disjoint bands guarantee that hashes within four flipped bits share
    at least one band. Candidates still pass the original full comparison.
    """

    _BANDS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))

    def __init__(self, references, **kwargs):
        super().__init__(references, **kwargs)
        self._bytes = {}
        self._pixels = {}
        self._bands = {}
        for index, reference in enumerate(references):
            self._bytes.setdefault(reference["sha256"], set()).add(index)
            for frame in reference.get("image", {}).get("frames", []):
                self._pixels.setdefault(frame["pixel_sha256"], set()).add(index)
                value = int(frame["dhash64"], 16)
                for offset, width in self._BANDS:
                    band = (offset, (value >> offset) & ((1 << width) - 1))
                    self._bands.setdefault(band, set()).add(index)

    def check(self, record, *, max_distance=4):
        if max_distance != 4:
            return super().check(record, max_distance=max_distance)
        candidates = set()
        for media in record["media"]:
            if media.get("role", "input") != "input" or media.get("kind", "image") != "image":
                continue
            fp = media["fingerprints"]
            candidates.update(self._bytes.get(fp["sha256"], ()))
            for frame in fp.get("image", {}).get("frames", []):
                candidates.update(self._pixels.get(frame["pixel_sha256"], ()))
                value = int(frame["dhash64"], 16)
                for offset, width in self._BANDS:
                    band = (offset, (value >> offset) & ((1 << width) - 1))
                    candidates.update(self._bands.get(band, ()))
        result = self._check(record, [self.references[i] for i in sorted(candidates)], max_distance)
        result["reference_count"] = len(self.references)
        return result
