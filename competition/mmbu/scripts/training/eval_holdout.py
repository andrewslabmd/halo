"""Verify training pictures against the frozen Halo evaluation release."""

import json
from collections import defaultdict

from competition.mmbu.eval_data import EVAL_FILE, image_path, load_release
from competition.mmbu.mmbu.collect.fingerprints import fingerprint, fingerprint_bytes

from .fingerprints import IndexedDevExclusion
from .sources import VIEW_FIELDS, media_hash, sha256


def source_identity(medium):
    provenance = medium.get("provenance") or {}
    return {
        "sha256": media_hash(medium),
        "media_id": medium["media_id"],
        "uri": medium["uri"],
        "view": {field: provenance[field] for field in VIEW_FIELDS if field in provenance},
    }


def source_keys(dataset, item, medium):
    view = json.dumps(medium["view"], sort_keys=True, separators=(",", ":"))
    keys = {
        "item_id": item,
        "item_in_dataset": (dataset, item),
        "source_uri_member_and_view": (medium["uri"], medium["sha256"], view),
        "stored_input_identity": (medium["uri"], medium["sha256"], medium["media_id"], view),
    }
    if medium["sha256"]:
        keys["source_media_sha256_and_view"] = (medium["sha256"], view)
    return keys


class EvalHoldout:
    """Check the same source identities, JPEG hashes and pixel copies as candidate-1210."""

    def __init__(self, directory):
        manifest = directory / EVAL_FILE
        if not manifest.is_file():
            raise ValueError(f"Missing local evaluation manifest: {manifest}")
        self.manifest_sha256 = sha256(manifest.read_bytes())
        _, self.release = load_release(str(manifest))
        self.exact = defaultdict(set)
        for picture in self.release["pictures"]:
            keys = source_keys(picture["dataset"], picture["item_id"], picture["source_media"])
            for key, value in keys.items():
                self.exact[key].add(value)
            self.exact["rgb_sha256"].add(picture["rgb_sha256"])
            self.exact["matched_fit_clean_jpeg_sha256"].add(picture["train_clean_jpeg_sha256"])
        references = []
        for row in self.release["rows"]:
            digest = row["image_sha256"]
            self.exact["as_sent_jpeg_sha256"].add(digest)
            if row["kind"] == "context":
                path = directory / image_path(row["image"])
                reference = fingerprint(path, image=True)
                if reference["sha256"] != digest:
                    raise ValueError(f"Frozen evaluation image differs: {path.name}")
                references.append({"ref": path.name, **reference})
        self.checker = IndexedDevExclusion(
            references, dev_directory=directory / "images", media_loader=lambda medium: medium["payload"]
        )
        self.refs_sha256 = sha256(json.dumps(references, sort_keys=True).encode())
        self.evidence = {}

    def source_copy(self, dataset, item, medium):
        return any(value in self.exact.get(key, ()) for key, value in source_keys(dataset, item, medium).items())

    def pixel_copy(self, payload, digest):
        if digest in self.exact["as_sent_jpeg_sha256"]:
            return True
        medium = {
            "media_id": "picture",
            "kind": "image",
            "payload": payload,
            "fingerprints": fingerprint_bytes(payload, image=True),
        }
        return self.checker.check({"media": [medium]})["status"] == "exclude"

    def proof(self, document, list_sha256, list_bytes):
        descriptions = {
            row["item_id"]: row["picture_sha256"] for row in document["examples"] if row["kind"] == "description"
        }
        evidence = [
            self.evidence[row["item_id"], row["kind"]] for row in document["examples"] if row["kind"] != "description"
        ]
        if descriptions != {row["item_id"]: row["rgb_sha256"] for row in evidence}:
            raise ValueError("Overlap evidence must cover every selected picture")
        exact = dict.fromkeys(self.exact, 0)
        for row in evidence:
            keys = source_keys(row["dataset"], row["item_id"], row["source_media"])
            keys["rgb_sha256"] = row["rgb_sha256"]
            keys["matched_fit_clean_jpeg_sha256"] = row["clean_jpeg_sha256"]
            for key, value in keys.items():
                exact[key] += value in self.exact.get(key, ())
            exact["as_sent_jpeg_sha256"] += bool(
                {row["clean_jpeg_sha256"], row["task_jpeg_sha256"]} & self.exact["as_sent_jpeg_sha256"]
            )
        if any(exact.values()):
            raise ValueError(f"Training release contains exact evaluation overlap: {exact}")
        return {
            "train_examples": document["size"],
            "train_pictures": len(evidence),
            "train_manifest_sha256": document["sha256"],
            "train_file_sha256": list_sha256,
            "train_file_bytes": list_bytes,
            "training_build_ledger_sha256": document["ledger_sha256"],
            "eval_questions": len(self.release["rows"]),
            "eval_pictures": len(self.release["pictures"]),
            "eval_manifest_file_sha256": self.manifest_sha256,
            "eval_fingerprints_sha256": self.refs_sha256,
            "eval_near_copy_final_eval_inputs_checked": len(self.checker.references),
            "eval_near_copy_matches_in_final_training": 0,
            "exact_overlap": exact,
            "dev_checker": document["leak_check"],
            "dev_exact_or_near_copies_in_final_training": 0,
            "training_picture_evidence": evidence,
        }
