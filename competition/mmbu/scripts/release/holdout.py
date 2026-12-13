"""Check the original split without exposing lists of source identifiers."""

import hashlib
import json
import re
from zipfile import ZipFile

from .records import sha

DIGEST = "0331bdb30fa909a2d61fd1dfc1f761c10b058f131d7c18cccdd562122261d8a9"


class Holdout:
    def __init__(self, path, expected):
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST:
                raise ValueError("Unexpected holdout archive")
        self.path = path
        with ZipFile(path) as archive:
            rules = json.loads(archive.read("rules.json"))
        if rules["digest"] != expected:
            raise ValueError("Frozen test-pool index differs from the training list")
        self.rules = {
            name: [(re.compile(r["match"]), r.get("range"), set(r.get("values", []))) for r in entry["rules"]]
            for name, entry in rules["datasets"].items()
        }
        self.current = None

    def contains(self, dataset, item):
        if self.current != dataset:
            with ZipFile(self.path) as archive:
                raw = archive.read(dataset + ".bin")
            self.excluded = {raw[i : i + 32] for i in range(0, len(raw), 32)}
            self.current = dataset
        if hashlib.sha256(item.encode()).digest() in self.excluded:
            return True
        for pattern, interval, values in self.rules.get(dataset, ()):
            match = pattern.search(item)
            if match:
                value = match.group(1) if pattern.groups else match.group(0)
                if interval:
                    if interval[0] <= int(value) <= interval[1]:
                        return True
                elif not values or sha(value.encode()) in values:
                    return True
        return False
