"""Read an immutable set of rendered examples for a sealed one-epoch run."""

import io
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from PIL import Image

from .live_examples import Example
from .sources import sha256

FORMAT = "mmbu-staged-examples-v1"


class StagedExamples:
    """Read the same JPEG, conversation and target as the live dataset."""

    def __init__(self, document, path, indices=None):
        self.rows = document["examples"]
        self.indices = range(len(self.rows)) if indices is None else indices
        self.path = Path(path).resolve()
        self._connection = None
        self._pid = None
        with closing(self._connect()) as database:
            metadata = dict(database.execute("SELECT name, value FROM metadata"))
        if metadata != {
            "format": FORMAT,
            "list_sha256": document["sha256"],
            "size": str(len(self.rows)),
            "epoch": "0",
            "complete": "1",
        }:
            raise ValueError("Staged examples do not match the sealed training list or are incomplete")

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)

    def set_epoch(self, epoch):
        if epoch != 0:
            raise ValueError("Staged examples are sealed for epoch zero")

    def __len__(self):
        return len(self.indices)

    def example(self, index):
        index = self.indices[index]
        if index < 0:
            index += len(self.rows)
        if self._pid != os.getpid():
            if self._connection is not None:
                self._connection.close()
            self._connection = self._connect()
            self._pid = os.getpid()
        row = self.rows[index]
        staged = self._connection.execute(
            """SELECT e.id, p.pixel_sha256, p.width, p.height,
                      COALESCE(e.marked_jpeg, p.clean_jpeg), e.jpeg_sha256, e.conversation, e.conversation_sha256
               FROM examples e JOIN pictures p ON p.item = e.item WHERE e.position = ?""",
            (index,),
        ).fetchone()
        if staged is None or staged[:2] != (row["id"], row["picture_sha256"]):
            raise ValueError(f"Missing or mismatched staged example: {row['id']}")
        _, _, width, height, payload, digest, conversation, conversation_digest = staged
        if sha256(payload) != digest or sha256(conversation) != conversation_digest:
            raise ValueError(f"Staged example failed its SHA-256 check: {row['id']}")
        messages, target = json.loads(conversation)
        with Image.open(io.BytesIO(payload)) as image:
            return Example(image.convert("RGB"), messages, target, (width, height), payload)

    def __getitem__(self, index):
        return {"mmbu_example": self.example(index)}
