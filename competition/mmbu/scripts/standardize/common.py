import collections
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np

from competition.mmbu.scripts.index.build_datasets_index import BUCKET


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(uri):
    prefix = f"s3://{BUCKET}/"
    if not uri.startswith(prefix):
        raise ValueError("Only the existing raw bucket is allowed: " + uri)
    return uri[len(prefix) :].split("#", 1)[0]


def bbox(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


class S3Seekable(io.RawIOBase):
    """ZIP central directory and selected members via bounded cached S3 ranges."""

    def __init__(self, s3, uri, *, etag=None, parallel_blocks=1):
        if not 1 <= parallel_blocks <= 8:
            raise ValueError("Parallel ranges must fit in the S3 block cache")
        self.workers = ThreadPoolExecutor(max_workers=parallel_blocks) if parallel_blocks > 1 else None
        self.parallel_blocks = parallel_blocks
        self.etag = etag
        self.s3, self.key = s3, key(uri)
        self.size = s3.head_object(Bucket=BUCKET, Key=self.key)["ContentLength"]
        self.pos = 0
        self.cache = collections.OrderedDict()
        self.block = 1024 * 1024

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError("Negative seek")
        return self.pos

    def close(self):
        if getattr(self, "workers", None) is not None:
            self.workers.shutdown()
            self.workers = None
        super().close()

    def fetch_block(self, idx):
        start = idx * self.block
        stop = min(start + self.block, self.size) - 1
        args = {"Bucket": BUCKET, "Key": self.key, "Range": f"bytes={start}-{stop}"}
        if self.etag is not None:
            args["IfMatch"] = self.etag
        with closing(self.s3.get_object(**args)["Body"]) as stream:
            data = stream.read()
        if len(data) != stop - start + 1:
            raise OSError("Short S3 range")
        return data

    def fill_cache(self, idx):
        start = idx - idx % self.parallel_blocks
        stop = min(start + self.parallel_blocks, (self.size + self.block - 1) // self.block)
        missing = [index for index in range(start, stop) if index not in self.cache]
        blobs = self.workers.map(self.fetch_block, missing) if self.workers else map(self.fetch_block, missing)
        for index, data in zip(missing, blobs, strict=True):
            self.cache[index] = data
            if len(self.cache) > 8:
                self.cache.popitem(last=False)

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        parts = []
        while self.pos < end:
            idx = self.pos // self.block
            if idx not in self.cache:
                self.fill_cache(idx)
            self.cache.move_to_end(idx)
            data = self.cache[idx]
            start = self.pos % self.block
            length = min(len(data) - start, end - self.pos)
            if length <= 0:
                raise OSError("Short S3 range")
            parts.append(data[start : start + length])
            self.pos += length
        return b"".join(parts)
