from pathlib import Path

import numpy
import PIL
import scipy

from competition.mmbu.scripts.standardize.common import canonical, digest

from .fingerprints import DevExclusion
from .paths import DEV, ROOT

DEFAULT_DEV = DEV / "images"


def checker_version():
    files = [
        Path(__file__),
        Path(__file__).with_name("copies.py"),
        Path(__file__).with_name("fingerprints.py"),
        ROOT / "mmbu/collect/fingerprints.py",
        ROOT / "mmbu/collect/archive_media.py",
    ]

    return digest(
        canonical(
            {
                "code": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files},
                "libraries": {"numpy": numpy.__version__, "scipy": scipy.__version__, "pillow": PIL.__version__},
            }
        )
    )


def references(directory, expected_count=3103):
    refs = DevExclusion.from_directory(directory).references
    if len(refs) != expected_count:
        raise ValueError(f"Expected {expected_count} evaluation images, got {len(refs)}")
    return refs
