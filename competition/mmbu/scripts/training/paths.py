"""Paths for independent MMBU source inputs and copied training code."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(os.environ.get("MMBU_REFERENCE_ROOT", ROOT))
DATA_DOCS = REFERENCE_ROOT / "docs/data"
DEV = REFERENCE_ROOT / "data/mmbu-public"
