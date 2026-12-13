"""Only the optional original source reader uses a configured bucket."""

import json

from competition.mmbu.scripts.training.paths import DATA_DOCS

_SOURCE = DATA_DOCS / "current-context-release.json"
BUCKET = json.loads(_SOURCE.read_text()).get("bucket", "") if _SOURCE.is_file() else ""
