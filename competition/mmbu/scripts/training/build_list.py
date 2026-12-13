"""Build a sealed list of training references from live MMBU releases."""

import argparse
import gzip
import heapq
import inspect
import json
import tempfile
import traceback
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from boto3.s3.transfer import TransferConfig

from competition.mmbu.mmbu.common import rows as dev_rows
from competition.mmbu.mmbu.common import task_group
from competition.mmbu.mmbu.context_answers import targets
from competition.mmbu.scripts.index.s3_ledger import read_ledger
from competition.mmbu.scripts.release.holdout import Holdout
from competition.mmbu.scripts.standardize.image_input import ImageInputError
from competition.mmbu.scripts.testset.score import KIND_OF_TASK, modality_key
from competition.mmbu.scripts.training.leak_check import DEFAULT_DEV, checker_version
from competition.mmbu.scripts.training.live_examples import (
    FORMAT,
    TASKS,
    LeakCheck,
    archive_member_record,
    fit,
    jpeg,
    load_picture,
    picture_sha256,
    png,
    publisher_test,
    rank,
    render_example,
    unwrap_question,
)
from competition.mmbu.scripts.training.sources import (
    BUCKET,
    REVISION,
    Sources,
    description_media,
    description_text,
    input_media,
    object_ref,
    ref_payload,
    refs,
    resolved,
    row_ref,
    same_media,
    sha256,
)

from .eval_holdout import EvalHoldout, source_identity
from .paths import DATA_DOCS, DEV, REFERENCE_ROOT

SEED = 20261210
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "halo-mmbu-list"
POOL_FILE = DATA_DOCS / "test-set-groups.json"
COUNT_DECISIONS = DATA_DOCS / "marks-review-1210/counting-decisions.json"


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


@lru_cache(maxsize=1)
def pool_index():
    return json.loads(POOL_FILE.read_text())["datasets"]


@lru_cache(maxsize=16)
def test_pool(dataset):
    info = pool_index()[dataset]
    raw = (DATA_DOCS / "test-pool" / f"{dataset}.txt.gz").read_bytes()
    if sha256(raw) != info["pool_file"]["sha256"]:
        raise ValueError(f"Frozen test pool SHA-256 differs for {dataset}")
    items = set(gzip.decompress(raw).decode().splitlines())
    if len(items) != info["pool_records"]:
        raise ValueError(f"Frozen test pool size differs for {dataset}")
    return items


def clear_picture(dataset, item, pool, record=None, description=None):
    status = ((record or {}).get("exclusion") or {}).get("status")
    if status not in {None, "clear", "exclude"}:
        raise ValueError(f"Unknown source exclusion state for {item}: {status}")
    return item not in pool and status != "exclude" and not publisher_test(dataset, item, record, description)


def archives(store, live, workers):
    found = {}

    def visit(ref):
        if ref["format"] == "verified-question-archive":
            found[ref["sha256"]] = ref
        elif ref["format"] == REVISION:
            for parent in store.manifest(ref)["parents"]:
                visit(parent)

    for row in live:
        for ref in refs(row, "question"):
            visit(ref)
    destination = store.cache.parent / "archives"
    destination.mkdir(exist_ok=True)

    def download(ref):
        sha = ref["sha256"]
        path = destination / f"{sha}.tar"
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=destination) as directory:
                temporary = Path(directory) / "archive.tar"
                store.client.download_file(
                    BUCKET, ref["key"], str(temporary), Config=TransferConfig(max_concurrency=4)
                )
                temporary.replace(path)
        store.archive_index(sha)
        store.archives[ref["key"]] = path

    with ThreadPoolExecutor(max_workers=min(workers, 4)) as executor:
        list(executor.map(download, found.values()))


def context_candidates(store, row, release, pool, shard_limit, seed):
    dataset = row["dataset"]
    # Prefer a deterministic spread over the release. Select all shards on small datasets.
    shards = sorted(release["shards"], key=lambda s: rank(seed, dataset, s["sha256"]))[:shard_limit]
    locations = {}
    for shard in shards:
        obj = object_ref(shard)
        for line, record in store.records(obj):
            item = record["item_id"]
            if input_media(record) and clear_picture(dataset, item, pool, record):
                locations[item] = (row_ref(obj, line), input_media(record), targets(record)[0])
    return locations, shards


def collect_dataset(store, row, release, seed, shard_limit, keep, decisions):
    dataset = row["dataset"]
    pool = test_pool(dataset)
    contexts, shards = context_candidates(store, row, release, pool, shard_limit, seed)
    pictures = {}
    for obj in store.descriptions(row):
        for line, row_data in store.records(obj):
            item = row_data["item_id"]
            context = contexts.get(item)
            if not context or not same_media(context[1], description_media(row_data)):
                continue
            if not isinstance(description_text(row_data), str) or not description_text(row_data).strip():
                continue
            if not clear_picture(dataset, item, pool, description=row_data):
                continue
            key, _, fields = context
            modality = (
                fields.get("modality") or (row_data.get("image_context") or {}).get("modality") or row["modality"]
            )
            picture = {
                "dataset": dataset,
                "item_id": item,
                "modality": modality_key(modality),
                "description": row_ref(obj, line),
                "picture": key,
                "options": {},
            }
            if fields:
                picture["options"]["context"] = {"source": key}
            pictures[item] = picture

    for reference in refs(row, "question"):
        for source, question, locator in store.questions(dataset, reference, shards):
            item = question["item_id"]
            kind = question["type"]
            if item not in pictures or kind not in TASKS:
                continue
            if (
                kind == "count"
                and reference["format"] != REVISION
                and not reference.get("revised_counts")
                and decisions.get(dataset, {}).get("action") != "keep"
            ):
                continue
            media_question = bool(locator and locator[0] == "media")
            medium = contexts[item][1]
            if media_question:
                if question.get("region_display") or not same_media(medium, question.get("media")):
                    continue
            elif question.get("input_media_id") != medium["media_id"]:
                continue
            selected = pictures[item]["options"]
            value = {"source": source, "priority": rank(seed, question["id"])}
            if media_question:
                value["media_question"] = True
            if kind not in selected or value["priority"] < selected[kind]["priority"]:
                selected[kind] = value

    cells = defaultdict(list)
    for picture in pictures.values():
        for kind in picture["options"]:
            cells[picture["modality"], kind].append(picture)
    selected = {}
    for (_modality, kind), candidates in cells.items():
        for picture in heapq.nsmallest(keep, candidates, key=lambda p: rank(seed, kind, p["item_id"])):
            selected[picture["item_id"]] = picture
    return list(selected.values()), len(pictures)


def gather(store, live, contexts, cache, pin, ledger, args):
    out = cache / "candidates"
    out.mkdir(exist_ok=True)
    decisions = json.loads(COUNT_DECISIONS.read_text())
    signature = sha256(
        packed(
            [
                ledger,
                pin["sha256"],
                args.seed,
                args.shards,
                args.cap,
                sha256((inspect.getsource(collect_dataset) + inspect.getsource(context_candidates)).encode()),
                sha256((Path(__file__).parent / "sources.py").read_bytes()),
            ]
        )
    )[:16]

    def one(row):
        dataset = row["dataset"]
        path = out / f"{dataset}-{signature}.json"
        if path.exists():
            return dataset, *json.loads(path.read_bytes())
        selected, joined = collect_dataset(
            store, row, contexts[dataset], args.seed, args.shards, max(28, args.cap // 2), decisions
        )
        part = path.with_suffix(".tmp")
        part.write_bytes(packed([selected, joined]))
        part.replace(path)
        return dataset, selected, joined

    result, supplied, failures = [], {}, []
    live = sorted(live, key=lambda r: int(r["description_records"] or "0"), reverse=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(one, row): row["dataset"] for row in live}
        for i, task in enumerate(as_completed(futures), 1):
            try:
                dataset, rows, joined = task.result()
            except Exception:
                failures.append(futures[task])
                print(f"Source read failed for {futures[task]}:\n{traceback.format_exc()}", flush=True)  # noqa: T201 (CLI progress)
                continue
            result.extend(rows)
            supplied[dataset] = len(rows)
            print(  # noqa: T201 (CLI progress)
                f"Indexed {i}/{len(live)} {dataset}: {len(rows)} candidates from {joined} joined pictures", flush=True
            )
    if failures:
        raise ValueError(f"Could not read releases for {', '.join(sorted(failures))}")
    return result, supplied


def training_task_kind(row):
    # The dev release tags all 54 LYSTO count questions as classification.
    if row["task"] == "classification | lymphocyte count":
        return "count"
    return KIND_OF_TASK[task_group(row)]


def training_dev_weights():
    dev = dev_rows(DEV)
    modalities = [modality_key(row["metadata_modality"]) for row in dev]
    return {
        "task": Counter((training_task_kind(row), modality) for row, modality in zip(dev, modalities, strict=True)),
        "context": Counter(modalities),
    }


def quotas(weights, total):
    divisor = sum(weights.values())
    exact = {key: divmod(count * total, divisor) for key, count in weights.items()}
    result = {key: pair[0] for key, pair in exact.items()}
    for key in sorted(weights, key=lambda k: (-exact[k][1], k))[: total - sum(result.values())]:
        result[key] += 1
    return result


class Planner:
    """Choose unique picture pairs. Each pair contributes a description and a task or context turn."""

    def __init__(self, candidates, cap, seed):
        self.cap, self.seed = cap // 2, seed
        self.used, self.dataset = set(), Counter()
        self.cells, self.by_dataset = defaultdict(list), defaultdict(list)
        for picture in candidates:
            for kind in picture["options"]:
                self.cells[kind, picture["modality"]].append(picture)
            self.by_dataset[picture["dataset"]].append(picture)
        for cell, rows in self.cells.items():
            rows.sort(key=lambda p: rank(seed, cell, p["item_id"]))
        for rows in self.by_dataset.values():
            rows.sort(key=lambda p: rank(seed, "dataset", p["item_id"]))
        self.rejected = set()
        self.by_kind, self.by_lane = Counter(), Counter()

    def available(self, picture, kind):
        return (
            picture["item_id"] not in self.used
            and (picture["item_id"], kind) not in self.rejected
            and self.dataset[picture["dataset"]] < self.cap
        )

    def take(self, picture, kind, lane):
        self.used.add(picture["item_id"])
        self.dataset[picture["dataset"]] += 1
        self.by_kind[lane, picture["dataset"], kind] += 1
        self.by_lane[lane, picture["dataset"]] += 1
        return picture, kind, lane

    def even(self):
        for dataset in sorted(self.by_dataset, key=lambda d: (self.by_lane["dataset", d], rank(self.seed, d))):
            chosen = None
            for picture in self.by_dataset[dataset]:
                for kind in picture["options"]:
                    if not self.available(picture, kind):
                        continue
                    priority = (self.by_kind["dataset", dataset, kind], rank(self.seed, kind, picture["item_id"]))
                    if chosen is None or priority < chosen[0]:
                        chosen = priority, picture, kind
            if chosen is not None:
                return self.take(*chosen[1:], "dataset")
        raise ValueError("Too few distinct pictures for the requested list and cap")

    def dev(self, cell):
        kind, modality = cell
        for alternatives in (
            (cell,),
            tuple(k for k in self.cells if k[0] == kind),
            tuple(k for k in self.cells if k[1] == modality),
            tuple(self.cells),
        ):
            best = None
            for other in alternatives:
                seen = set()
                for index, picture in enumerate(self.cells[other]):
                    dataset = picture["dataset"]
                    if dataset in seen or not self.available(picture, other[0]):
                        continue
                    seen.add(dataset)
                    score = (self.dataset[dataset], index, other)
                    if best is None or score < best[0]:
                        best = score, picture, other[0]
            if best is not None:
                return self.take(best[1], best[2], "dev")
        raise ValueError("Too few distinct pictures for the requested list and cap")

    def reject(self, pick, picture_wide=False):
        picture, kind, lane = pick
        self.used.remove(picture["item_id"])
        self.dataset[picture["dataset"]] -= 1
        self.by_kind[lane, picture["dataset"], kind] -= 1
        self.by_lane[lane, picture["dataset"]] -= 1
        self.rejected.update((picture["item_id"], k) for k in (picture["options"] if picture_wide else [kind]))


def selection_queue(size, dev):
    pairs = size // 2
    a = pairs // 2
    task_quota = quotas(dev["task"], a // 2)
    context_quota = quotas({("context", m): n for m, n in dev["context"].items()}, a - a // 2)
    dev_cells = sorted(
        (cell for cell, n in (task_quota | context_quota).items() for _ in range(n)),
        key=lambda cell: (task_quota.get(cell, context_quota.get(cell, 0)), cell),
    )
    queue = deque()
    for cell in dev_cells:
        queue.extend((cell, None))
    queue.extend([None] * (pairs - 2 * a))
    return queue, task_quota | context_quota


def mix2_queue(size, dev, supply):
    pairs = size // 2
    task_total = pairs - pairs // 4
    targets = quotas(dict.fromkeys(TASKS, 1), task_total)
    targets["context"] = pairs // 4
    dev_kinds = quotas(targets, pairs // 2)
    dev_cells = {}
    dataset_kinds = []
    for kind in sorted(targets, key=lambda kind: (supply[kind] / max(1, targets[kind]), kind)):
        weights = {cell: n for cell, n in dev["task"].items() if cell[0] == kind}
        if not weights:
            weights = {(kind, modality): n for modality, n in dev["context"].items()}
        dev_cells.update(quotas(weights, dev_kinds[kind]))
        dataset_kinds.extend([(kind, None)] * (targets[kind] - dev_kinds[kind]))
    dev_slots = [cell for cell, n in dev_cells.items() for _ in range(n)]
    queue = deque(slot for slots in zip(dev_slots, dataset_kinds, strict=False) for slot in slots)
    queue.extend(dataset_kinds[len(dev_slots) :])
    return queue, dev_cells


class Mix2Planner(Planner):
    """Keep the two sampling lanes while allocating an explicit kind to each pair."""

    def __init__(self, candidates, cap, seed):
        super().__init__(candidates, cap, seed)
        self.mix_counts = Counter()
        self.dev_groups = defaultdict(lambda: defaultdict(list))
        self.dataset_groups = defaultdict(lambda: defaultdict(list))
        self.dataset_rank = {dataset: rank(seed, dataset) for dataset in self.by_dataset}
        for cell, pictures in self.cells.items():
            for index, picture in enumerate(pictures):
                dataset = picture["dataset"]
                self.dev_groups[cell][dataset].append((index, picture))
                self.dataset_groups[cell[0]][dataset].append(picture)
        for kind, datasets in self.dataset_groups.items():
            for pictures in datasets.values():
                pictures.sort(key=lambda p: rank(seed, kind, p["item_id"]))
        self.cursors = {}

    def choose(self, slot):
        kind, modality = slot
        if modality is None:
            candidate = self.dataset_pick(kind)
            lane = "dataset"
        else:
            candidate = self.dev_pick(kind, modality)
            lane = "dev"
        if candidate is None:
            return None
        self.mix_counts[kind] += 1
        return self.take(candidate, kind, lane)

    def select(self, slots):
        self.cursors.clear()
        picks = [self.choose(slot) for slot in slots]
        for index, (kind, modality) in enumerate(slots):
            if picks[index] is not None:
                continue
            alternatives = TASKS.keys() - {kind} if kind in TASKS else ()
            for other_kind in sorted(alternatives, key=lambda kind: (self.mix_counts[kind], kind)):
                picks[index] = self.choose((other_kind, modality))
                if picks[index] is not None:
                    break
            if picks[index] is None:
                raise ValueError(f"Too few distinct {kind} pictures for the requested mix and dataset cap")
        return picks

    def reject(self, pick, picture_wide=False):
        super().reject(pick, picture_wide)
        self.mix_counts[pick[1]] -= 1

    def dataset_pick(self, kind):
        groups = self.dataset_groups[kind]
        for dataset in sorted(groups, key=lambda d: (self.by_lane["dataset", d], self.dataset_rank[d])):
            rows = groups[dataset]
            key = (kind, None, dataset)
            cursor = self.cursors.get(key, 0)
            if self.dataset[dataset] >= self.cap:
                continue
            while cursor < len(rows) and not self.available(rows[cursor], kind):
                cursor += 1
            self.cursors[key] = cursor
            if cursor < len(rows):
                return rows[cursor]
        return None

    def dev_pick(self, kind, modality):
        cell = kind, modality
        for cells in ((cell,), (other for other in self.dev_groups if other[0] == kind and other != cell)):
            best = None
            for other in cells:
                for dataset, rows in self.dev_groups.get(other, {}).items():
                    count = self.dataset[dataset]
                    if count >= self.cap or (best is not None and count > best[0][0]):
                        continue
                    key = (*other, dataset)
                    cursor = self.cursors.get(key, 0)
                    while cursor < len(rows) and not self.available(rows[cursor][1], kind):
                        cursor += 1
                    self.cursors[key] = cursor
                    if cursor < len(rows):
                        index, picture = rows[cursor]
                        score = (count, index, other)
                        if best is None or score < best[0]:
                            best = score, picture
            if best is not None:
                return best[1]
        return None


def example_rows(pick):
    picture, kind, lane = pick
    common = {k: picture[k] for k in ("dataset", "item_id", "modality", "picture")}
    option = picture["options"][kind]
    return [
        {
            **common,
            "id": f"{picture['item_id']}:description",
            "kind": "description",
            "source": picture["description"],
            "lane": lane,
        },
        {
            **common,
            "id": f"{picture['item_id']}:{kind}",
            "kind": kind,
            "source": option["source"],
            "lane": lane,
            **({"media_question": True} if option.get("media_question") else {}),
        },
    ]


def validate_manifest(document):
    if document.get("format") != FORMAT:
        raise ValueError("Unrecognized training-list format")
    checksum = document.get("sha256")
    if checksum != sha256(packed({k: v for k, v in document.items() if k != "sha256"})):
        raise ValueError("Training list SHA-256 differs")
    pool_checksum = document.get("test_pool_sha256")
    archive = REFERENCE_ROOT / "holdout.zip"
    public = Holdout(archive, pool_checksum) if archive.is_file() else None
    if public is None and pool_checksum and sha256(POOL_FILE.read_bytes()) != pool_checksum:
        raise ValueError("Frozen test-pool index differs from the training list")
    examples = document["examples"]
    if len(examples) != document["size"] or len({r["id"] for r in examples}) != len(examples):
        raise ValueError("Training list example count or uniqueness differs")
    counts, pictures, modes = Counter(), defaultdict(Counter), defaultdict(set)
    for row in sorted(examples, key=lambda r: r["dataset"]):
        dataset, item = row["dataset"], row["item_id"]
        held = (
            public.contains(dataset, item) if public else item in test_pool(dataset) or publisher_test(dataset, item)
        )
        if held:
            raise ValueError(f"Frozen or publisher test picture in training list: {item}")
        counts[dataset] += 1
        pictures[item][row["kind"]] += 1
        modes[item].add((dataset, packed(row["picture"]), row["picture_sha256"]))
    if max(counts.values(), default=0) > document["cap"]:
        raise ValueError("Training list exceeds dataset cap")
    if any(c["description"] != 1 or sum(c.values()) > 2 for c in pictures.values()):
        raise ValueError("Every picture must have exactly one description")
    if any(len(m) != 1 for m in modes.values()) or len({next(iter(m))[2] for m in modes.values()}) != len(pictures):
        raise ValueError("Training list reuses a picture under a different reference")
    return document


def check_pick(client, pick, records, checker, pool, seed, eval_holdout=None):
    picture, kind, lane = pick
    record = resolved(records, picture["picture"])
    description = resolved(records, picture["description"])
    item = picture["item_id"]
    dataset = picture["dataset"]
    try:
        if not clear_picture(dataset, item, pool, record, description):
            return None, "source or split exclusion", True
        medium = input_media(record)
        if eval_holdout is not None:
            identity = source_identity(medium)
            if eval_holdout.source_copy(dataset, item, identity):
                return None, "Halo eval exact source reference", True
        if checker.source_copy(medium):
            return None, "dev copy by source fingerprint", True
        record = archive_member_record(client, record)
        original = load_picture(client, record)
        if checker.pixel_copy(png(original)):
            return None, "dev copy by rendered pixels", True
        clean = jpeg(fit(original))
        if checker.pixel_copy(clean):
            return None, "dev copy by rendered pixels", True
        digest = picture_sha256(original)
    except (ImageInputError, ValueError, OSError, KeyError, IndexError) as error:
        return None, f"image: {error}", True

    if eval_holdout is not None:
        clean_sha = sha256(clean)
        if (
            digest in eval_holdout.exact["rgb_sha256"]
            or clean_sha in eval_holdout.exact["matched_fit_clean_jpeg_sha256"]
            or eval_holdout.pixel_copy(clean, clean_sha)
        ):
            return None, "Halo eval exact or confirmed copy on unmarked pixels", True

    option = picture["options"][kind]
    source = resolved(records, option["source"])
    if kind in TASKS:
        source = unwrap_question(source)
    if option.get("media_question"):
        record = {**record, "media": [{**medium, "media_id": source["input_media_id"]}]}
    try:
        example = render_example(client, record, kind, source, rank(seed, 0, f"{item}:{kind}"), original=original)
        if kind in TASKS and source.get("region_display") and checker.pixel_copy(example.payload):
            return None, "dev copy after drawing", False
    except (ImageInputError, ValueError, OSError, KeyError, IndexError, StopIteration) as error:
        return None, f"{kind}: {error}", False
    if eval_holdout is not None:
        rendered_sha = sha256(example.payload)
        if rendered_sha != clean_sha and eval_holdout.pixel_copy(example.payload, rendered_sha):
            return None, "Halo eval exact or confirmed copy on task pixels", False
        eval_holdout.evidence[item, kind] = {
            "dataset": dataset,
            "item_id": item,
            "kind": kind,
            "rgb_sha256": digest,
            "clean_jpeg_sha256": clean_sha,
            "task_jpeg_sha256": rendered_sha,
            "source_media": identity,
        }
    return digest, None, False


def build(store, candidates, args, ledger, pin, supplied, eval_holdout=None):
    mix = getattr(args, "mix", "default")
    weights = training_dev_weights()
    if mix == "mix2":
        supply = Counter(kind for picture in candidates for kind in picture["options"])
        queue, target = mix2_queue(args.size, weights, supply)
        planner = Mix2Planner(candidates, args.cap, args.seed)
    else:
        queue, target = selection_queue(args.size, weights)
        planner = Planner(candidates, args.cap, args.seed)
    requested = len(queue)
    checker = LeakCheck(DEFAULT_DEV)
    records, photos, examples = {}, set(), []
    observed = Counter()
    rejected = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Choose the initial allocation before image I/O so each pinned shard is read once.
        while queue:
            cells = list(queue)
            queue.clear()
            if mix == "mix2":
                picks = planner.select(cells)
            else:
                picks = [planner.dev(cell) if cell is not None else planner.even() for cell in cells]
            pointer_groups = ([p["picture"], p["description"], p["options"][kind]["source"]] for p, kind, _ in picks)
            needed = [
                ref for group in pointer_groups for ref in group if (ref_payload(ref), ref["line"]) not in records
            ]
            records.update(store.resolve(needed, workers=args.workers))

            def verify(pick):
                options = {"eval_holdout": eval_holdout} if eval_holdout is not None else {}
                return check_pick(
                    store.client, pick, records, checker, test_pool(pick[0]["dataset"]), args.seed, **options
                )

            for cell, pick, (digest, reason, picture_wide) in zip(
                cells, picks, executor.map(verify, picks), strict=True
            ):
                picture, kind, lane = pick
                if reason or digest in photos:
                    problem = reason or "identical source pixels"
                    rejected[problem] += 1
                    planner.reject(pick, picture_wide or not reason)
                    queue.append(cell)
                    print(f"Replaced {picture['item_id']} [{kind}]: {problem}", flush=True)  # noqa: T201 (CLI progress)
                    continue
                photos.add(digest)
                examples.extend({**row, "picture_sha256": digest} for row in example_rows(pick))
                if lane == "dev":
                    observed[kind, picture["modality"]] += 1
                if len(photos) % 100 == 0:
                    print(f"Verified {len(photos)}/{requested} training pictures", flush=True)  # noqa: T201 (CLI progress)
    if args.size % 2:
        # A single description-only row accounts for an odd requested total.
        while True:
            pick = planner.even()
            picture, kind, _ = pick
            records.update(
                store.resolve([picture["picture"], picture["description"], picture["options"][kind]["source"]])
            )
            digest, reason, picture_wide = check_pick(
                store.client, pick, records, checker, test_pool(picture["dataset"]), args.seed
            )
            if reason or digest in photos:
                planner.reject(pick, picture_wide or not reason)
                rejected[reason or "identical source pixels"] += 1
                continue
            examples.append({**example_rows(pick)[0], "picture_sha256": digest})
            break
    examples.sort(key=lambda row: rank(args.seed, "output", row["id"]))
    result = {
        "format": FORMAT,
        "size": args.size,
        "cap": args.cap,
        "seed": args.seed,
        "ledger_sha256": ledger,
        "context_release": pin,
        "test_pool_sha256": sha256(POOL_FILE.read_bytes()),
        "leak_check": {
            "checker_sha256": checker_version(),
            "dev_references_sha256": checker.refs_sha256,
            "replacements": dict(rejected),
        },
        "context_shards_per_dataset": args.shards,
        "candidate_counts": supplied,
        "dev_targets": [[*cell, n] for cell, n in sorted(target.items())],
        "dev_selected": [[*cell, n] for cell, n in sorted(observed.items())],
        "examples": examples,
    }
    if mix == "mix2":
        result["mix"] = mix
    if eval_holdout is not None:
        result["eval_manifest_sha256"] = eval_holdout.manifest_sha256
    result["sha256"] = sha256(packed(result))
    return result


def pinned_ledger(path, live):
    payload = path.read_bytes()
    _, rows = read_ledger(payload)
    selected = {row["dataset"]: row for row in rows if row["status"] == "live"}
    active = {row["dataset"]: row for row in live}
    if selected.keys() != active.keys():
        raise ValueError("Active datasets differ from the pinned training ledger")
    for dataset, row in selected.items():
        for kind in ("description", "question", "context"):
            if refs(row, kind) != refs(active[dataset], kind):
                raise ValueError(f"Active {kind} references differ from the pinned ledger for {dataset}")
    return sha256(payload), list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shards", type=int, default=2, help="Maximum context shards sampled per dataset")
    parser.add_argument("--mix", choices=("default", "mix2"), default="default")
    parser.add_argument(
        "--pinned-ledger", type=Path, help="Rebuild from a saved ledger whose active references still match"
    )
    parser.add_argument(
        "--eval-bundle", type=Path, help="Local eval-1500 manifest and unmarked images for the overlap proof"
    )
    parser.add_argument("--overlap-proof", type=Path, help="Output path for the compressed evaluation overlap proof")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.size < 2 or args.shards < 1 or args.workers < 1:
        parser.error("size must be at least two; shards and workers must be positive")
    args.cap = args.cap or max(2, (args.size + 49) // 50)
    if args.cap < 2:
        parser.error("cap must be at least two")
    if args.mix == "mix2" and not (args.pinned_ledger and args.eval_bundle):
        parser.error("mix2 requires --pinned-ledger and --eval-bundle")
    if bool(args.eval_bundle) != bool(args.overlap_proof) or (args.eval_bundle and args.size % 2):
        parser.error("an even size, --eval-bundle and --overlap-proof are required together")
    if args.overlap_proof and args.overlap_proof.resolve() == args.output.resolve():
        parser.error("the training list and overlap proof must have different output paths")
    eval_holdout = EvalHoldout(args.eval_bundle) if args.eval_bundle else None
    store = Sources(args.cache / "objects")
    ledger, live = store.ledger()
    if args.pinned_ledger:
        ledger, live = pinned_ledger(args.pinned_ledger, live)
    pin, contexts = store.context(live)
    print(len(live), "live datasets", ledger, pin, flush=True)  # noqa: T201 (CLI progress)
    archives(store, live, args.workers)
    candidates, supplied = gather(store, live, contexts, args.cache, pin, ledger, args)
    print(f"Indexed {len(candidates)} candidate pictures", flush=True)  # noqa: T201 (CLI progress)
    document = build(store, candidates, args, ledger, pin, supplied, eval_holdout)
    validate_manifest(document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part = args.output.with_suffix(".tmp")
    payload = packed(document) + b"\n"
    payload = gzip.compress(payload, mtime=0) if args.output.suffix == ".gz" else payload
    if eval_holdout is not None:
        proof = eval_holdout.proof(document, sha256(payload), len(payload))
        args.overlap_proof.parent.mkdir(parents=True, exist_ok=True)
        proof_part = args.overlap_proof.with_name(args.overlap_proof.name + ".tmp")
        proof_part.write_bytes(gzip.compress(packed(proof) + b"\n", mtime=0))
        proof_part.replace(args.overlap_proof)
    part.write_bytes(payload)
    part.replace(args.output)
    print(args.output, document["sha256"], flush=True)  # noqa: T201 (CLI progress)


if __name__ == "__main__":
    main()
