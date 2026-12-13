"""Join the frozen examples to attribution, source records and component evidence.

The public CSV lists the scope of the candidate, including conflicts that still
need resolution. The pinned index remains the record of which bytes it contains.
"""

import argparse
import ast
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .records import RECHECK, checked_text, eligible, verify

QA = {"kvasir-vqa", "slake", "vqa-rad"}
FIGURES = {"pmc-oa-g4", "medicat", "multicare", "roco-v2"}
REPORTS = {"openi-iu-cxr", "padchest", "scin", "tufts-dental"}
PERMISSION = {"hyperkvasir", "kvasir-capsule", "kvasir-vqa"}
NOTES = {
    "isic2018": "All selected inputs are from Task 1–2 training, validation or test. The Task 3 diagnosis licence does not apply to this subset.",
    "hpa": "Credit Human Protein Atlas and cite each image in hpa-attribution.csv. This excludes third-party content.",
    "bbbc013": "Credit Ilya Ravkin, BBBC013v1 and Ljosa et al. Only channel and context facts enter the text.",
    "lysto": "Use the Zenodo training and test deposit terms. The challenge website carries a separate notice.",
    "amos22": "Use the named Zenodo labelled release. Retain the archive notices and cite Ji et al.",
    "cataract1k": "Retain the original Synapse notice and Ghamsarian et al. citation.",
    "idrid": "Retain the attribution terms supplied with the original archives.",
    "gingivitis": "Caption sentences are parsed for tooth sites and grades and compared to box annotations.",
    "intelkamat": "Source text here includes structured images.csv fields used for factual labels.",
    "grazpedwri-dx": "Descriptions use the released object annotations and study metadata.",
    "cbis-ddsm": "TCIA specifies image and classification CSV terms separately. Both lists use CC BY 3.0.",
    "lidc-idri": "TCIA covers the images and the radiologist XML under CC BY 3.0.",
    "lidc-idri-xray": "TCIA includes CR and DX. Retain the instance identifier and frame with the image citation.",
    "endovis2018": "Public retrieval and a matching digest do not establish permission to redistribute images or masks.",
    "abdomenct1k": "Upstream terms vary. Do not extend the FLARE22 image grant to tumor-subset labels.",
    "flare22": "Link to the public information page only. Do not pass on file links.",
}
EXTRA_BUILDERS = {
    "cataracts": "descriptions/cataracts_desc.py",
    "endovis2018": "descriptions/endovis2018_desc.py",
    "lus-7seg": "descriptions/lus7seg.py",
    "surgical-tools": "descriptions/surgical_tools_photos.py",
    "medicat": "questions/v3/medicat_descriptions.py",
    "pmc-oa-g4": "questions/v3/pmc_description_release.py",
}
MISSING_FIELDS = {
    "corn1": "Nerve fiber mask",
    "corn2": "Confocal image quality",
    "corn3": "Nerve fiber tortuosity",
    "corn1500": "Nerve fiber tortuosity",
    "fgadr": "Diabetic retinopathy grade",
    "retouch": "Fluid region masks",
    "oasis": "Brain MRI modality and context",
}


def source_files(repo, datasets):
    records = {}
    for path in sorted((repo / "docs/data").glob("collection-g*-sources.json")):
        raw = json.loads(path.read_text())
        entries = raw.get("sources", raw)
        for name, entry in entries.items() if isinstance(entries, dict) else ((r["id"], r) for r in entries):
            if name in datasets and entry.get("license"):
                records[name] = path.name
    builders = defaultdict(list)
    for path in sorted((repo / "scripts/descriptions").glob("*.py")):
        strings = {
            n.value
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        for name in datasets:
            if path.stem == name.replace("-", "_") or name in strings:
                builders[name].append("descriptions/" + path.name)
    for name, path in EXTRA_BUILDERS.items():
        if not (repo / "scripts" / path).exists():
            raise ValueError(path)
        builders[name].append(path)
    return records, builders


def evidence_links(review, extras):
    links = {}
    for path in (review, extras):
        for line in path.read_text().splitlines():
            match = re.match(r"^\| `([^\x60]+)` \| ", line)
            if not match:
                continue
            name = match[1]
            for url in re.findall(r"\]\((https?://[^ )]+)\)", line):
                parsed = urlsplit(url)
                if parsed.username or parsed.query or "download" in parsed.path.lower() or "s3." in parsed.netloc:
                    continue
                if name == "flare22":
                    continue
                links.setdefault(name, []).append(url)
    links["oct5k"] = ["https://doi.org/10.5522/04/22128671.v4"]
    return links


def hpa_credit(row):
    prefix = re.fullmatch(r"https:/images/(\d+/[a-zA-Z0-9_]+)", row["native_id"])[1]
    if prefix.replace("/", "_") + ".jpg" != row["source_path_or_id"]:
        raise ValueError("HPA accession and source filename disagree")
    return {
        "item_id": row["item_id"],
        "image_credit": "Human Protein Atlas",
        "version": "26",
        "atlas": "https://v26.proteinatlas.org",
        "image_url": f"https://images.proteinatlas.org/{prefix}_blue_red_green.jpg",
        "source_sha256": row["media_sha256"],
        "licence": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "RGB conversion, image fitting and JPEG encoding for model input",
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            checked_text(json.dumps(row))
            writer.writerow(row)


def selection(data):
    counts = defaultdict(Counter)
    sources = {}
    for split in ("train", "eval"):
        folder = data / split
        report = json.loads((folder / "coverage.json").read_text())
        for filename, key in (("sources.csv", "sources_sha256"), ("index.jsonl.gz", "index_sha256")):
            verify((folder / filename).read_bytes(), report[key], filename)
        with (folder / "sources.csv").open() as stream:
            for row in csv.DictReader(stream):
                if sources.setdefault(row["dataset"], row) != row:
                    raise ValueError("Inconsistent split citations")
        credits = {}
        with gzip.open(folder / "index.jsonl.gz", "rt") as stream:
            for item in map(json.loads, stream):
                name = item["dataset"]
                stats = counts[name]
                stats[split] += 1
                stats[item["kind"]] += 1
                stats["marked"] += item["marked"]
                included = eligible(sources[name])
                expected = ("included", "source_only") if "text_sha256" in item else ("withheld",)
                if (item["image_status"] == "included") != included or item["answer_status"] not in (
                    ("included",) if included else expected
                ):
                    raise ValueError(f"Inconsistent image or answer status for {name}")
                if name == "isic2018" and not re.match(
                    r"ISIC2018_Task1-2_(Training|Validation|Test)_Input/", item["native_id"]
                ):
                    raise ValueError("Unexpected ISIC subset")
                if name == "hpa":
                    credits[item["item_id"]] = hpa_credit(item)
                if name == "avt":
                    stats["upstream"] += item["native_id"].lower().startswith(("kits", "rider"))
        write_csv(folder / "hpa-attribution.csv", list(credits.values()))
    if set(sources) != set(counts) or len(sources) != 279:
        raise ValueError("Source union changed")
    return counts, sources


def decisions(name, source, stats):
    terms = source["terms"]
    included = eligible(source)
    qualified = "Candidate with credit and change notice" if terms != "CC0" else "Candidate under CC0"
    status = qualified if included else "Withheld"
    image = label = caption = status
    question = "Project wording, included" if included else "Project wording, paired answers withheld"
    notes = []
    if name in RECHECK:
        image = "Withheld pending scope check"
        if name in {"octa500", "lnq", "otitis-media"}:
            label = caption = "Withheld pending scope check"
        notes.append(RECHECK[name])
    if name in NOTES:
        notes.append(NOTES[name])
    if name in QA:
        question = "Withheld, publisher QA in source"
        notes.append("Check original question and answer rights separately from images.")
    if name in FIGURES:
        question = "Withheld, caption-derived tasks"
        notes.append("Check each figure, caption and subcaption against its original article and credit line.")
    if name in REPORTS:
        notes.append("Check any report, free text or other contributor wording separately from factual labels.")
    if name in PERMISSION:
        notes.append("Written competition permission is unverified.")
    if not included:
        notes.append(
            f"Outside this candidate under the recorded terms ({terms}). No independent licence inferred for answers or captions."
        )
    if not stats["description"]:
        caption = "No descriptions selected"
    if not stats["train"] + stats["eval"] - stats["description"] - stats["context"]:
        question = "Project description and context prompts only"
    return {
        "images": image,
        "labels_and_geometry": label,
        "questions": question,
        "captions": caption,
        "exceptions": " ".join(notes),
    }


def question_evidence(name, stats, formats, repo):
    scripts = []
    if stats["context"]:
        scripts.append("questions/v3/publish_context.py")
    if stats["description"]:
        scripts.append("training/live_examples.py (description prompt)")
    if stats["train"] + stats["eval"] > stats["description"] + stats["context"]:
        if name in FIGURES:
            scripts.append("questions/v3/export_caption_questions.py")
        if "counting-question-revision" in formats:
            scripts.append("questions/v3/counting_revision.py")
        paths = sorted((repo / "scripts/questions/v3/mappings").glob(name + "*.json"))
        for path in paths:
            if name in json.loads(path.read_text()):
                scripts.append("questions/v3/mappings/" + path.name)
        if name in {"slake", "kvasir-vqa"}:
            scripts.append("Publisher QA in source. Check individual origin.")
        elif (repo / "scripts/questions/v3/spec.json").is_file():
            scripts.append(
                "questions/v3/build.py"
                if name in json.loads((repo / "scripts/questions/v3/spec.json").read_text())
                else "questions/v3/annotation_converter.py (general method)"
            )
    return " | ".join(scripts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mmbu", type=Path)
    parser.add_argument("notes", type=Path)
    args = parser.parse_args()
    repo = args.mmbu
    root = args.notes / "medministral-release" / "candidate"
    counts, sources = selection(root)
    records, builders = source_files(repo, sources)
    links = evidence_links(args.notes / "dataset-licenses.md", args.notes / "publish-licences-1212.md")
    ledger = repo / "results/training-list-1210/ledger.csv"
    verify(ledger.read_bytes(), "a077b00356c85426694e849fed178f3f1db9e196d511a1d34780d17114752e5e", "ledger")
    with ledger.open(encoding="utf-8-sig") as file:
        table = {v["dataset"]: v for v in csv.DictReader(file)}
    rows = []
    for name, source in sorted(sources.items()):
        stats, info = counts[name], table[name]
        if any(stats[split] != int(source[split]) for split in ("train", "eval")):
            raise ValueError(f"Row mismatch for {name}")
        if stats["description"] and source["license_url"] and not builders[name]:
            raise ValueError(f"Missing caption script for {name}")
        task_formats = sorted({ref["format"] for ref in json.loads(info["question_refs"] or "[]")})
        evidence = list(dict.fromkeys(links.get(name, []) + [source["publisher"]]))
        rows.append(
            {
                "dataset": name,
                "train_rows": stats["train"],
                "eval_rows": stats["eval"],
                "description_rows": stats["description"],
                "context_rows": stats["context"],
                "marked_rows": stats["marked"],
                "candidate_files": "yes" if eligible(source) else "no",
                "terms": source["terms"],
                "publisher": source["publisher"],
                "license_url": source["license_url"],
                **decisions(name, source, stats),
                "label_fields_in_source": info["annotation_types"]
                or MISSING_FIELDS.get(name, "Ledger field empty. See the source builder."),
                "task_source_format": " | ".join(task_formats) or "Context only",
                "question_evidence": question_evidence(name, stats, task_formats, repo),
                "caption_script_evidence": " | ".join(builders[name]) if stats["description"] else "",
                "acquisition_record": records.get(name, "Pinned ledger"),
                "evidence_urls": " | ".join(evidence),
            }
        )
    write_csv(root / "sources-by-component.csv", rows)
    summary = {
        "sources": len(rows),
        "candidate_sources": sum(row["candidate_files"] == "yes" for row in rows),
        "no_caption_script": [
            r["dataset"] for r in rows if r["description_rows"] and not r["caption_script_evidence"]
        ],
        "avt_upstream_rows": counts["avt"]["upstream"],
    }
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
