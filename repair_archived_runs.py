"""Repair saved RawCV schema failures without rerunning extraction."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cv_extraction.schemas import Proficiency, RawCV
from cv_extraction.storage import save_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def repair_cv(data):
    """Normalize observed schema mismatches without guessing facts or ratings."""
    changes = Counter()
    summary = data.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("text"), str):
        data["summary"] = summary["text"]
        changes["unwrapped_summary_text"] += 1

    extra_keys = data.keys() - RawCV.model_fields.keys()
    for key in sorted(extra_keys):
        value = data.pop(key)
        data.setdefault("additional_sections", []).append({
            "heading": key.replace("_", " "),
            "text": json.dumps(value, ensure_ascii=False),
        })
        changes["preserved_extra_section"] += 1

    entries = [data.get("personal_information", {})]
    for field in RawCV.model_fields:
        if isinstance(data.get(field), list):
            entries.extend(item for item in data[field] if isinstance(item, dict))
    for entry in entries:
        pages = entry.get("source_pages")
        if isinstance(pages, list) and 0 in pages:
            entry["source_pages"] = [page for page in pages if page != 0]
            changes["removed_zero_page_reference"] += pages.count(0)
        if "details" in entry and entry["details"] is None:
            entry["details"] = []
            changes["normalized_null_details"] += 1

    for entry in data.get("education", []):
        if isinstance(entry.get("location"), str):
            entry.setdefault("details", []).append(f"Location: {entry.pop('location')}")
            changes["preserved_education_location"] += 1

    for entry in data.get("additional_sections", []):
        text = entry.get("text")
        if isinstance(text, list) and all(isinstance(line, str) for line in text):
            entry["text"] = "\n".join(text)
            changes["joined_section_text"] += 1

    for field in ("skills", "languages"):
        for entry in data.get(field, []):
            rating = entry.get("proficiency")
            if not isinstance(rating, dict):
                continue
            if rating.get("type") == "null":
                rating["type"] = None
                changes["normalized_null_proficiency_type"] += 1
            try:
                Proficiency.model_validate(rating)
            except ValidationError:
                entry.setdefault("details", []).append(
                    "Original proficiency: " + json.dumps(rating, ensure_ascii=False)
                )
                entry["proficiency"] = None
                changes["preserved_invalid_proficiency_as_text"] += 1

    return RawCV.model_validate(data), dict(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate repairs without writing files.")
    args = parser.parse_args()
    manifest = read_json(ROOT / "data" / "manifest.json")
    totals = Counter()
    for run_id, run in manifest["archived_runs"].items():
        folder = ROOT / "data" / run["path"]
        counts = Counter()
        for path in sorted(folder.glob("documents/*/repeat_*/report.json")):
            report = read_json(path)
            if report["status"] != "error":
                continue
            stage = next((stage for stage in report.get("stages", [])
                          if "validation error" in (stage.get("error") or {}).get("message", "").casefold()), None)
            if stage is None:
                continue
            artifacts = path.parent / stage["name"] / "artifacts.json"
            destination = path.parent / "repair"
            result = {"source_stage": stage["name"], "status": "unrepaired"}
            try:
                data = json.loads(read_json(artifacts)["raw_response"])
                repaired, changes = repair_cv(data)
            except (OSError, KeyError, ValueError, TypeError) as error:
                result["reason"] = type(error).__name__
                if isinstance(error, ValidationError):
                    result["validation_errors"] = error.errors(include_url=False, include_context=False,
                                                               include_input=False)
            else:
                result.update(status="repaired", changes=changes)
                if not args.dry_run:
                    save_json(destination / "extraction.json", repaired.model_dump(mode="json"))
            if not args.dry_run:
                save_json(destination / "report.json", result)
            counts[result["status"]] += 1
        totals.update(counts)
        if counts:
            print(f"{run_id}: {counts['repaired']} repaired, {counts['unrepaired']} unrepaired")

    mode = "Dry run" if args.dry_run else "Saved"
    print(f"{mode}: {totals['repaired']} repaired, {totals['unrepaired']} unrepaired")
    return int(bool(totals["unrepaired"]))


if __name__ == "__main__":
    raise SystemExit(main())
