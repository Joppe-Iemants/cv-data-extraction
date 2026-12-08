"""Load saved runs and references, evaluate attempts and save reports."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from pydantic import ValidationError

from ...paths import ProjectPaths, attempt_path
from ...schemas import RawCV
from ...storage import save_json
from ..categories import CATEGORIES
from .scoring import COUNTS, evaluate, metrics
from ...extraction.registry import STAGE_METHODS

VERSION = "1.5"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_run(root, manifest, run_id):
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Run IDs must be folder names.")
    paths = ProjectPaths(root)
    active = paths.extraction_results / run_id
    selected = manifest.get("archived_runs", {}).get(run_id, {})
    saved = paths.data / selected["path"] if "path" in selected else paths.archived_runs / run_id
    if not saved.resolve().is_relative_to(paths.data.resolve()):
        raise ValueError("Archived-run paths must stay within data.")
    candidates = [path for path in (active, saved) if (path / "config.json").is_file()]
    if not candidates:
        raise FileNotFoundError(f"Run not found: {run_id}")
    return saved if selected and saved in candidates else candidates[0]


def repaired_prediction(attempt, attempt_report, stage_name):
    if attempt_report.get("status") != "error" or stage_name is None:
        return None
    if not any(stage["name"] == stage_name and "validation error" in
               (stage.get("error") or {}).get("message", "").casefold()
               for stage in attempt_report.get("stages", [])):
        return None
    folder = attempt / "repair"
    report_path = folder / "report.json"
    prediction_path = folder / "extraction.json"
    if not report_path.is_file() or not prediction_path.is_file():
        return None
    repair = read_json(report_path)
    if repair.get("status") == "repaired" and repair.get("source_stage") == stage_name:
        return prediction_path
    return None


def evaluate_run(root, run_id, overwrite=False):
    paths = ProjectPaths(root)
    manifest = read_json(paths.manifest)
    run_dir = resolve_run(root, manifest, run_id)
    config_path = run_dir / "config.json"
    config = read_json(config_path)
    destination = paths.mathematical_results / run_id
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} already exists. Use --overwrite to replace it.")
    reports, references = [], {}
    catalog = manifest.get("references", {})
    stage_name = next((stage["name"] for stage in reversed(config["stages"])
                       if STAGE_METHODS.get(stage["method"], {}).get("output_kind") == "cv"), None)
    for document in config["inputs"]:
        cv_id = document["id"]
        entry = catalog.get(cv_id)
        ref_path = paths.data / (entry or {}).get("path", f"references/{cv_id}.json")
        reference, reference_error = None, None
        if not entry or not ref_path.exists():
            reference_error = "missing_reference"
        else:
            try:
                reference = RawCV.model_validate(read_json(ref_path))
            except (ValidationError, ValueError) as error:
                reference_error = "invalid_reference"
                references[cv_id] = {"error": str(error)}
        if ref_path.exists():
            references.setdefault(cv_id, {})["path"] = str(ref_path.relative_to(root))
        for repetition in range(1, config["repetitions"] + 1):
            attempt = attempt_path(run_dir, cv_id, repetition)
            report = {"document_id": cv_id, "repetition": repetition, "overall": None}
            attempt_report = read_json(attempt / "report.json") if (attempt / "report.json").exists() else {}
            repair_path = repaired_prediction(attempt, attempt_report, stage_name)
            prediction_path = repair_path or (attempt / stage_name / "extraction.json" if stage_name else None)
            report["extraction_status"] = attempt_report.get("status", "incomplete")
            if repair_path is None and report["extraction_status"] not in {"completed", "success"}:
                report["status"] = "extraction_failed" if attempt_report else "incomplete_attempt"
            elif prediction_path is None:
                report["status"] = "no_structuring_stage"
            elif not prediction_path.exists():
                report["status"] = "missing_output"
            else:
                report["prediction_source"] = "repair" if repair_path else "original"
                report["prediction_path"] = prediction_path.relative_to(root).as_posix()
                try:
                    raw = read_json(prediction_path)
                    report["json_valid"] = True
                    prediction = RawCV.model_validate(raw)
                    report["schema_valid"] = True
                    if reference_error:
                        report["status"] = reference_error
                    else:
                        report.update(evaluate(reference, prediction))
                        report["status"] = "evaluated"
                except json.JSONDecodeError as error:
                    report.update(status="invalid_json", json_valid=False, error=str(error))
                except ValidationError as error:
                    report.update(status="invalid_schema", schema_valid=False, error=str(error))
            reports.append(report)
    totals = Counter()
    category_totals = {category: Counter() for category in CATEGORIES}
    for report in reports:
        if report["status"] == "evaluated":
            totals.update({key: report["overall"][key] for key in COUNTS})
            for category in CATEGORIES:
                category_totals[category].update({key: report["categories"][category][key] for key in COUNTS})
    settings = {"source_run_id": run_id, "source_path": str(run_dir.relative_to(root)),
                "evaluator_version": VERSION,
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "references": references, "run_description": manifest.get("archived_runs", {}).get(run_id)}
    summary = {"run_id": run_id, "attempt_count": len(reports),
               "status_counts": dict(Counter(report["status"] for report in reports)),
               "evaluated_attempts": sum(report["status"] == "evaluated" for report in reports),
               "repaired_evaluated_attempts": sum(
                   report["status"] == "evaluated" and report.get("prediction_source") == "repair"
                   for report in reports
               ),
               "scope": "structured_facts_only; free text requires manual review",
               "overall": metrics(totals), "categories": {k: metrics(v) for k, v in category_totals.items()}}
    save_json(destination / "config.json", settings)
    for report in reports:
        report_path = attempt_path(destination, report["document_id"], report["repetition"]).with_suffix(".json")
        save_json(report_path, report)
    save_json(destination / "summary.json", summary)
    return summary
