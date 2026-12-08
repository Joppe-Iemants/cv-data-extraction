"""Load matching reference and extraction JSON from an archived run."""

import json
from dataclasses import dataclass
from pathlib import Path

from ..extraction.registry import STAGE_METHODS
from ..paths import PROJECT_ROOT, ProjectPaths, attempt_path
from ..schemas import RawCV


@dataclass(frozen=True)
class CVPair:
    reference: dict
    extraction: dict
    extraction_source: str


def load_cv_pair(run_id: str, cv_id: str, repetition: int, *, root: Path = PROJECT_ROOT) -> CVPair:
    """Load one CV pair. For a batch, reuse an ArchivedRun instance."""
    archive = ArchivedRun(run_id, root=root)
    return archive.load_pair(cv_id, repetition)


class ArchivedRun:
    """Read the manifest and configuration once for all attempts in a run."""

    def __init__(self, run_id: str, *, root: Path = PROJECT_ROOT):
        paths = ProjectPaths(root)
        self._data_dir = paths.data.resolve()
        manifest = read_json(paths.manifest)
        archive = manifest["archived_runs"].get(run_id)
        if archive is None:
            raise ValueError(f"Unknown archived run: {run_id}")

        self.directory = (self._data_dir / archive["path"]).resolve()
        if not self.directory.is_relative_to(self._data_dir):
            raise ValueError("Archived run path must stay within the data directory.")

        config = read_json(self.directory / "config.json")
        self._references = manifest["references"]
        self.document_ids = tuple(document["id"] for document in config["inputs"])
        self.repetitions = config["repetitions"]
        self._structuring_stage = _find_structuring_stage(config["stages"])

    def load_pair(self, cv_id: str, repetition: int) -> CVPair:
        """Load the selected extraction and its reference."""
        cv_id = cv_id.strip().upper()
        if cv_id not in self.document_ids:
            raise ValueError(f"{cv_id} was not planned for this archived run.")
        if not 1 <= repetition <= self.repetitions:
            raise ValueError(f"Choose a repetition from 1 to {self.repetitions}.")

        attempt_dir = attempt_path(self.directory, cv_id, repetition)
        extraction_path, extraction_source = self._find_extraction(attempt_dir)
        reference_path = self._find_reference(cv_id)

        reference = _load_validated_cv(reference_path)
        extraction = _load_validated_cv(extraction_path)
        return CVPair(
            reference=reference,
            extraction=extraction,
            extraction_source=extraction_source,
        )

    def _find_reference(self, cv_id: str) -> Path:
        reference = self._references[cv_id]
        reference_path = (self._data_dir / reference["path"]).resolve()
        if not reference_path.is_relative_to(self._data_dir):
            raise ValueError("Reference path must stay within the data directory.")
        return reference_path

    def _find_extraction(self, attempt_dir: Path) -> tuple[Path, str]:
        report_path = attempt_dir / "report.json"
        if self._structuring_stage and report_path.is_file():
            status = read_json(report_path)["status"]

            if status in {"completed", "success"}:
                original_path = attempt_dir / self._structuring_stage / "extraction.json"
                if original_path.is_file():
                    return original_path, "original"

            if status == "error":
                repaired_path = self._find_repair(attempt_dir)
                if repaired_path is not None:
                    return repaired_path, "repair"

        raise FileNotFoundError(
            f"No usable extraction for {attempt_dir.parent.name}/{attempt_dir.name}."
        )

    def _find_repair(self, attempt_dir: Path) -> Path | None:
        repair_dir = attempt_dir / "repair"
        report_path = repair_dir / "report.json"
        extraction_path = repair_dir / "extraction.json"
        if not report_path.is_file() or not extraction_path.is_file():
            return None

        report = read_json(report_path)
        if report.get("status") != "repaired":
            return None
        if report.get("source_stage") != self._structuring_stage:
            return None
        return extraction_path


def _find_structuring_stage(stages: list[dict]) -> str | None:
    for stage in reversed(stages):
        method = STAGE_METHODS.get(stage["method"], {})
        if method.get("output_kind") == "cv":
            return stage["name"]
    return None


def _load_validated_cv(path: Path) -> dict:
    cv_data = read_json(path)
    RawCV.model_validate(cv_data)
    return cv_data


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))
