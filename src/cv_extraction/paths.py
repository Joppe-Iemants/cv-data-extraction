"""Shared paths for the project layout and its saved attempts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectPaths:
    def __init__(self, root: Path):
        self.data = root / "data"
        self.manifest = self.data / "manifest.json"
        self.splits = self.data / "splits.json"
        self.archived_runs = self.data / "archived_runs"
        self.extraction_results = root / "results"

        evaluation = root / "evaluation"
        self.mathematical_results = evaluation / "results"
        self.llm_results = evaluation / "llm_results"


PATHS = ProjectPaths(PROJECT_ROOT)


def attempt_path(run_dir: Path, cv_id: str, repetition: int) -> Path:
    return run_dir / "documents" / cv_id / f"repeat_{repetition:03d}"
