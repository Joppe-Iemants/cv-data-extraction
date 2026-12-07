"""Plot timing and structured-fact F1 for the archived extraction runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "20261029T215235_8e602a1a": "Native text",
    "20261030T234809_f3750d98": "Vision · combined optimizations",
    "20261031T195225_76b44b09": "Vision · standard SDPA",
    "20261101T205301_7aaa95ea": "Vision · expanded KV (auto)",
    "20261102T093112_9fe8ecbf": "Vision · expanded KV (efficient)",
    "20261102T162158_c9b0de83": "Vision · efficient + last-token logits",
    "20261103T084334_f005e6df": "Layout-aware text",
    "20261107T152825_8c7ed0d7": "Tesseract OCR",
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _archived_runs():
    manifest = _read_json(ROOT / "data" / "manifest.json")
    return manifest["archived_runs"].items()


def _plot(rows, title, xlabel, upper_limit=None):
    _, ax = plt.subplots(figsize=(11, max(3, len(rows) * 0.48 + 1.4)),
                         layout="constrained")
    for index, (label, value, annotation) in enumerate(rows):
        if value is not None:
            ax.barh(index, value, color="#286c8d")
        ax.annotate(annotation, (value or 0, index), xytext=(5, 0),
                    textcoords="offset points", va="center")
    ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel)
    if upper_limit is not None:
        ax.set_xlim(0, upper_limit)
    else:
        largest = max((value for _, value, _ in rows if value is not None), default=1)
        ax.set_xlim(0, largest * 1.30)


def _completed_reports(run):
    folder = ROOT / "data" / run["path"]
    for path in (folder / "documents").glob("*/repeat_*/report.json"):
        report = _read_json(path)
        if report["status"] in {"completed", "success"}:
            yield path.parent.parent.name, report


def _completed_minutes(run):
    durations_by_cv = defaultdict(list)
    for cv_id, report in _completed_reports(run):
        elapsed = report.get("metrics", {}).get("processing_seconds")
        if elapsed is not None:
            durations_by_cv[cv_id].append(elapsed / 60)
    return durations_by_cv


def plot_average_speed():
    """Show mean end-to-end processing time across successful attempts."""
    rows = []
    for run_id, run in _archived_runs():
        durations = [minutes for times in _completed_minutes(run).values() for minutes in times]
        average = mean(durations) if durations else None
        planned = run["outcome"]["planned_attempts"]
        annotation = (f"{average:.2f} min ({len(durations)}/{planned} timed)"
                      if average is not None else "No completed timings")
        rows.append((LABELS.get(run_id, run["title"]), average, annotation))

    _plot(rows, "Average end-to-end extraction time",
          "Minutes per completed attempt (lower is better)")
    plt.show()


def plot_cv_extraction_times():
    """Show one timing dot per CV and archived configuration."""
    runs = list(_archived_runs())
    _, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                         layout="constrained")
    labels = []
    for row, (run_id, run) in enumerate(runs):
        labels.append(LABELS.get(run_id, run["title"]))
        cv_times = {cv_id: mean(times) for cv_id, times in _completed_minutes(run).items()}
        if not cv_times:
            continue
        ax.scatter(list(cv_times.values()), [row] * len(cv_times),
                   color="#286c8d", alpha=0.65, s=28)
        slowest_cv = max(cv_times, key=cv_times.get)
        ax.annotate(slowest_cv, (cv_times[slowest_cv], row), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8)

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(title="Extraction time per CV",
           xlabel="Mean minutes per CV across completed attempts (log scale)",
           xscale="log")
    ax.margins(x=0.10)
    ax.grid(axis="x", alpha=0.25)
    plt.show()


def pipeline_stage_timing_table():
    """Return mean stage durations across completed attempts with timing data."""
    import pandas as pd

    stage_labels = {
        "pdf_text": "Extract PDF text",
        "pdf_layout": "Extract PDF layout",
        "layout_reading_order": "Order layout blocks",
        "render_pdf": "Render pages",
        "tesseract_ocr": "OCR pages",
        "join_page_text": "Join page text",
        "llm_structuring": "LLM structuring",
        "vlm_structuring": "VLM structuring",
    }
    rows = []
    for run_id, run in _archived_runs():
        stage_times = defaultdict(list)
        timed_attempts = 0
        for _, report in _completed_reports(run):
            stages = report.get("stages", [])
            durations = [stage.get("metrics", {}).get("duration_seconds") for stage in stages]
            if not durations or any(duration is None for duration in durations):
                continue
            timed_attempts += 1
            for number, (stage, duration) in enumerate(zip(stages, durations), start=1):
                stage_times[number, stage["method"]].append(duration)

        row = {"Configuration": LABELS.get(run_id, run["title"]),
               "Timed attempts": timed_attempts}
        for (number, method), times in stage_times.items():
            seconds = mean(times)
            label = stage_labels.get(method, method.replace("_", " "))
            duration = f"{seconds * 1000:.3g} ms" if seconds < 1 else f"{seconds:,.2f} s"
            row[f"Stage {number}"] = f"{label} ({duration})"
        rows.append(row)

    return pd.DataFrame(rows).fillna("—")


def plot_average_accuracy():
    """Show pooled structured-fact F1 with scored-attempt coverage."""
    rows = []
    for run_id, run in _archived_runs():
        path = ROOT / "evaluation" / "results" / run_id / "summary.json"
        value = None
        annotation = "Evaluation missing"
        if path.is_file():
            summary = _read_json(path)
            f1 = summary["overall"]["f1"]
            if f1 is None:
                annotation = "No scorable facts"
            else:
                value = 100 * f1
                annotation = (f"{value:.1f}% ({summary['evaluated_attempts']}/"
                              f"{summary['attempt_count']} scored)")
        rows.append((LABELS.get(run_id, run["title"]), value, annotation))

    _plot(rows, "Structured-fact F1 by method and configuration",
          "Pooled F1 (%) across evaluated attempts (higher is better)", upper_limit=122)
    plt.gca().set_xticks(range(0, 101, 20))
    plt.show()


def plot_cv_accuracy():
    """Show one pooled structured-fact F1 score per CV and configuration."""
    runs = list(_archived_runs())
    _, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                         layout="constrained")
    labels = []
    for row, (run_id, run) in enumerate(runs):
        label = LABELS.get(run_id, run["title"])
        reports = ROOT / "evaluation" / "results" / run_id / "documents"
        counts_by_cv = defaultdict(Counter)
        for path in sorted(reports.glob("*/repeat_*.json")):
            report = _read_json(path)
            if report["status"] == "evaluated":
                overall = report["overall"]
                counts_by_cv[path.parent.name].update(
                    {key: overall[key] for key in ("correct", "expected_facts", "predicted_facts")}
                )

        scores = {}
        for cv_id, counts in counts_by_cv.items():
            total_facts = counts["expected_facts"] + counts["predicted_facts"]
            if total_facts:
                scores[cv_id] = 200 * counts["correct"] / total_facts
        labels.append(f"{label} ({len(scores)} CVs)")
        if not scores:
            ax.annotate("No scored CVs", (2, row), va="center")
            continue
        ax.scatter(list(scores.values()), [row] * len(scores),
                   color="#286c8d", alpha=0.65, s=28)
        lowest_cv = min(scores, key=scores.get)
        ax.annotate(lowest_cv, (scores[lowest_cv], row), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8)

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(title="Extraction accuracy per CV",
           xlabel="Structured-fact F1 (%) pooled across evaluated attempts",
           xlim=(-2, 102))
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="x", alpha=0.25)
    plt.show()


def plot_execution_outcomes():
    """Show the count of each attempt outcome for every archived run."""
    runs = list(_archived_runs())
    labels = [LABELS.get(run_id, run["title"]) for run_id, run in runs]
    positions = range(len(runs))
    outcomes = (
        ("completed", "Completed", "#286c8d", "white"),
        ("error", "Error", "#ae4545", "white"),
        ("empty_text", "Empty text", "#e7b45a", "#222222"),
        ("incomplete", "Incomplete", "#997ab9", "#222222"),
        ("not_started", "Not started", "#cbd2d9", "#222222"),
    )

    fig, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                           layout="constrained")
    offsets = [0] * len(runs)
    for key, label, color, text_color in outcomes:
        counts = [run["outcome"][key] for _, run in runs]
        bars = ax.barh(positions, counts, left=offsets, color=color, label=label)
        ax.bar_label(bars, labels=[str(count) if count >= 5 else "" for count in counts],
                     label_type="center", color=text_color)
        offsets = [offset + count for offset, count in zip(offsets, counts)]

    for position, ((_, run), total) in enumerate(zip(runs, offsets)):
        incomplete = run["outcome"]["incomplete"]
        annotation = f"{total} total"
        if 0 < incomplete < 5:
            annotation += f" ({incomplete} incomplete)"
        ax.annotate(annotation, (total, position), xytext=(5, 0),
                    textcoords="offset points", va="center")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(title="Execution outcomes by method and configuration",
           xlabel="Planned extraction attempts")
    ax.set_xlim(0, max(offsets, default=1) * 1.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False)
    plt.show()


ERROR_TYPES = (
    ("Schema validation", "#286c8d"),
    ("Generation length limit", "#b25235"),
    ("Timeout", "#9467a8"),
    ("Ollama HTTP 500", "#8d6320"),
    ("Out of memory", "#b04363"),
    ("Invalid JSON", "#2d7968"),
    ("Other or unrecorded", "#5e6773"),
)


def _error_type(error):
    kind = error.get("type", "").casefold()
    message = str(error.get("message", "")).casefold()
    if kind == "outofmemoryerror" or "out of memory" in message:
        return "Out of memory"
    if kind == "timeouterror" or "timed out" in message:
        return "Timeout"
    if "ollama returned http 500" in message:
        return "Ollama HTTP 500"
    if "generation did not finish normally: length" in message:
        return "Generation length limit"
    if kind == "validationerror" or "validation error" in message:
        return "Schema validation"
    if kind == "jsondecodeerror" or "unterminated string" in message:
        return "Invalid JSON"
    return "Other or unrecorded"


def plot_execution_errors():
    """Count one error cause per failed extraction attempt."""
    labels, counts_by_run = [], []
    for run_id, run in _archived_runs():
        labels.append(LABELS.get(run_id, run["title"]))
        folder = ROOT / "data" / run["path"]
        counts = Counter()
        for path in (folder / "documents").glob("*/repeat_*/report.json"):
            report = _read_json(path)
            if report["status"] == "error":
                error = next((stage["error"] for stage in report.get("stages", [])
                              if stage.get("error")), {})
                counts[_error_type(error)] += 1
        counts_by_run.append(counts)

    positions = range(len(labels))
    _, ax = plt.subplots(figsize=(11, max(3, len(labels) * 0.48 + 1.8)),
                         layout="constrained")
    offsets = [0] * len(labels)
    for label, color in ERROR_TYPES:
        counts = [run[label] for run in counts_by_run]
        if not any(counts):
            continue
        bars = ax.barh(positions, counts, left=offsets, color=color, label=label)
        ax.bar_label(bars, labels=[str(count) if count >= 4 else "" for count in counts],
                     label_type="center", color="white")
        offsets = [offset + count for offset, count in zip(offsets, counts)]

    for position, (counts, total) in enumerate(zip(counts_by_run, offsets)):
        small_counts = [f"{count} {label}" for label, count in counts.items() if count < 4]
        annotation = f"{total} total"
        if small_counts:
            annotation += f" ({', '.join(small_counts)})"
        ax.annotate(annotation, (total, position), xytext=(5, 0),
                    textcoords="offset points", va="center")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(title="Execution errors by method and configuration",
           xlabel="Failed extraction attempts")
    ax.set_xlim(0, max(1, max(offsets, default=0)) * 1.40)
    if any(offsets):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    plt.show()
