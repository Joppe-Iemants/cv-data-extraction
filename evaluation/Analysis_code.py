"""Plot timing and structured-fact F1 for the archived extraction runs."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator


# Allow notebook imports without setting PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_extraction.paths import PATHS, attempt_path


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
    manifest = _read_json(PATHS.manifest)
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


def _has_successful_repair(attempt):
    repair = attempt / "repair"
    report = repair / "report.json"
    return (report.is_file() and (repair / "extraction.json").is_file()
            and _read_json(report).get("status") == "repaired")


def _usable_extraction_reports(run):
    folder = PATHS.data / run["path"]
    for path in (folder / "documents").glob("*/repeat_*/report.json"):
        report = _read_json(path)
        if report["status"] in {"completed", "success"}:
            yield path.parent.parent.name, report
        elif report["status"] == "error" and _has_successful_repair(path.parent):
            yield path.parent.parent.name, report


def _extraction_minutes(run):
    durations_by_cv = defaultdict(list)
    for cv_id, report in _usable_extraction_reports(run):
        elapsed = report.get("metrics", {}).get("processing_seconds")
        if elapsed is not None:
            durations_by_cv[cv_id].append(elapsed / 60)
    return durations_by_cv


def plot_average_speed():
    """Show mean end-to-end processing time across attempts with original or repaired output."""
    rows = []
    for run_id, run in _archived_runs():
        durations = [minutes for times in _extraction_minutes(run).values() for minutes in times]
        average = mean(durations) if durations else None
        planned = run["outcome"]["planned_attempts"]
        annotation = (f"{average:.2f} min ({len(durations)}/{planned} timed)"
                      if average is not None else "No usable extraction timings")
        rows.append((LABELS.get(run_id, run["title"]), average, annotation))

    _plot(rows, "Average end-to-end extraction time",
          "Minutes per attempt with original or repaired output")
    plt.show()


CV_CATEGORY_COLORS = {
    "text-based": "#286c8d",
    "complex-layout": "#d47722",
    "handwritten-scan": "#8856a7",
    "image-based": "#b04363",
    "searchable-scan": "#23836d",
}


def _scatter_cv_categories(ax, row, values, categories, legend_handles):
    by_category = defaultdict(list)
    for cv_id, value in values.items():
        by_category[categories.get(cv_id, "uncategorized")].append(value)
    for category, points in by_category.items():
        dots = ax.scatter(points, [row] * len(points),
                          color=CV_CATEGORY_COLORS.get(category, "#6b7280"),
                          alpha=0.75, s=32)
        legend_handles.setdefault(category, dots)


def _add_cv_category_legend(ax, legend_handles):
    if legend_handles:
        order = [*CV_CATEGORY_COLORS, *(key for key in legend_handles if key not in CV_CATEGORY_COLORS)]
        shown = [key for key in order if key in legend_handles]
        ax.legend([legend_handles[key] for key in shown],
                  [key.replace("-", " ").capitalize() for key in shown],
                  loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False)


def plot_cv_extraction_times():
    """Show one timing dot per CV and archived configuration."""
    manifest = _read_json(PATHS.manifest)
    runs = list(manifest["archived_runs"].items())
    categories = {document["id"]: document["category"] for document in manifest["documents"]}
    legend_handles = {}
    _, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                         layout="constrained")
    labels = []
    for row, (run_id, run) in enumerate(runs):
        labels.append(LABELS.get(run_id, run["title"]))
        cv_times = {cv_id: mean(times) for cv_id, times in _extraction_minutes(run).items()}
        if not cv_times:
            continue
        _scatter_cv_categories(ax, row, cv_times, categories, legend_handles)
        slowest_cv = max(cv_times, key=cv_times.get)
        ax.annotate(slowest_cv, (cv_times[slowest_cv], row), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8)

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(title="Extraction time per CV",
           xlabel="Mean extraction minutes per CV, including repaired outputs (log scale)",
           xscale="log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.margins(x=0.10)
    ax.grid(axis="x", alpha=0.25)
    _add_cv_category_legend(ax, legend_handles)
    plt.show()


def pipeline_stage_timing_table():
    """Return mean stage durations across original and repaired outputs with timing data."""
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
        for _, report in _usable_extraction_reports(run):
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
        path = PATHS.mathematical_results / run_id / "summary.json"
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


def _cv_accuracy_scores(run_id):
    reports = PATHS.mathematical_results / run_id / "documents"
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
    return scores


def plot_cv_accuracy():
    """Show one pooled structured-fact F1 score per CV and configuration."""
    manifest = _read_json(PATHS.manifest)
    runs = list(manifest["archived_runs"].items())
    categories = {document["id"]: document["category"] for document in manifest["documents"]}
    legend_handles = {}
    _, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                         layout="constrained")
    labels = []
    for row, (run_id, run) in enumerate(runs):
        label = LABELS.get(run_id, run["title"])
        scores = _cv_accuracy_scores(run_id)
        labels.append(f"{label} ({len(scores)} CVs)")
        if not scores:
            ax.annotate("No scored CVs", (2, row), va="center")
            continue
        _scatter_cv_categories(ax, row, scores, categories, legend_handles)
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
    _add_cv_category_legend(ax, legend_handles)
    plt.show()


def _add_cv_category_axis(ax, cv_ids, categories):
    initials = {
        "text-based": "T",
        "complex-layout": "C",
        "handwritten-scan": "H",
        "image-based": "I",
        "searchable-scan": "S",
    }
    category_axis = ax.secondary_xaxis("top")
    category_axis.set_xticks(
        range(len(cv_ids)),
        [initials.get(categories.get(cv_id), "?") for cv_id in cv_ids],
    )
    category_axis.tick_params(length=0, labelsize=8)
    category_axis.set_xlabel(
        "T  Text-based   |   C  Complex layout   |   H  Handwritten scan   |   "
        "I  Image-based   |   S  Searchable scan"
    )


def plot_cv_accuracy_heatmap():
    """Compare pooled structured-fact F1 across CVs and configurations."""
    manifest = _read_json(PATHS.manifest)
    runs = list(manifest["archived_runs"].items())
    scores_by_run = [_cv_accuracy_scores(run_id) for run_id, _ in runs]
    _plot_cv_heatmap(runs, manifest, scores_by_run,
                     title="Extraction accuracy by CV and configuration",
                     colorbar_label="Structured-fact F1 (%)", vmax=100, value_format=".0f")


def _plot_cv_heatmap(runs, manifest, values_by_run, *, title, colorbar_label, vmax, value_format):
    categories = {document["id"]: document["category"] for document in manifest["documents"]}
    cv_ids = sorted({cv_id for _, run in runs for cv_id in run["document_attempts"]})
    values = [[measurements.get(cv_id, float("nan")) for cv_id in cv_ids]
              for measurements in values_by_run]
    fig, ax = plt.subplots(figsize=(max(11, len(cv_ids) * 0.39 + 3), 5.5),
                           layout="constrained")
    colors = plt.get_cmap("viridis").with_extremes(bad="#d9dde2")
    image = ax.imshow(values, cmap=colors, vmin=0, vmax=vmax, aspect="auto",
                      interpolation="nearest")
    for row, measurements in enumerate(values_by_run):
        for column, cv_id in enumerate(cv_ids):
            value = measurements.get(cv_id)
            if value is not None:
                ax.text(column, row, format(value, value_format), ha="center", va="center",
                        fontsize=8, color="white" if image.norm(value) < 0.55 else "black")

    ax.set_xticks(range(len(cv_ids)), cv_ids, rotation=90)
    ax.set_yticks(range(len(runs)), [LABELS.get(run_id, run["title"]) for run_id, run in runs])
    ax.set(title=title, xlabel="CV")
    _add_cv_category_axis(ax, cv_ids, categories)
    fig.colorbar(image, ax=ax, label=colorbar_label)
    plt.show()


def load_gpu_memory_runs():
    """Load per-attempt peak allocations during VLM generation, in GiB."""
    memory_runs = []
    for run_id, run in _archived_runs():
        directory = PATHS.data / run["path"]
        config = _read_json(directory / "config.json")
        attempts = defaultdict(list)
        for stage in config["stages"]:
            if stage["method"] != "vlm_structuring":
                continue
            pattern = f"documents/*/repeat_*/{stage['name']}/artifacts.json"
            for path in sorted(directory.glob(pattern)):
                metrics = _read_json(path).get("metrics") or {}
                peak = metrics.get("generation_peak_gpu_allocated_bytes")
                if peak is not None:
                    attempts[path.parent.parent].append(peak)
        allocations = defaultdict(list)
        for attempt, peaks in attempts.items():
            allocations[attempt.parent.name].append(max(peaks) / 1024**3)
        memory_runs.append((run_id, run, allocations))
    return memory_runs


def plot_average_gpu_memory(memory_runs):
    """Show mean peak allocated GPU memory across measured attempts."""
    rows = []
    for run_id, run, allocations in memory_runs:
        peaks = [peak for attempts in allocations.values() for peak in attempts]
        value = mean(peaks) if peaks else None
        planned = run["outcome"]["planned_attempts"]
        annotation = (f"{value:.2f} GiB ({len(peaks)}/{planned} measured)"
                      if value is not None else "No GPU measurement")
        rows.append((LABELS.get(run_id, run["title"]), value, annotation))

    _plot(rows, "GPU memory allocation by method and configuration",
          "Mean peak allocation during generation (GiB)")
    plt.show()


def plot_cv_gpu_memory(memory_runs):
    """Show the mean peak GPU allocation of each CV and configuration."""
    manifest = _read_json(PATHS.manifest)
    categories = {document["id"]: document["category"] for document in manifest["documents"]}
    legend_handles = {}
    _, ax = plt.subplots(figsize=(11, max(3, len(memory_runs) * 0.48 + 1.4)),
                         layout="constrained")
    labels = []
    for row, (run_id, run, allocations) in enumerate(memory_runs):
        values = {cv_id: mean(peaks) for cv_id, peaks in allocations.items()}
        labels.append(f"{LABELS.get(run_id, run['title'])} ({len(values)} CVs)")
        if not values:
            ax.annotate("No GPU measurement", (0.02, row), xycoords=ax.get_yaxis_transform(), va="center")
            continue
        _scatter_cv_categories(ax, row, values, categories, legend_handles)
        highest_cv = max(values, key=values.get)
        ax.annotate(highest_cv, (values[highest_cv], row), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8)

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(title="GPU memory allocation per CV",
           xlabel="Mean peak allocation across measured attempts (GiB)", xlim=(0, None))
    ax.grid(axis="x", alpha=0.25)
    _add_cv_category_legend(ax, legend_handles)
    plt.show()


def plot_cv_gpu_memory_heatmap(memory_runs):
    """Compare mean peak GPU allocation across CVs and configurations."""
    manifest = _read_json(PATHS.manifest)
    runs = [(run_id, run) for run_id, run, _ in memory_runs]
    values_by_run = [{cv_id: mean(peaks) for cv_id, peaks in allocations.items()}
                     for _, _, allocations in memory_runs]
    max_value = max((value for values in values_by_run for value in values.values()), default=1)
    _plot_cv_heatmap(runs, manifest, values_by_run,
                     title="GPU memory allocation by CV and configuration",
                     colorbar_label="Mean peak allocation (GiB)", vmax=max_value, value_format=".2f")


EXECUTION_OUTCOMES = (
    ("completed", "Completed", "#286c8d", "white"),
    ("error", "Error", "#ae4545", "white"),
    ("empty_text", "Empty text", "#e7b45a", "#222222"),
    ("incomplete", "Incomplete", "#997ab9", "#222222"),
    ("not_started", "Not started", "#cbd2d9", "#222222"),
)


def plot_execution_outcomes():
    """Show the count of each attempt outcome for every archived run."""
    runs = list(_archived_runs())
    labels = [LABELS.get(run_id, run["title"]) for run_id, run in runs]
    positions = range(len(runs))


    fig, ax = plt.subplots(figsize=(11, max(3, len(runs) * 0.48 + 1.4)),
                           layout="constrained")
    offsets = [0] * len(runs)
    for key, label, color, text_color in EXECUTION_OUTCOMES:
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


def plot_cv_execution_outcomes():
    """Show the outcome mix for each planned CV in each archived run."""
    manifest = _read_json(PATHS.manifest)
    runs = list(manifest["archived_runs"].items())
    categories = {document["id"]: document["category"] for document in manifest["documents"]}
    cv_ids = sorted({cv_id for _, run in runs for cv_id in run["document_attempts"]})
    _, ax = plt.subplots(figsize=(max(11, len(cv_ids) * 0.34 + 3), 5.2),
                         layout="constrained")
    cells = []
    for row, (_, run) in enumerate(runs):
        for column, cv_id in enumerate(cv_ids):
            counts = run["document_attempts"].get(cv_id, {})
            total = sum(counts.values())
            if total:
                cells.append((row, column, counts, total))

    offsets = [column - 0.43 for _, column, _, _ in cells]
    rows = [row for row, _, _, _ in cells]
    for key, label, color, _ in EXECUTION_OUTCOMES:
        widths = [0.86 * counts.get(key, 0) / total for _, _, counts, total in cells]
        ax.barh(rows, widths, height=0.76, left=offsets, color=color, label=label)
        offsets = [left + width for left, width in zip(offsets, widths)]

    _add_cv_category_axis(ax, cv_ids, categories)
    ax.set_xticks(range(len(cv_ids)), cv_ids, rotation=90)
    ax.set_yticks(range(len(runs)), [LABELS.get(run_id, run["title"]) for run_id, run in runs])
    ax.set(xlim=(-0.5, max(0.5, len(cv_ids) - 0.5)), xlabel="CV",
           title="Execution outcomes per CV and configuration")
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.legend(handles=ax.containers, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=False)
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


def _execution_errors_by_cv(run, *, include_repairs=False):
    folder = PATHS.data / run["path"]
    counts_by_cv = defaultdict(Counter)
    for path in (folder / "documents").glob("*/repeat_*/report.json"):
        report = _read_json(path)
        if report["status"] == "error":
            error = next((stage["error"] for stage in report.get("stages", [])
                          if stage.get("error")), {})
            label = _error_type(error)
            if include_repairs and label == "Schema validation" and _has_successful_repair(path.parent):
                label = "Repaired"
            counts_by_cv[path.parent.parent.name][label] += 1
    return counts_by_cv


def plot_execution_errors():
    """Count one error cause per failed extraction attempt."""
    labels, counts_by_run = [], []
    for run_id, run in _archived_runs():
        labels.append(LABELS.get(run_id, run["title"]))
        counts = Counter()
        for cv_counts in _execution_errors_by_cv(run).values():
            counts.update(cv_counts)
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


def plot_cv_execution_errors(*, include_repairs=False):
    """Show recorded error types and PDF page counts for each CV and configuration."""
    manifest = _read_json(PATHS.manifest)
    runs = list(manifest["archived_runs"].items())
    pages = {doc["id"]: doc["page_count"] for doc in manifest["documents"]}
    cv_ids = sorted({cv_id for _, run in runs for cv_id in run["document_attempts"]})
    _, ax = plt.subplots(figsize=(max(11, len(cv_ids) * 0.34 + 3), 5.6),
                         layout="constrained")
    cells = []
    for row, (_, run) in enumerate(runs):
        errors = _execution_errors_by_cv(run, include_repairs=include_repairs)
        for column, cv_id in enumerate(cv_ids):
            if cv_id in run["document_attempts"]:
                counts = errors.get(cv_id, Counter()).copy()
                planned = sum(run["document_attempts"][cv_id].values())
                counts["No recorded errors"] = planned - sum(counts.values())
                cells.append((row, column, counts, planned))

    offsets = [column - 0.43 for _, column, _, _ in cells]
    rows = [row for row, _, _, _ in cells]
    for label, color in (*ERROR_TYPES, ("Repaired", "#5a9e33"), ("No recorded errors", "#d9dde2")):
        widths = [0.86 * counts.get(label, 0) / planned
                  for _, _, counts, planned in cells]
        if any(widths):
            ax.barh(rows, widths, height=0.76, left=offsets, color=color, label=label)
        offsets = [left + width for left, width in zip(offsets, widths)]

    for row, column, counts, planned in cells:
        has_color = counts["No recorded errors"] < planned
        ax.text(column, row, str(pages[cv_ids[column]]), ha="center", va="center", fontsize=8,
                fontweight="bold", color="white" if has_color else "#333333",
                path_effects=[path_effects.withStroke(linewidth=2, foreground="#333333")] if has_color else [])
    ax.set_xticks(range(len(cv_ids)), cv_ids, rotation=90)
    ax.set_yticks(range(len(runs)), [LABELS.get(run_id, run["title"]) for run_id, run in runs])
    ax.set(xlim=(-0.5, max(0.5, len(cv_ids) - 0.5)), ylim=(len(runs) - 0.5, -0.5),
           title="Execution errors and repairs per CV" if include_repairs
           else "Execution errors per CV and configuration")
    if ax.containers:
        ax.legend(handles=ax.containers, loc="upper center", bbox_to_anchor=(0.5, -0.30),
                  ncol=4, frameon=False)
    plt.show()


def show_cv_json(run_id, cv_id, repetition=1):
    """Print the complete saved structured extraction for one archived attempt."""
    runs = dict(_archived_runs())
    if run_id not in runs:
        raise ValueError(f"Unknown archived run ID: {run_id}")

    run = runs[run_id]
    cv_id = cv_id.strip().upper()
    if cv_id not in run["document_attempts"]:
        raise ValueError(f"{cv_id} was not planned for run {run_id}.")
    if not 1 <= repetition <= run["repetitions_per_document"]:
        raise ValueError(f"Choose a repetition from 1 to {run['repetitions_per_document']}.")

    folder = PATHS.data / run["path"]
    config = _read_json(folder / "config.json")
    stage = next((stage["name"] for stage in reversed(config["stages"])
                  if stage["method"] in {"llm_structuring", "vlm_structuring"}), None)
    if stage is None:
        print(f"Run {run_id} has no CV structuring stage.")
        return

    attempt = attempt_path(folder, cv_id, repetition)
    output = attempt / stage / "extraction.json"
    if not output.is_file():
        report = attempt / "report.json"
        status = _read_json(report)["status"] if report.is_file() else "no final attempt report"
        print(f"No saved extraction JSON for {cv_id}, repetition {repetition} ({status}).")
        return

    print(output.read_text(encoding="utf-8-sig"))
