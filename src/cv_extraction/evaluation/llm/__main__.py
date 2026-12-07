"""Judge original or repaired CV extractions directly from archived runs."""

import argparse
from statistics import mean

from ...storage import save_json
from ..inputs import ROOT, ArchivedRun
from .judge import DEFAULT_JUDGE_MODEL, judge_cv

RESULTS_DIR = ROOT / "evaluation" / "llm_results"


def _score_attempt(run_id, cv_id, repetition, pair):
    destination = RESULTS_DIR / run_id / "documents" / cv_id / f"repeat_{repetition:03d}.json"
    scores, explanations, timing = judge_cv(pair.reference, pair.extraction)
    applicable_scores = [score for score in scores.values() if score is not None]
    overall_score = round(mean(applicable_scores), 2) if applicable_scores else None
    save_json(destination, {
        "model": DEFAULT_JUDGE_MODEL,
        "prediction_source": pair.extraction_source,
        "run_id": run_id,
        "document_id": cv_id,
        "repetition": repetition,
        "category_scores": scores,
        "explanations": explanations,
        "overall_score": overall_score,
        "metrics": timing,
    })

    score_label = f"{overall_score}%" if overall_score is not None else "no applicable categories"
    return f"{score_label} ({timing['judge_seconds']:.1f} s)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-ids", nargs="+", required=True)
    args = parser.parse_args()

    selected = 0
    failed = False
    for run_id in dict.fromkeys(args.run_ids):
        archive = ArchivedRun(run_id)
        for cv_id in archive.document_ids:
            for repetition in range(1, archive.repetitions + 1):
                try:
                    pair = archive.load_pair(cv_id, repetition)
                except FileNotFoundError:
                    continue
                except (OSError, KeyError, ValueError) as error:
                    failed = True
                    print(f"{run_id} {cv_id} repeat_{repetition:03d}: {error}", flush=True)
                    continue
                selected += 1
                try:
                    message = _score_attempt(run_id, cv_id, repetition, pair)
                except (OSError, KeyError, ValueError) as error:
                    failed = True
                    message = str(error)
                print(f"{run_id} {cv_id} repeat_{repetition:03d}: {message}", flush=True)

    if not selected and not failed:
        parser.error("No usable archived extractions matched the selection.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
