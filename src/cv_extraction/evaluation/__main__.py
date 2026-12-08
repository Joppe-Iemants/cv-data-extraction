"""Command-line entry point: python -m cv_extraction.evaluation."""

import argparse
import json

from ..paths import PATHS, PROJECT_ROOT
from .inputs import read_json
from .mathematical.runner import evaluate_run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-ids", nargs="+")
    selection.add_argument("--all-archived", action="store_true", help="Evaluate all archived runs in the manifest.")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    run_ids = args.run_ids
    if args.all_archived:
        run_ids = read_json(PATHS.manifest)["archived_runs"]
        if not run_ids:
            parser.error("The manifest contains no archived runs.")
    for run_id in dict.fromkeys(run_ids):
        summary = evaluate_run(PROJECT_ROOT, run_id, overwrite=args.overwrite)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
