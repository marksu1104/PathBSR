"""Trace one explicitly named query through the current PathBSR pipeline.

Unlike ``case_studies()`` in ``pathbsr.exp`` (which scans the validation split
and auto-selects representative success/failure examples), this script traces
exactly the (head, relation, tail) triple given on the command line, using the
current default configuration. It is meant for verifying or archiving a
specific published example independently of whatever the automatic selection
heuristic currently picks as its Nth case.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/trace_single_query.py \
        --dataset NELL23K \
        --direction tail \
        --head concept_sportsteam_mavericks \
        --relation concept:teamplaysagainstteam \
        --tail concept_sportsteam_new_orleans_hornets \
        --output results/case_studies/case3_mavericks_hornets_trace.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pathbsr import DEFAULT_CONFIG, PathBSR, load_dataset
from pathbsr.exp import ROOT, trace_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset directory name under datasets/.")
    parser.add_argument("--direction", choices=["tail", "head"], default="tail")
    parser.add_argument("--head", required=True, help="Original triple head entity.")
    parser.add_argument("--relation", required=True, help="Original triple relation.")
    parser.add_argument("--tail", required=True, help="Original triple tail entity.")
    parser.add_argument("--output", type=Path, default=None, help="Where to write the JSON trace.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train, valid, test = load_dataset(ROOT / "datasets", args.dataset)
    model = PathBSR(train, valid, test, config=DEFAULT_CONFIG)

    triple = (args.head, args.relation, args.tail)
    membership = {
        "train": triple in train,
        "valid": triple in valid,
        "test": triple in test,
    }

    trace = trace_query(model, args.direction, args.head, args.relation, args.tail)
    trace["source_split_membership"] = membership
    trace["dataset"] = args.dataset
    trace["config"] = "DEFAULT_CONFIG"

    text = json.dumps(trace, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"saved {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
