#!/usr/bin/env python3
"""Audit existing thesis artifacts and derive final comparison tables.

This script is intentionally reporting-only: it reads completed predictions and
metrics, validates their shape/protocol, and optionally writes thesis tables. It
does not build PathBSR, rerun a model, or modify an existing experiment result.

The thesis scope is explicit here:

* five core sparse-KGC datasets are used for main tables and statistics;
* WN18RR is a supplementary comparison only;
* WN18RR is excluded from model selection, ablations, macro averages, and the
  paired-bootstrap report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Missing numpy. Install the project environment with:\n"
        "  python3 -m pip install -r requirements.txt"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathbsr.config import DEFAULT_CONFIG  # noqa: E402


CORE_DATASETS = [
    "FB15K-237-10",
    "FB15K-237-20",
    "FB15K-237-50",
    "NELL23K",
    "WD-singer",
]
SUPPLEMENTARY_DATASETS = ["WN18RR"]
ALL_DATASETS = CORE_DATASETS + SUPPLEMENTARY_DATASETS
BASELINE_MODELS = ["AnyBURL", "ConvE", "HoGRN", "TransE", "TuckER"]
TABLE_MODEL_ORDER = BASELINE_MODELS + ["PathBSR"]
SPLITS = ["valid", "test"]
METRIC_NAMES = ["mrr", "hits@1", "hits@3", "hits@10"]
METRIC_LABELS = {
    "mrr": "MRR",
    "hits@1": "Hits@1",
    "hits@3": "Hits@3",
    "hits@10": "Hits@10",
}
MAIN_PROTOCOL = "bidirectional filtered full-entity average-tie"
BOOTSTRAP_SEED = 42

RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
MAIN_RESULTS = RESULTS / "main_results"
EXTERNAL = ROOT / "external_predictions"
MAIN_PATHBSR_METRICS = RUNS / "pathbsr_best_model_test.csv"
PATHBSR_TEST_DETAIL = RUNS / "pathbsr_test_detail.csv"
EXTERNAL_MANIFEST = EXTERNAL / "prediction_manifest.csv"
ABLATION_METRICS = RESULTS / "ablation" / "pathbsr_validation_ablation_metrics.csv"
DATASET_STATISTICS = RESULTS / "dataset_statistics" / "dataset_statistics.csv"
PROTOCOL_TABLE = RESULTS / "evaluation_protocol" / "pathbsr_protocol_score_tables.csv"


class Audit:
    def __init__(self) -> None:
        self.passes: list[str] = []
        self.warnings: list[str] = []
        self.failures: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        if condition:
            self.passes.append(message)
        else:
            self.failures.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def print_report(self) -> None:
        for message in self.passes:
            print(f"[PASS] {message}")
        for message in self.warnings:
            print(f"[WARN] {message}")
        for message in self.failures:
            print(f"[FAIL] {message}")
        print(
            f"[SUMMARY] pass={len(self.passes)} "
            f"warning={len(self.warnings)} failure={len(self.failures)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit completed PathBSR artifacts and derive thesis tables without rerunning models."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write comparison, bootstrap, and derived-provenance artifacts under results/main_results/.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Paired bootstrap replicates used with --write (default: 10000).",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def expected_query_counts(audit: Audit) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    missing: list[str] = []
    for dataset in ALL_DATASETS:
        for split in SPLITS:
            path = ROOT / "datasets" / dataset / f"{split}.txt"
            if path.is_file():
                counts[(dataset, split)] = 2 * count_nonempty_lines(path)
            else:
                missing.append(f"{dataset}/{split}")
    audit.require(
        not missing,
        "all 12 valid/test dataset splits exist and define expected query counts"
        + (f"; missing={missing}" if missing else ""),
    )
    return counts


def metrics_from_ranks(ranks: np.ndarray) -> dict[str, float | int]:
    return {
        "mrr": float(np.mean(1.0 / ranks)),
        "hits@1": float(np.mean(ranks <= 1)),
        "hits@3": float(np.mean(ranks <= 3)),
        "hits@10": float(np.mean(ranks <= 10)),
        "num_queries": int(len(ranks)),
    }


def read_query_ranks(
    path: Path,
    expected_count: int,
    audit: Audit,
    *,
    expected_model: str | None = None,
    expected_dataset: str | None = None,
    expected_split: str | None = None,
    rank_column: str = "filtered_rank",
) -> np.ndarray | None:
    if not path.is_file():
        audit.failures.append(f"missing query-rank artifact: {path.relative_to(ROOT)}")
        return None

    ranks = np.full(expected_count, np.nan, dtype=np.float64)
    invalid_rows = 0
    duplicate_indices = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                index = int(row["query_index"])
                rank = float(row[rank_column])
            except (KeyError, TypeError, ValueError):
                invalid_rows += 1
                continue
            if not 0 <= index < expected_count or not math.isfinite(rank) or rank < 1:
                invalid_rows += 1
                continue
            if not math.isnan(ranks[index]):
                duplicate_indices += 1
                continue
            expected_direction = "tail" if index % 2 == 0 else "head"
            if row.get("direction") != expected_direction:
                invalid_rows += 1
                continue
            if expected_model is not None and row.get("model") != expected_model:
                invalid_rows += 1
                continue
            if expected_dataset is not None and row.get("dataset") != expected_dataset:
                invalid_rows += 1
                continue
            if expected_split is not None and row.get("split") != expected_split:
                invalid_rows += 1
                continue
            if rank_column == "bsr_rank" and "bsr_rr" in row:
                try:
                    if abs(float(row["bsr_rr"]) - 1.0 / rank) > 1e-12:
                        invalid_rows += 1
                        continue
                except (TypeError, ValueError):
                    invalid_rows += 1
                    continue
            ranks[index] = rank

    missing = int(np.isnan(ranks).sum())
    if invalid_rows or duplicate_indices or missing:
        audit.failures.append(
            f"query ranks invalid: {path.relative_to(ROOT)} "
            f"(expected={expected_count}, invalid={invalid_rows}, "
            f"duplicates={duplicate_indices}, missing={missing})"
        )
        return None
    return ranks


def audit_external_predictions(
    counts: dict[tuple[str, str], int],
    audit: Audit,
) -> tuple[
    dict[tuple[str, str, str], dict[str, float | int]],
    dict[tuple[str, str, str], np.ndarray],
    list[Path],
]:
    if not EXTERNAL_MANIFEST.is_file():
        audit.failures.append(f"missing external manifest: {EXTERNAL_MANIFEST.relative_to(ROOT)}")
        return {}, {}, []

    rows = read_csv(EXTERNAL_MANIFEST)
    expected_keys = {
        (model, dataset, split)
        for model in BASELINE_MODELS
        for dataset in ALL_DATASETS
        for split in SPLITS
    }
    actual_keys = [(row.get("model", ""), row.get("dataset", ""), row.get("split", "")) for row in rows]
    audit.require(
        len(actual_keys) == len(set(actual_keys)) and set(actual_keys) == expected_keys,
        "external manifest has exactly 5 models x 6 datasets x 2 splits",
    )

    metrics: dict[tuple[str, str, str], dict[str, float | int]] = {}
    reciprocal_ranks: dict[tuple[str, str, str], np.ndarray] = {}
    input_paths: list[Path] = [EXTERNAL_MANIFEST]
    manifest_mismatches: list[str] = []
    stale_transe_exports: list[str] = []
    for row in rows:
        key = (row.get("model", ""), row.get("dataset", ""), row.get("split", ""))
        if key not in expected_keys:
            continue
        model, dataset, split = key
        if model == "TransE":
            source_config = row.get("source_config", "")
            corrected_export_markers = ("margin=1.0", "distance=l1", "output=raw")
            if not all(marker in source_config for marker in corrected_export_markers):
                stale_transe_exports.append(f"{dataset}/{split}")
        summary_path = EXTERNAL / row["summary_file"]
        input_paths.append(summary_path)
        ranks = read_query_ranks(
            summary_path,
            counts[key[1], key[2]],
            audit,
            expected_model=model,
            expected_dataset=dataset,
            expected_split=split,
        )
        if ranks is None:
            continue
        summary = metrics_from_ranks(ranks)
        metrics[key] = summary
        reciprocal_ranks[key] = 1.0 / ranks
        manifest_delta = max(
            abs(float(summary[name]) - float(row[name])) for name in METRIC_NAMES
        )
        if int(row["num_queries"]) != len(ranks) or manifest_delta > 5.1e-6:
            manifest_mismatches.append(f"{model}/{dataset}/{split}")
    audit.require(
        set(metrics) == expected_keys,
        "all 60 external query-summary files are complete and correctly indexed",
    )
    audit.require(
        not manifest_mismatches,
        "all 60 external manifest metric rows reproduce from query-level ranks"
        + (f"; mismatches={manifest_mismatches}" if manifest_mismatches else ""),
    )
    stale_core = [
        item for item in stale_transe_exports
        if item.split("/", maxsplit=1)[0] in CORE_DATASETS
    ]
    stale_supplementary = [
        item for item in stale_transe_exports
        if item.split("/", maxsplit=1)[0] in SUPPLEMENTARY_DATASETS
    ]
    audit.require(
        not stale_core,
        "all core TransE ranks use the corrected official L1 exporter"
        + (f"; stale={stale_core}" if stale_core else ""),
    )
    if stale_supplementary:
        audit.warn(
            "supplementary TransE ranks still use the legacy exporter; "
            f"refresh before query-level WN18RR analysis: {stale_supplementary}"
        )
    return metrics, reciprocal_ranks, input_paths


def audit_pathbsr_results(
    counts: dict[tuple[str, str], int],
    audit: Audit,
) -> tuple[dict[str, dict[str, str]], dict[str, np.ndarray]]:
    if not MAIN_PATHBSR_METRICS.is_file():
        audit.failures.append(f"missing PathBSR final metrics: {MAIN_PATHBSR_METRICS.relative_to(ROOT)}")
        return {}, {}
    main_rows = read_csv(MAIN_PATHBSR_METRICS)
    main = {row.get("dataset", ""): row for row in main_rows}
    audit.require(
        len(main_rows) == len(main) and set(main) == set(ALL_DATASETS),
        "PathBSR final test metrics contain five core datasets plus supplementary WN18RR",
    )
    invalid_main_rows: list[str] = []
    for dataset, row in main.items():
        expected = counts.get((dataset, "test"))
        if not (
            row.get("split") == "test"
            and row.get("evaluation_variant") == "official"
            and expected is not None
            and int(row["num_queries"]) == expected
        ):
            invalid_main_rows.append(dataset)
    audit.require(
        not invalid_main_rows,
        "all PathBSR final rows use complete official test splits"
        + (f"; invalid={invalid_main_rows}" if invalid_main_rows else ""),
    )

    detail: dict[str, np.ndarray] = {}
    if not PATHBSR_TEST_DETAIL.is_file():
        audit.failures.append(f"missing PathBSR query detail: {PATHBSR_TEST_DETAIL.relative_to(ROOT)}")
        return main, detail

    grouped_rows: dict[str, list[dict[str, str]]] = {dataset: [] for dataset in ALL_DATASETS}
    with PATHBSR_TEST_DETAIL.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            dataset = row.get("dataset", "")
            if dataset in grouped_rows:
                grouped_rows[dataset].append(row)
            else:
                audit.failures.append(f"unexpected dataset in PathBSR test detail: {dataset!r}")

    incomplete_detail: list[str] = []
    core_deltas: dict[str, float] = {}
    for dataset in ALL_DATASETS:
        expected = counts[dataset, "test"]
        ranks = np.full(expected, np.nan, dtype=np.float64)
        invalid = 0
        duplicates = 0
        for row in grouped_rows[dataset]:
            try:
                index = int(row["query_index"])
                rank = float(row["bsr_rank"])
                rr = float(row["bsr_rr"])
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
            if (
                not 0 <= index < expected
                or not math.isfinite(rank)
                or rank < 1
                or abs(rr - 1.0 / rank) > 1e-12
                or row.get("split") != "test"
                or row.get("direction") != ("tail" if index % 2 == 0 else "head")
            ):
                invalid += 1
                continue
            if not math.isnan(ranks[index]):
                duplicates += 1
                continue
            ranks[index] = rank
        missing = int(np.isnan(ranks).sum())
        if invalid or duplicates or missing or dataset not in main:
            incomplete_detail.append(
                f"{dataset}(invalid={invalid},duplicates={duplicates},missing={missing})"
            )
            continue
        detail[dataset] = 1.0 / ranks
        delta = float(np.mean(detail[dataset])) - float(main[dataset]["mrr"])
        if dataset in CORE_DATASETS:
            core_deltas[dataset] = delta
        elif abs(delta) > 1e-6:
            audit.warn(
                f"supplementary WN18RR main/detail MRR differ by {delta:+.8f}; "
                "the generated appendix table intentionally uses the final-metrics CSV, "
                "and the detail file must be refreshed before any WN18RR query-level statistics"
            )
    audit.require(
        not incomplete_detail,
        "PathBSR query-level test detail is complete for all six datasets"
        + (f"; incomplete={incomplete_detail}" if incomplete_detail else ""),
    )
    max_core_delta = max((abs(delta) for delta in core_deltas.values()), default=math.inf)
    audit.require(
        set(core_deltas) == set(CORE_DATASETS) and max_core_delta <= 1e-6,
        f"PathBSR main/detail MRR agree across the five core datasets (max delta={max_core_delta:.3g})",
    )
    return main, detail


def audit_scope_files(audit: Audit, pathbsr_main: dict[str, dict[str, str]]) -> None:
    if ABLATION_METRICS.is_file():
        rows = read_csv(ABLATION_METRICS)
        variants = {row["variant"] for row in rows}
        keys = {(row["variant"], row["dataset"]) for row in rows}
        expected = {(variant, dataset) for variant in variants for dataset in CORE_DATASETS}
        audit.require(
            keys == expected and not any(row["dataset"] in SUPPLEMENTARY_DATASETS for row in rows),
            "validation ablations cover exactly the five core datasets (WN18RR excluded)",
        )
    else:
        audit.failures.append(f"missing ablation metrics: {ABLATION_METRICS.relative_to(ROOT)}")

    if DATASET_STATISTICS.is_file():
        datasets = {row["Dataset"] for row in read_csv(DATASET_STATISTICS)}
        audit.require(
            datasets == set(CORE_DATASETS),
            "thesis dataset-statistics table covers exactly the five core datasets",
        )
    else:
        audit.failures.append(f"missing dataset statistics: {DATASET_STATISTICS.relative_to(ROOT)}")

    if PROTOCOL_TABLE.is_file() and pathbsr_main:
        rows = [
            row
            for row in read_csv(PROTOCOL_TABLE)
            if row.get("protocol_id") == "primary_bidirectional_average_tie"
        ]
        matches = len(rows) == len(ALL_DATASETS)
        for row in rows:
            source = pathbsr_main.get(row["dataset"])
            if source is None:
                matches = False
                continue
            for name in METRIC_NAMES + ["num_queries"]:
                if abs(float(row[name]) - float(source[name])) > 1e-12:
                    matches = False
        audit.require(matches, "derived evaluation-protocol table matches PathBSR final metrics")
    else:
        audit.failures.append(f"missing evaluation protocol table: {PROTOCOL_TABLE.relative_to(ROOT)}")

    if pathbsr_main:
        columns = set(next(iter(pathbsr_main.values())))
        if not {"source_commit", "config_hash", "dataset_hash"}.issubset(columns):
            audit.warn(
                "upstream PathBSR final metrics do not record source_commit/config_hash/dataset_hash; "
                "the derived manifest cannot reconstruct that missing run provenance"
            )


def result_rows(
    pathbsr_main: dict[str, dict[str, str]],
    external_metrics: dict[tuple[str, str, str], dict[str, float | int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in ALL_DATASETS:
        scope = "core" if dataset in CORE_DATASETS else "supplementary"
        for model in TABLE_MODEL_ORDER:
            if model == "PathBSR":
                source = pathbsr_main[dataset]
                metrics = {name: float(source[name]) for name in METRIC_NAMES}
                num_queries = int(source["num_queries"])
                source_artifact = str(MAIN_PATHBSR_METRICS.relative_to(ROOT))
            else:
                source_metrics = external_metrics[model, dataset, "test"]
                metrics = {name: float(source_metrics[name]) for name in METRIC_NAMES}
                num_queries = int(source_metrics["num_queries"])
                source_artifact = str(
                    Path("external_predictions")
                    / "test_predictions"
                    / model
                    / dataset
                    / "test_query_summary.csv"
                )
            rows.append(
                {
                    "dataset": dataset,
                    "scope": scope,
                    "model": model,
                    **metrics,
                    "num_queries": num_queries,
                    "protocol": MAIN_PROTOCOL,
                    "source_artifact": source_artifact,
                }
            )
    return rows


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def write_metrics_latex(path: Path, rows: list[dict[str, Any]], datasets: list[str], caption: str, label: str) -> None:
    selected = [row for row in rows if row["dataset"] in datasets]
    best = {
        (dataset, metric): max(float(row[metric]) for row in selected if row["dataset"] == dataset)
        for dataset in datasets
        for metric in METRIC_NAMES
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        "Dataset & Model & MRR & Hits@1 & Hits@3 & Hits@10 \\\\",
        r"\midrule",
    ]
    for dataset_index, dataset in enumerate(datasets):
        if dataset_index:
            lines.append(r"\midrule")
        for row in selected:
            if row["dataset"] != dataset:
                continue
            values = []
            for metric in METRIC_NAMES:
                value = float(row[metric])
                rendered = f"{value:.5f}"
                if abs(value - best[dataset, metric]) <= 1e-12:
                    rendered = rf"\textbf{{{rendered}}}"
                values.append(rendered)
            lines.append(
                f"{latex_escape(dataset)} & {latex_escape(str(row['model']))} & "
                + " & ".join(values)
                + " \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def paired_bootstrap(
    differences: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    rng = np.random.default_rng(seed)
    replicate_means = np.empty(samples, dtype=np.float64)
    # Bound each temporary index matrix to roughly 32 MiB.
    batch_size = max(1, min(samples, 4_000_000 // max(len(differences), 1)))
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        indices = rng.integers(
            0,
            len(differences),
            size=(stop - start, len(differences)),
            dtype=np.int32,
        )
        replicate_means[start:stop] = differences[indices].mean(axis=1)
    low, high = np.percentile(replicate_means, [2.5, 97.5])
    return float(np.mean(differences)), float(low), float(high)


def bootstrap_rows(
    external_metrics: dict[tuple[str, str, str], dict[str, float | int]],
    external_rr: dict[tuple[str, str, str], np.ndarray],
    pathbsr_rr: dict[str, np.ndarray],
    samples: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_index, dataset in enumerate(CORE_DATASETS):
        baseline = max(
            BASELINE_MODELS,
            key=lambda model: float(external_metrics[model, dataset, "valid"]["mrr"]),
        )
        path_rr = pathbsr_rr[dataset]
        baseline_rr = external_rr[baseline, dataset, "test"]
        if len(path_rr) != len(baseline_rr) or len(path_rr) % 2:
            raise ValueError(f"Cannot pair query ranks for {dataset}/{baseline}")
        # Resample original triples, keeping their tail/head query pair together.
        query_differences = path_rr - baseline_rr
        triple_differences = 0.5 * (query_differences[0::2] + query_differences[1::2])
        delta, low, high = paired_bootstrap(
            triple_differences,
            samples=samples,
            seed=BOOTSTRAP_SEED + dataset_index,
        )
        conclusion = "PathBSR higher" if low > 0 else "PathBSR lower" if high < 0 else "CI includes zero"
        rows.append(
            {
                "dataset": dataset,
                "baseline_selected_on_validation": baseline,
                "pathbsr_test_mrr_from_detail": float(np.mean(path_rr)),
                "baseline_test_mrr": float(np.mean(baseline_rr)),
                "delta_mrr": delta,
                "ci_95_low": low,
                "ci_95_high": high,
                "ci_conclusion": conclusion,
                "bootstrap_unit": "original triple (tail/head paired)",
                "bootstrap_samples": samples,
                "seed": BOOTSTRAP_SEED + dataset_index,
            }
        )
    return rows


def write_bootstrap_latex(path: Path, rows: list[dict[str, Any]], samples: int) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{Paired percentile-bootstrap comparison against the strongest non-PathBSR baseline selected on validation ({samples:,} resamples; original triples resampled with tail/head queries paired). Intervals are descriptive and unadjusted for multiple comparisons; the WD-singer official-split caveat applies.}}",
        r"\label{tab:pathbsr-paired-bootstrap}",
        r"\begin{tabular}{llrrrl}",
        r"\toprule",
        "Dataset & Validation-selected baseline & $\\Delta$MRR & 95\\% low & 95\\% high & Result \\\\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(str(row['dataset']))} & "
            f"{latex_escape(str(row['baseline_selected_on_validation']))} & "
            f"{float(row['delta_mrr']):+.5f} & "
            f"{float(row['ci_95_low']):+.5f} & "
            f"{float(row['ci_95_high']):+.5f} & "
            f"{latex_escape(str(row['ci_conclusion']))} "
            + "\\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return completed.stdout.strip()


def write_derived_manifest(input_paths: list[Path], output_paths: list[Path]) -> Path:
    unique_inputs = sorted({path.resolve() for path in input_paths if path.is_file()})
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve().relative_to(ROOT)),
        "scope": {
            "core_datasets": CORE_DATASETS,
            "supplementary_datasets": SUPPLEMENTARY_DATASETS,
            "supplementary_policy": "WN18RR is excluded from selection, ablations, macro averages, and bootstrap statistics.",
        },
        "code_snapshot": {
            "git_commit": git_output("rev-parse", "HEAD"),
            "git_status_short": git_output("status", "--short").splitlines(),
            "default_config": asdict(DEFAULT_CONFIG),
        },
        "provenance_limit": (
            "This manifest proves how the derived thesis tables were built from existing artifacts. "
            "It does not establish which historical PathBSR code revision generated the upstream scores."
        ),
        "inputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in unique_inputs
        ],
        "outputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in output_paths
            if path.is_file()
        ],
    }
    path = MAIN_RESULTS / "derived_artifact_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_outputs(
    pathbsr_main: dict[str, dict[str, str]],
    pathbsr_rr: dict[str, np.ndarray],
    external_metrics: dict[tuple[str, str, str], dict[str, float | int]],
    external_rr: dict[tuple[str, str, str], np.ndarray],
    external_inputs: list[Path],
    bootstrap_samples: int,
) -> list[Path]:
    rows = result_rows(pathbsr_main, external_metrics)
    combined_csv = MAIN_RESULTS / "test_metrics.csv"
    core_tex = MAIN_RESULTS / "core_test_metrics.tex"
    wn_tex = MAIN_RESULTS / "wn18rr_supplementary_test_metrics.tex"
    bootstrap_csv = MAIN_RESULTS / "core_test_paired_bootstrap.csv"
    bootstrap_tex = MAIN_RESULTS / "core_test_paired_bootstrap.tex"
    write_csv(
        combined_csv,
        rows,
        fieldnames=[
            "dataset",
            "scope",
            "model",
            *METRIC_NAMES,
            "num_queries",
            "protocol",
            "source_artifact",
        ],
    )
    write_metrics_latex(
        core_tex,
        rows,
        CORE_DATASETS,
        (
            "Shared-protocol test results on the five core sparse-KGC datasets. "
            "WN18RR is excluded; WD-singer uses its official split with the documented overlap caveat."
        ),
        "tab:pathbsr-core-test-results",
    )
    write_metrics_latex(
        wn_tex,
        rows,
        SUPPLEMENTARY_DATASETS,
        (
            "Supplementary WN18RR comparison under the shared evaluation protocol. "
            "WN18RR is outside the core sparse-KGC scope and is not used for model selection or main claims."
        ),
        "tab:pathbsr-wn18rr-supplementary",
    )

    bootstrap = bootstrap_rows(
        external_metrics,
        external_rr,
        pathbsr_rr,
        samples=bootstrap_samples,
    )
    write_csv(
        bootstrap_csv,
        bootstrap,
        fieldnames=[
            "dataset",
            "baseline_selected_on_validation",
            "pathbsr_test_mrr_from_detail",
            "baseline_test_mrr",
            "delta_mrr",
            "ci_95_low",
            "ci_95_high",
            "ci_conclusion",
            "bootstrap_unit",
            "bootstrap_samples",
            "seed",
        ],
    )
    write_bootstrap_latex(bootstrap_tex, bootstrap, samples=bootstrap_samples)

    outputs = [combined_csv, core_tex, wn_tex, bootstrap_csv, bootstrap_tex]
    dataset_inputs = [
        ROOT / "datasets" / dataset / f"{split}.txt"
        for dataset in ALL_DATASETS
        for split in SPLITS
    ]
    manifest_inputs = [
        Path(__file__).resolve(),
        MAIN_PATHBSR_METRICS,
        PATHBSR_TEST_DETAIL,
        EXTERNAL_MANIFEST,
        ABLATION_METRICS,
        DATASET_STATISTICS,
        PROTOCOL_TABLE,
        *external_inputs,
        *dataset_inputs,
    ]
    manifest = write_derived_manifest(manifest_inputs, outputs)
    return [*outputs, manifest]


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise SystemExit("--bootstrap-samples must be positive")

    audit = Audit()
    counts = expected_query_counts(audit)
    external_metrics, external_rr, external_inputs = audit_external_predictions(counts, audit)
    pathbsr_main, pathbsr_rr = audit_pathbsr_results(counts, audit)
    audit_scope_files(audit, pathbsr_main)
    audit.print_report()
    if audit.failures:
        raise SystemExit(1)

    if args.write:
        outputs = write_outputs(
            pathbsr_main,
            pathbsr_rr,
            external_metrics,
            external_rr,
            external_inputs,
            bootstrap_samples=args.bootstrap_samples,
        )
        for path in outputs:
            print(f"[WRITE] {path.relative_to(ROOT)}")
    else:
        print("[INFO] audit only; pass --write to derive tables and bootstrap intervals")


if __name__ == "__main__":
    main()
