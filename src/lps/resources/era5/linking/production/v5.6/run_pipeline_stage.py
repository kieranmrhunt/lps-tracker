#!/usr/bin/env python3
"""Run one reproducible stage of the v5.6 all-season production chain."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
V55 = HERE.parent / "v5.5"
PARAMS = ROOT / "params/lps_v5.4.2_liberal_poststitch_identity.json"
PREFIX = ROOT / "tracks/lps_v5.6-era5-1940-2025"
SOURCE = ROOT / "tracks/lps_v5.5-era5-1940-2025-parallel.csv"


def run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def python(script: str, *arguments: str) -> list[str]:
    return [sys.executable, str(ROOT / script), *map(str, arguments)]


def validate_manifest(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    task_ids = [int(record["task_id"]) for record in records]
    if not records or task_ids != list(range(len(records))):
        raise RuntimeError("monthly manifest task IDs are empty or non-contiguous")
    print(f"validated monthly manifest tasks={len(records)}", flush=True)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--task-id", type=int)
    args = parser.parse_args()
    task_id = args.task_id if args.task_id is not None else int(
        os.environ.get("SLURM_ARRAY_TASK_ID", "-1")
    )
    stage = args.stage
    if stage == "core":
        run(python(
            "production/v5.6/materialize_allseason_core.py",
            "--catalogue", SOURCE,
            "--parent-summary", HERE / "audit/allseason_parent_summary.parquet",
            "--out", f"{PREFIX}-core-parent-compact.csv",
            "--selected-parent-summary", f"{PREFIX}-parent-summary.parquet",
            "--summary", f"{PREFIX}-core-parent-compact-summary.json",
        ))
    elif stage == "segment":
        run(python(
            "production/v5.4/segment_core_continuity.py",
            f"{PREFIX}-core-parent-compact.csv",
            "--links", V55 / "selected_stitches.csv",
            "--out", f"{PREFIX}-core-topology-segmented.csv",
            "--audit-out", HERE / "topology_continuity_audit.csv",
            "--summary-out", HERE / "topology_continuity_summary.json",
            "--minimum-gap-hours", "12",
            "--minimum-support-fraction", "0.15",
            "--maximum-unverified-displacement-km", "100",
            "--maximum-stitch-speed-ms", "20",
            "--maximum-observed-residual-km", "125",
        ))
    elif stage == "enrich":
        run(python(
            "enrich_lps531_catalogue.py",
            "--tracks", f"{PREFIX}-core-topology-segmented.csv",
            "--out", f"{PREFIX}-core-candidate-enriched.parquet",
            "--summary-out", f"{PREFIX}-core-candidate-enriched-summary.json",
        ))
    elif stage == "project_initial":
        run(python(
            "production/v5.4/project_published_geometry.py",
            "--input", f"{PREFIX}-core-candidate-enriched.parquet",
            "--out", f"{PREFIX}-core-publication-projected-initial.parquet",
            "--summary", f"{PREFIX}-core-publication-projected-initial-summary.json",
            "--speed-cap-ms", "20",
            "--maximum-observed-residual-km", "125",
        ))
    elif stage == "partition_initial":
        run(python(
            "production/v5.4/partition_core_monthly.py",
            "--core", f"{PREFIX}-core-publication-projected-initial.parquet",
            "--out-dir", HERE / "initial_monthly_core",
            "--manifest", HERE / "initial_monthly_core_manifest.csv",
        ))
        validate_manifest(HERE / "initial_monthly_core_manifest.csv")
    elif stage == "physics_initial":
        run(python(
            "production/v5.4/recompute_worker.py",
            "--manifest", HERE / "initial_monthly_core_manifest.csv",
            "--task-id", str(task_id),
            "--out-dir", HERE / "initial_monthly_recomputed",
            "--params", PARAMS,
        ))
    elif stage == "finalize_initial":
        run(python(
            "production/v5.6/audit_monthly_completion.py",
            "--manifest", HERE / "initial_monthly_core_manifest.csv",
            "--output-dir", HERE / "initial_monthly_recomputed",
            "--audit", HERE / "initial_monthly_completion_final.json",
            "--require-complete",
        ))
        run(python(
            "production/v5.4/finalize_catalogue.py",
            "--manifest", HERE / "initial_monthly_core_manifest.csv",
            "--monthly-dir", HERE / "initial_monthly_recomputed",
            "--out", f"{PREFIX}-core-physics-initial-pass.parquet",
            "--summary", f"{PREFIX}-core-physics-initial-pass-summary.json",
        ))
    elif stage == "physical_gaps_initial":
        run(python(
            "production/v5.4.2/validate_and_split_physics_gaps.py",
            "--input", f"{PREFIX}-core-physics-initial-pass.parquet",
            "--output", f"{PREFIX}-core-physics-gap-validated-initial.parquet",
            "--audit", HERE / "initial_physics_gap_audit.csv",
            "--summary", HERE / "initial_physics_gap_summary.json",
            "--minimum-supported-fraction", "0.65",
            "--short-gap-automatic-hours", "6",
            "--maximum-short-endpoint-speed-ms", "20",
            "--long-gap-hours", "12",
            "--long-gap-minimum-supported-fraction", "0.75",
            "--maximum-unsupported-run-hours", "4",
            "--minimum-vorticity", "5",
            "--minimum-pressure-deficit-hpa", "4",
            "--require-extremum-proximity",
            "--maximum-vorticity-distance-km", "225",
            "--maximum-pressure-distance-km", "250",
        ))
    elif stage == "reconcile":
        run(python(
            "production/v5.5/reconcile_cross_family_endpoints.py",
            "--input", f"{PREFIX}-core-physics-gap-validated-initial.parquet",
            "--output", f"{PREFIX}-core-candidate-reconciled.parquet",
            "--edges", HERE / "cross_family_reconciliation_edges.csv",
            "--summary", HERE / "cross_family_reconciliation_summary.json",
        ))
    elif stage == "project":
        run(python(
            "production/v5.4/project_published_geometry.py",
            "--input", f"{PREFIX}-core-candidate-reconciled.parquet",
            "--out", f"{PREFIX}-core-publication-projected.parquet",
            "--summary", f"{PREFIX}-core-publication-projected-summary.json",
            "--speed-cap-ms", "20",
            "--maximum-observed-residual-km", "125",
        ))
    elif stage == "row_ids":
        run(python(
            "production/v5.5/assign_release_row_ids.py",
            "--input", f"{PREFIX}-core-publication-projected.parquet",
            "--output", f"{PREFIX}-core-publication-identified.parquet",
            "--summary", f"{PREFIX}-core-publication-identified-summary.json",
        ))
    elif stage == "partition":
        run(python(
            "production/v5.4/partition_core_monthly.py",
            "--core", f"{PREFIX}-core-publication-identified.parquet",
            "--out-dir", HERE / "monthly_core",
            "--manifest", HERE / "monthly_core_manifest.csv",
        ))
        validate_manifest(HERE / "monthly_core_manifest.csv")
    elif stage == "physics":
        run(python(
            "production/v5.4/recompute_worker.py",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--task-id", str(task_id),
            "--out-dir", HERE / "monthly_recomputed",
            "--params", PARAMS,
        ))
    elif stage == "wind":
        run(python(
            "production/v5.5/recompute_wind_worker.py",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--task-id", str(task_id),
            "--out-dir", HERE / "monthly_wind",
        ))
    elif stage == "finalize":
        run(python(
            "production/v5.6/audit_monthly_completion.py",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--output-dir", HERE / "monthly_recomputed",
            "--audit", HERE / "monthly_physics_completion.json",
            "--require-complete",
        ))
        run(python(
            "production/v5.4/finalize_catalogue.py",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--monthly-dir", HERE / "monthly_recomputed",
            "--out", f"{PREFIX}-core-physics-initial.parquet",
            "--summary", f"{PREFIX}-core-physics-initial-summary.json",
        ))
    elif stage == "wind_merge":
        run(python(
            "production/v5.6/audit_monthly_completion.py",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--output-dir", HERE / "monthly_wind",
            "--stem", "wind",
            "--audit", HERE / "monthly_wind_completion.json",
            "--require-complete",
        ))
        run(python(
            "production/v5.5/merge_wind_metrics.py",
            "--input", f"{PREFIX}-core-physics-initial.parquet",
            "--manifest", HERE / "monthly_core_manifest.csv",
            "--monthly-dir", HERE / "monthly_wind",
            "--output", f"{PREFIX}-core-physics-wind.parquet",
            "--summary", HERE / "wind_metric_merge_summary.json",
        ))
    elif stage == "physical_gaps":
        run(python(
            "production/v5.4.2/validate_and_split_physics_gaps.py",
            "--input", f"{PREFIX}-core-physics-wind.parquet",
            "--output", f"{PREFIX}-core-physics-gap-validated.parquet",
            "--audit", HERE / "physics_gap_audit.csv",
            "--summary", HERE / "physics_gap_summary.json",
            "--minimum-supported-fraction", "0.65",
            "--short-gap-automatic-hours", "6",
            "--maximum-short-endpoint-speed-ms", "20",
            "--long-gap-hours", "12",
            "--long-gap-minimum-supported-fraction", "0.75",
            "--maximum-unsupported-run-hours", "4",
            "--minimum-vorticity", "5",
            "--minimum-pressure-deficit-hpa", "4",
            "--require-extremum-proximity",
            "--maximum-vorticity-distance-km", "225",
            "--maximum-pressure-distance-km", "250",
        ))
    elif stage == "filter":
        run(python(
            "production/v5.5/filter_calibrated_events.py",
            "--input", f"{PREFIX}-core-physics-gap-validated.parquet",
            "--output", f"{PREFIX}-core-physics-filtered.parquet",
            "--track-summary", HERE / "physical_event_selection.parquet",
            "--summary", HERE / "physical_event_selection_summary.json",
        ))
    elif stage == "intensity":
        run(python(
            "production/v5.5/reclassify_calibrated_intensity.py",
            "--input", f"{PREFIX}-core-physics-filtered.parquet",
            "--output", f"{PREFIX}-core-release-candidate-v55.parquet",
            "--summary", f"{PREFIX}-core-release-candidate-v55-summary.json",
        ))
    elif stage == "closed_isobars":
        if task_id < 0 or task_id >= 1032:
            raise ValueError(f"closed-isobar task ID out of range: {task_id}")
        year = 1940 + task_id // 12
        month = task_id % 12 + 1
        yyyymm = f"{year:04d}{month:02d}"
        run(python(
            "production/v5.5.1/closed_isobar_diagnostics.py",
            "--catalogue", f"{PREFIX}-core-release-candidate-v55.parquet",
            "--yyyymm", yyyymm,
            "--output", HERE / f"closed_isobars/closed-isobars-{yyyymm}.parquet",
        ))
    elif stage == "intensity_v551":
        run(python(
            "production/v5.6/reclassify_allseason_intensity.py",
            "--input", f"{PREFIX}-core-release-candidate-v55.parquet",
            "--contour-dir", HERE / "closed_isobars",
            "--output", f"{PREFIX}-core-release-candidate.parquet",
            "--summary", HERE / "classification_summary.json",
        ))
    elif stage == "contemporaneous_audit":
        run(python(
            "production/v5.5/audit_contemporaneous_selected_events.py",
            "--input", f"{PREFIX}-core-release-candidate.parquet",
            "--pairs", HERE / "contemporaneous_selected_event_pairs.csv",
            "--summary", HERE / "contemporaneous_selected_event_summary.json",
        ))
    elif stage == "allseason_qa":
        run(python(
            "production/v5.6/validate_allseason_release.py",
            "--final", f"{PREFIX}-core-release-candidate.parquet",
            "--baseline", ROOT / "production/v5.5.1/public-release/lps_v5.5.1-era5-1940-2025-core.parquet",
            "--baseline-internal", ROOT / "tracks/lps_v5.5.1-era5-1940-2025-core-release-candidate.parquet",
            "--parent-selection", f"{PREFIX}-parent-summary.parquet",
            "--physical-selection", HERE / "physical_event_selection.parquet",
            "--imd-counts", HERE / "reference/imd_allseason_system_counts_2020_2023.csv",
            "--ibtracs-ni", ROOT / "inputs/ibtracs_v04r01/ibtracs.NI.list.v04r01.csv",
            "--ibtracs-wp", ROOT / "inputs/ibtracs_v04r01/ibtracs.WP.list.v04r01.csv",
            "--output-dir", HERE / "final_qa",
        ))
    elif stage == "package":
        source_coverage_path = HERE / "audit/source_month_coverage.json"
        source_coverage = json.loads(source_coverage_path.read_text(encoding="utf-8"))
        if (
            source_coverage.get("schema")
            != "lps-v5.6-allseason-source-month-coverage-v2"
            or source_coverage.get("status") != "pass"
            or not all(source_coverage.get("checks", {}).values())
        ):
            raise RuntimeError("Refusing to create public files without passing source coverage")
        run(python(
            "production/v5.6/build_public_release.py",
            "--source", f"{PREFIX}-core-release-candidate.parquet",
            "--qa", HERE / "final_qa/final_release_qa.json",
            "--output-dir", HERE / "public-release",
        ))
        run(python(
            "production/v5.6/build_release_documents.py",
            "--public-dir", HERE / "public-release",
            "--internal", f"{PREFIX}-core-release-candidate.parquet",
            "--final-qa", HERE / "final_qa/final_release_qa.json",
            "--classification-summary", HERE / "classification_summary.json",
            "--source-coverage", HERE / "audit/source_month_coverage.json",
            "--protocol", HERE / "CALIBRATION_PROTOCOL.md",
            "--output-dir", HERE / "release-documents",
        ))
        run(python("production/v5.6/build_zenodo_metadata.py"))
    else:
        raise ValueError(f"unknown stage: {stage}")


if __name__ == "__main__":
    main()
