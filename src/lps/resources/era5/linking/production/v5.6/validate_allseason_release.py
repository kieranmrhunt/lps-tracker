#!/usr/bin/env python3
"""Validate structural integrity and all-season calibration of v5.6."""

from __future__ import annotations

import argparse
import hashlib
import json
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from audit_allseason_stage_recall import (
    assign_stage,
    coverage_table,
    read_reference,
    read_stage,
)


SEASONS = ["winter", "pre_monsoon", "monsoon", "post_monsoon"]
SOURCE_SEASONS = {
    "DJF": "winter",
    "MAM": "pre_monsoon",
    "JJAS": "monsoon",
    "OND": "post_monsoon",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def season(month: int) -> str:
    if month <= 2:
        return "winter"
    if month <= 5:
        return "pre_monsoon"
    if month <= 9:
        return "monsoon"
    return "post_monsoon"


def read_catalogue(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    return frame


def event_table(frame: pd.DataFrame) -> pd.DataFrame:
    observed = frame[
        frame["position_source"].astype(str).str.lower().eq("observed")
        & frame["lon"].between(65.0, 100.0)
        & frame["lat"].between(0.0, 32.0)
    ].sort_values(["time", "track_id"])
    entry = observed.groupby("track_id", sort=True).first().reset_index()
    entry["entry_year"] = entry["time"].dt.year
    entry["entry_month"] = entry["time"].dt.month
    entry["season"] = entry["entry_month"].map(season)
    return entry[[
        "track_id", "time", "entry_year", "entry_month", "season",
        "event_peak_imd_category", "event_peak_imd_label",
    ]].rename(columns={"time": "release_domain_entry_time"})


def complete_counts(events: pd.DataFrame, years: range) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([years, SEASONS], names=["year", "season"])
    counts = (
        events[events["entry_year"].isin(years)]
        .groupby(["entry_year", "season"])
        .agg(
            total_systems=("track_id", "size"),
            low_type_systems=("event_peak_imd_category", lambda values: int((values == 1).sum())),
            depression_or_stronger_systems=("event_peak_imd_category", lambda values: int((values >= 2).sum())),
        )
    )
    counts.index.names = ["year", "season"]
    return counts.reindex(index, fill_value=0).reset_index()


def frequency_comparison(
    final_events: pd.DataFrame,
    baseline_events: pd.DataFrame,
    imd_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    years = range(2020, 2024)
    final = complete_counts(final_events, years).rename(columns={
        "total_systems": "v56_total",
        "low_type_systems": "v56_low_type",
        "depression_or_stronger_systems": "v56_dplus",
    })
    baseline = complete_counts(baseline_events, years).rename(columns={
        "total_systems": "v551_total",
        "low_type_systems": "v551_low_type",
        "depression_or_stronger_systems": "v551_dplus",
    })
    imd = pd.read_csv(imd_path)
    imd = imd[imd["year"].isin(years)].copy()
    imd["season"] = imd["season"].map(SOURCE_SEASONS)
    imd.rename(columns={
        "total_systems": "imd_total",
        "low_or_well_marked_low_systems": "imd_low_type",
        "depression_or_stronger_systems": "imd_dplus",
    }, inplace=True)
    columns = ["year", "season", "imd_total", "imd_low_type", "imd_dplus"]
    merged = final.merge(baseline, on=["year", "season"], validate="one_to_one").merge(
        imd[columns], on=["year", "season"], validate="one_to_one"
    )
    total_mae = {
        "v56": float((merged["v56_total"] - merged["imd_total"]).abs().mean()),
        "v5.5.1": float((merged["v551_total"] - merged["imd_total"]).abs().mean()),
    }
    off = merged[~merged["season"].eq("monsoon")]
    off_mae = {
        "v56": float((off["v56_total"] - off["imd_total"]).abs().mean()),
        "v5.5.1": float((off["v551_total"] - off["imd_total"]).abs().mean()),
    }
    means = (
        merged.groupby("season")[["v56_total", "v551_total", "imd_total"]]
        .mean()
        .reindex(SEASONS)
        .to_dict(orient="index")
    )
    return merged, {
        "period": "2020-2023",
        "mean_events_per_year_by_season": means,
        "mean_absolute_season_year_error": total_mae,
        "off_monsoon_mean_absolute_season_year_error": off_mae,
        "v56_mean_total_per_year": float(merged.groupby("year")["v56_total"].sum().mean()),
        "v551_mean_total_per_year": float(merged.groupby("year")["v551_total"].sum().mean()),
        "imd_mean_total_per_year": float(merged.groupby("year")["imd_total"].sum().mean()),
    }


def ibtracs_audit(
    final_path: Path,
    baseline_path: Path,
    ni_path: Path,
    wp_path: Path,
    output: Path,
) -> dict[str, object]:
    audit_args = Namespace(
        ibtracs=[ni_path, wp_path],
        start="2015-01-01",
        end="2026-01-01",
        domain=(65.0, 100.0, 0.0, 32.0),
        minimum_reference_fixes=3,
        time_tolerance_hours=1.6,
        distance_gates_km=[225.0],
    )
    reference, storms = read_reference(audit_args)
    parts = []
    summaries: dict[str, object] = {}
    for name, path in (("v5.5.1", baseline_path), ("v5.6", final_path)):
        positions = read_stage(path, audit_args)
        assignments = assign_stage(reference, positions, [225.0], 1.6)
        coverage = coverage_table(assignments, storms)
        coverage["stage"] = name
        coverage["report_season"] = coverage["entry_month"].astype(int).map(season)
        parts.append(coverage)
        by_season = {}
        for key, group in coverage.groupby("report_season", sort=False):
            by_season[key] = {
                "reference_events": int(len(group)),
                "recalled_events": int(group["detected_at_least_three_fixes"].sum()),
                "event_recall": float(group["detected_at_least_three_fixes"].mean()),
                "mean_fix_recall": float(group["fix_recall"].mean()),
            }
        summaries[name] = {
            "reference_events": int(len(coverage)),
            "recalled_events": int(coverage["detected_at_least_three_fixes"].sum()),
            "event_recall": float(coverage["detected_at_least_three_fixes"].mean()),
            "mean_fix_recall": float(coverage["fix_recall"].mean()),
            "by_release_domain_entry_season": by_season,
        }
    combined = pd.concat(parts, ignore_index=True)
    combined.to_csv(output, index=False)
    return summaries


def baseline_observed_candidate_retention(
    baseline_internal_path: Path,
    final: pd.DataFrame,
) -> tuple[dict[str, bool], dict[str, int]]:
    """Verify that the expansion retains every observed v5.5.1 detector fix."""
    columns = ["track_id", "candidate_uid", "position_source"]
    baseline = pd.read_parquet(baseline_internal_path, columns=columns)
    baseline = baseline.loc[
        baseline["position_source"].astype(str).str.lower().eq("observed")
        & baseline["candidate_uid"].notna(),
        ["track_id", "candidate_uid"],
    ].drop_duplicates()
    expanded = final.loc[
        final["position_source"].astype(str).str.lower().eq("observed")
        & final["candidate_uid"].notna(),
        ["track_id", "candidate_uid"],
    ].drop_duplicates()
    baseline_uid_unique = not baseline["candidate_uid"].duplicated().any()
    expanded_uid_unique = not expanded["candidate_uid"].duplicated().any()
    expanded_uids = set(expanded["candidate_uid"])
    baseline["retained"] = baseline["candidate_uid"].isin(expanded_uids)
    by_event = baseline.groupby("track_id")["retained"].agg(["size", "sum"])
    uid_to_expanded_event = expanded.rename(columns={"track_id": "expanded_track_id"})
    mapping = baseline.merge(
        uid_to_expanded_event,
        on="candidate_uid",
        how="left",
        validate="many_to_one" if expanded_uid_unique else "many_to_many",
    )
    expanded_events_per_baseline = mapping.groupby("track_id")[
        "expanded_track_id"
    ].nunique()
    checks = {
        "baseline_observed_candidate_uids_unique": baseline_uid_unique,
        "expanded_observed_candidate_uids_unique": expanded_uid_unique,
        "every_v551_observed_candidate_uid_retained": bool(baseline["retained"].all()),
        "every_v551_event_has_all_observed_candidate_uids_retained": bool(
            by_event["size"].eq(by_event["sum"]).all()
        ),
    }
    statistics = {
        "v551_events": int(len(by_event)),
        "v551_observed_candidate_uids": int(len(baseline)),
        "retained_observed_candidate_uids": int(baseline["retained"].sum()),
        "events_with_all_observed_candidate_uids_retained": int(
            by_event["size"].eq(by_event["sum"]).sum()
        ),
        "events_mapping_to_one_v56_event": int(expanded_events_per_baseline.eq(1).sum()),
        "events_mapping_to_multiple_v56_events": int(
            expanded_events_per_baseline.gt(1).sum()
        ),
        "maximum_v56_events_per_v551_event": int(expanded_events_per_baseline.max()),
    }
    return checks, statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-internal", type=Path, required=True)
    parser.add_argument("--parent-selection", type=Path, required=True)
    parser.add_argument("--physical-selection", type=Path, required=True)
    parser.add_argument("--imd-counts", type=Path, required=True)
    parser.add_argument("--ibtracs-ni", type=Path, required=True)
    parser.add_argument("--ibtracs-wp", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "qa": args.output_dir / "final_release_qa.json",
        "seasonal_counts": args.output_dir / "recent_seasonal_frequency.csv",
        "ibtracs": args.output_dir / "recent_ibtracs_event_coverage.csv",
        "events": args.output_dir / "event_release_domain_entries.csv",
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("one or more v5.6 final-QA outputs already exist")

    final = read_catalogue(args.final)
    baseline = read_catalogue(args.baseline)
    retention_checks, retention_statistics = baseline_observed_candidate_retention(
        args.baseline_internal, final
    )
    final_events = event_table(final)
    baseline_events = event_table(baseline)
    final_events.to_csv(outputs["events"], index=False)
    frequency_table, frequency = frequency_comparison(
        final_events, baseline_events, args.imd_counts
    )
    frequency_table.to_csv(outputs["seasonal_counts"], index=False)
    ibtracs = ibtracs_audit(
        args.final, args.baseline, args.ibtracs_ni, args.ibtracs_wp, outputs["ibtracs"]
    )

    physical = pd.read_parquet(args.physical_selection)
    selected_physical = set(physical.loc[physical["core_selected"], "track_id"].astype(int))
    final_ids = set(final["track_id"].astype(int))
    time_diffs = (
        final.sort_values(["track_id", "time"])
        .groupby("track_id")["time"]
        .diff()
        .dropna()
        .dt.total_seconds()
        .div(3600.0)
    )
    routes = sorted(final["v56_core_route"].dropna().astype(str).unique())
    allowed_routes = {"v54_fixed_core", "allseason_physical_supplement"}
    event_route_sets = (
        final[["track_id", "v56_core_route"]]
        .drop_duplicates()
        .groupby("track_id")["v56_core_route"]
        .agg(lambda values: frozenset(map(str, values)))
    )
    primary_routes = event_route_sets.map(
        lambda values: (
            "v54_fixed_core"
            if "v54_fixed_core" in values
            else "allseason_physical_supplement"
        )
    )
    mixed_route_ids = set(event_route_sets[event_route_sets.map(len).gt(1)].index)
    baseline_recall = ibtracs["v5.5.1"]
    final_recall = ibtracs["v5.6"]
    mean_by_season = frequency["mean_events_per_year_by_season"]
    recent_total_ratio = (
        frequency["v56_mean_total_per_year"] / frequency["imd_mean_total_per_year"]
    )
    checks = {
        "nonempty_catalogue": len(final) > 0 and len(final_ids) > 0,
        "unique_event_time_rows": not final.duplicated(["track_id", "time"]).any(),
        "unique_release_row_ids": final["row_id"].nunique() == len(final),
        "hourly_complete_events": bool(time_diffs.eq(1.0).all()),
        "all_events_enter_release_domain": len(final_events) == len(final_ids),
        "every_event_passed_physical_gate": final_ids == selected_physical,
        "closed_isobar_diagnostics_complete": final["closed_isobars_2hpa_actual"].notna().all(),
        "intensity_complete": final["imd_category"].between(1, 7).all(),
        "event_peak_constant": final.groupby("track_id")["event_peak_imd_category"].nunique().eq(1).all(),
        "only_documented_core_routes": set(routes).issubset(allowed_routes),
        "supplemental_route_survives_final_gate": "allseason_physical_supplement" in routes,
        "primary_core_route_partition_is_complete": len(primary_routes) == len(final_ids),
        "mixed_core_route_events_are_reconciled": (
            not mixed_route_ids
            or final.loc[
                final["track_id"].isin(mixed_route_ids),
                "v55_endpoint_reconciliation_count",
            ].gt(0).all()
        ),
        **retention_checks,
        "all_four_report_seasons_present": set(final_events["season"]) == set(SEASONS),
        "recent_total_within_20pct_of_imd": 0.80 <= recent_total_ratio <= 1.20,
        "recent_frequency_error_improves_on_v551": (
            frequency["mean_absolute_season_year_error"]["v56"]
            < frequency["mean_absolute_season_year_error"]["v5.5.1"]
        ),
        "recent_off_monsoon_error_improves_on_v551": (
            frequency["off_monsoon_mean_absolute_season_year_error"]["v56"]
            < frequency["off_monsoon_mean_absolute_season_year_error"]["v5.5.1"]
        ),
        "recent_monsoon_mean_within_three_systems_of_imd": abs(
            mean_by_season["monsoon"]["v56_total"]
            - mean_by_season["monsoon"]["imd_total"]
        ) <= 3.0,
        "recent_off_monsoon_means_within_three_systems_of_imd": all(
            abs(
                mean_by_season[key]["v56_total"]
                - mean_by_season[key]["imd_total"]
            ) <= 3.0
            for key in ("winter", "pre_monsoon", "post_monsoon")
        ),
        "ibtracs_overall_event_recall_not_lower_than_v551": (
            final_recall["event_recall"] + 1.0e-12 >= baseline_recall["event_recall"]
        ),
        "ibtracs_off_monsoon_recall_not_lower_than_v551": all(
            final_recall["by_release_domain_entry_season"][key]["event_recall"] + 1.0e-12
            >= baseline_recall["by_release_domain_entry_season"][key]["event_recall"]
            for key in ("winter", "pre_monsoon", "post_monsoon")
        ),
    }
    primary_route_events = primary_routes.value_counts().to_dict()
    route_membership_events = (
        final[["track_id", "v56_core_route"]]
        .drop_duplicates()
        .groupby("v56_core_route")["track_id"]
        .nunique()
        .to_dict()
    )
    payload = {
        "schema": "lps-v5.6-allseason-final-release-qa-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": {key: bool(value) for key, value in checks.items()},
        "statistics": {
            "rows": int(len(final)),
            "events": int(len(final_ids)),
            "first_time": final["time"].min().isoformat(),
            "last_time": final["time"].max().isoformat(),
            "release_domain_entry_month_counts": {
                str(key): int(value)
                for key, value in final_events["entry_month"].value_counts().sort_index().items()
            },
            # Fixed-core membership takes precedence in this mutually exclusive
            # population partition.  A reconciled event can contain rows from
            # both computational admission routes; the separate membership and
            # mixed-event fields preserve that provenance without double-counting.
            "events_by_primary_core_route": {
                str(key): int(value) for key, value in primary_route_events.items()
            },
            "events_by_core_route_membership": {
                str(key): int(value) for key, value in route_membership_events.items()
            },
            "events_with_mixed_core_route_rows": int(len(mixed_route_ids)),
        },
        "frequency_calibration": frequency,
        "ibtracs_recall_225km": ibtracs,
        "v551_observed_candidate_retention": retention_statistics,
        "inputs": {
            "final": {"path": str(args.final.resolve()), "sha256": sha256(args.final)},
            "baseline": {"path": str(args.baseline.resolve()), "sha256": sha256(args.baseline)},
            "baseline_internal": {
                "path": str(args.baseline_internal.resolve()),
                "sha256": sha256(args.baseline_internal),
            },
            "parent_selection": {
                "path": str(args.parent_selection.resolve()),
                "sha256": sha256(args.parent_selection),
            },
            "physical_selection": {
                "path": str(args.physical_selection.resolve()),
                "sha256": sha256(args.physical_selection),
            },
            "imd_counts": {"path": str(args.imd_counts.resolve()), "sha256": sha256(args.imd_counts)},
        },
        "audit_outputs": {key: str(path.resolve()) for key, path in outputs.items() if key != "qa"},
    }
    outputs["qa"].write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
