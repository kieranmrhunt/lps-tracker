#!/usr/bin/env python3
"""Materialise the frozen v5.6 all-season computational core.

The validated v5.4/JJAS route is retained exactly.  A liberal supplemental
route admits off-monsoon candidates for full ERA5 recomputation; it is not the
publication gate.  All candidates still face the v5.5 physical-event gate
after recomputation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl


SUPPLEMENTAL_THRESHOLDS = {
    "minimum_observed_span_hours": 72,
    "minimum_observed_positions": 36,
    "minimum_off_monsoon_robust_positions": 1,
    "minimum_physical_proxy_positions": 12,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--parent-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selected-parent-summary", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.out, args.selected_parent_summary, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    parents = pl.scan_parquet(args.parent_summary)
    supplemental = (
        ~pl.col("current_core_selected")
        & (pl.col("observed_span_hours") >= SUPPLEMENTAL_THRESHOLDS["minimum_observed_span_hours"])
        & (pl.col("observed_positions") >= SUPPLEMENTAL_THRESHOLDS["minimum_observed_positions"])
        & (
            pl.col("robust_qualifying_positions_off_monsoon")
            >= SUPPLEMENTAL_THRESHOLDS["minimum_off_monsoon_robust_positions"]
        )
        & (
            pl.col("physical_proxy_positions")
            >= SUPPLEMENTAL_THRESHOLDS["minimum_physical_proxy_positions"]
        )
    )
    selected = parents.with_columns(
        supplemental.alias("allseason_supplemental_selected"),
    ).with_columns(
        (
            pl.col("current_core_selected") | pl.col("allseason_supplemental_selected")
        ).alias("v56_computational_core_selected"),
        pl.when(pl.col("current_core_selected"))
        .then(pl.lit("v54_fixed_core"))
        .when(pl.col("allseason_supplemental_selected"))
        .then(pl.lit("allseason_physical_supplement"))
        .otherwise(pl.lit("not_selected"))
        .alias("v56_core_route"),
    ).filter(pl.col("v56_computational_core_selected"))
    selected.sink_parquet(
        args.selected_parent_summary,
        compression="zstd",
        compression_level=7,
        engine="streaming",
    )

    audit_columns = pl.scan_parquet(args.selected_parent_summary).select(
        "track_id",
        "v56_core_route",
        pl.col("observed_span_hours").alias("v56_parent_observed_span_hours"),
        pl.col("observed_positions").alias("v56_parent_observed_positions"),
        pl.col("robust_qualifying_positions_off_monsoon").alias(
            "v56_parent_off_monsoon_robust_positions"
        ),
        pl.col("physical_proxy_positions").alias("v56_parent_physical_proxy_positions"),
    )
    raw = pl.scan_csv(
        args.catalogue,
        schema_overrides={
            "lps53_member_tracklets": pl.String,
            "track_member_tracklets": pl.String,
        },
        try_parse_dates=False,
    )
    raw.join(audit_columns, on="track_id", how="inner").sink_csv(args.out)

    selected_stats = (
        pl.scan_parquet(args.selected_parent_summary)
        .group_by("v56_core_route")
        .agg(
            pl.len().alias("parent_tracks"),
            pl.col("rows").sum().alias("linked_rows"),
            pl.col("release_domain_entry_time").min().alias("first_release_domain_entry"),
            pl.col("release_domain_entry_time").max().alias("last_release_domain_entry"),
        )
        .sort("v56_core_route")
        .collect(engine="streaming")
        .to_dicts()
    )
    output_stats = pl.scan_csv(args.out, try_parse_dates=False).select(
        pl.len().alias("rows"),
        pl.col("track_id").n_unique().alias("parent_tracks"),
        (pl.col("position_source").cast(pl.String).str.to_lowercase() == "observed")
        .sum()
        .alias("observed_rows"),
    ).collect(engine="streaming").row(0, named=True)
    for record in selected_stats:
        for key, value in list(record.items()):
            if hasattr(value, "isoformat"):
                record[key] = value.isoformat()
    payload = {
        "schema": "lps-v5.6-allseason-computational-core-v1",
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "definition": (
            "Union of the frozen v5.4 fixed core and a season-robust, off-monsoon "
            "physical-support preselection. This is a computational admission tier; "
            "the post-recomputation v5.5 physical-event gate remains mandatory."
        ),
        "supplemental_thresholds": SUPPLEMENTAL_THRESHOLDS,
        "selection_does_not_use": [
            "genesis location",
            "storm identity or name",
            "year-specific quotas",
            "IMD or IBTrACS membership",
            "entry season",
        ],
        "route_statistics": selected_stats,
        "output_statistics": {key: int(value) for key, value in output_stats.items()},
        "inputs": {
            "catalogue": {"path": str(args.catalogue.resolve()), "sha256": sha256(args.catalogue)},
            "parent_summary": {
                "path": str(args.parent_summary.resolve()),
                "sha256": sha256(args.parent_summary),
            },
        },
        "outputs": {
            "catalogue": {"path": str(args.out.resolve()), "sha256": sha256(args.out)},
            "selected_parent_summary": {
                "path": str(args.selected_parent_summary.resolve()),
                "sha256": sha256(args.selected_parent_summary),
            },
        },
    }
    args.summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
