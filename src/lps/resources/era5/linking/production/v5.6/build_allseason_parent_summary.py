#!/usr/bin/env python3
"""Build compact, season-aware physical diagnostics for every linked parent track.

The v5.3 detector and v5.5 linker already process every calendar month.  This
summary is the reproducible calibration surface used to extend the public core
without loading the multi-gigabyte linked catalogue repeatedly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl


CURRENT_CORE = {
    "minimum_observed_span_hours": 30,
    "minimum_observed_positions": 12,
    "minimum_qualifying_positions": 3,
    "minimum_category": 1.0,
    "minimum_candidate_quality": 5.832555,
    "minimum_centre_score": 6.446782,
    "minimum_vorticity": 7.036606,
    "minimum_pressure_deficit_hpa": 3.495224,
    "maximum_heat_low_score": 0.544212,
}

ROBUST_SUPPORT = {
    "minimum_category": 1.0,
    "minimum_vorticity": 7.036606,
    "minimum_pressure_deficit_hpa": 3.495224,
    "maximum_heat_low_score": 0.544212,
}

PHYSICAL_SUPPORT_PROXY = {
    "minimum_vorticity": 5.0,
    "minimum_pressure_deficit_hpa": 2.0,
}

RELEASE_DOMAIN = [65.0, 100.0, 0.0, 32.0]
SEASON_MONTHS = {
    "winter": [1, 2],
    "pre_monsoon": [3, 4, 5],
    "monsoon": [6, 7, 8, 9],
    "post_monsoon": [10, 11, 12],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_where(column: str, condition: pl.Expr, alias: str) -> pl.Expr:
    return pl.col(column).filter(condition).n_unique().alias(alias)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    west, east, south, north = RELEASE_DOMAIN
    raw = pl.scan_csv(
        args.catalogue,
        schema_overrides={
            "lps53_member_tracklets": pl.String,
            "track_member_tracklets": pl.String,
        },
        try_parse_dates=False,
    )
    working = raw.with_columns(
        pl.col("time").cast(pl.String).str.to_datetime(strict=False).alias("_time"),
        (pl.col("position_source").cast(pl.String).str.to_lowercase() == "observed").alias("_observed"),
    ).with_columns(
        pl.col("_time").dt.month().alias("_month"),
        (
            pl.col("_observed")
            & pl.col("lon_detected").is_between(west, east)
            & pl.col("lat_detected").is_between(south, north)
        ).alias("_observed_in_domain"),
        (
            pl.col("_observed")
            & (pl.col("max_vort_smoothed") >= PHYSICAL_SUPPORT_PROXY["minimum_vorticity"])
            & (pl.col("pressure_deficit_hpa") >= PHYSICAL_SUPPORT_PROXY["minimum_pressure_deficit_hpa"])
        ).fill_null(False).alias("_physical_proxy"),
    ).with_columns(
        (
            pl.col("_observed_in_domain")
            & (pl.col("imd_category_raw") >= ROBUST_SUPPORT["minimum_category"])
            & (pl.col("max_vort_smoothed") >= ROBUST_SUPPORT["minimum_vorticity"])
            & (pl.col("pressure_deficit_hpa") >= ROBUST_SUPPORT["minimum_pressure_deficit_hpa"])
            & (pl.col("heat_low_score") <= ROBUST_SUPPORT["maximum_heat_low_score"])
        ).fill_null(False).alias("_robust_qualifying"),
        (
            pl.col("_observed_in_domain")
            & (pl.col("imd_category_raw") >= CURRENT_CORE["minimum_category"])
            & (pl.col("candidate_quality") >= CURRENT_CORE["minimum_candidate_quality"])
            & (pl.col("centre_score") >= CURRENT_CORE["minimum_centre_score"])
            & (pl.col("max_vort_smoothed") >= CURRENT_CORE["minimum_vorticity"])
            & (pl.col("pressure_deficit_hpa") >= CURRENT_CORE["minimum_pressure_deficit_hpa"])
            & (pl.col("heat_low_score") <= CURRENT_CORE["maximum_heat_low_score"])
        ).fill_null(False).alias("_current_qualifying"),
    )

    observed = pl.col("_observed")
    tracks = working.group_by("track_id").agg(
        pl.col("_time").min().alias("start_time"),
        pl.col("_time").max().alias("end_time"),
        pl.col("_time").filter(observed).min().alias("observed_start_time"),
        pl.col("_time").filter(observed).max().alias("observed_end_time"),
        pl.col("_time").filter(pl.col("_observed_in_domain")).min().alias("release_domain_entry_time"),
        pl.len().alias("rows"),
        count_where("_time", observed, "observed_positions"),
        count_where("_time", pl.col("_observed_in_domain"), "observed_positions_in_release_domain"),
        count_where("_time", pl.col("_current_qualifying"), "current_qualifying_positions"),
        count_where("_time", pl.col("_robust_qualifying"), "robust_qualifying_positions"),
        count_where("_time", pl.col("_physical_proxy"), "physical_proxy_positions"),
        pl.col("max_vort_smoothed").filter(observed).max().alias("maximum_vorticity"),
        pl.col("pressure_deficit_hpa").filter(observed).max().alias("maximum_pressure_deficit_hpa"),
        pl.col("max_wind").filter(observed).max().alias("maximum_raw_wind_ms"),
        pl.col("candidate_quality").filter(observed).max().alias("maximum_candidate_quality"),
        pl.col("centre_score").filter(observed).max().alias("maximum_centre_score"),
        pl.col("heat_low_score").filter(observed).min().alias("minimum_heat_low_score"),
        pl.col("imd_category_raw").filter(observed).max().alias("maximum_raw_category"),
        *[
            count_where(
                "_time",
                pl.col("_robust_qualifying") & pl.col("_month").is_in(months),
                f"robust_qualifying_positions_{season}",
            )
            for season, months in SEASON_MONTHS.items()
        ],
        *[
            count_where(
                "_time",
                pl.col("_physical_proxy") & pl.col("_month").is_in(months),
                f"physical_proxy_positions_{season}",
            )
            for season, months in SEASON_MONTHS.items()
        ],
    ).with_columns(
        (pl.col("observed_end_time") - pl.col("observed_start_time"))
        .dt.total_hours()
        .alias("observed_span_hours"),
        pl.col("observed_start_time").dt.year().alias("observed_entry_year"),
        pl.col("observed_start_time").dt.month().alias("observed_entry_month"),
        pl.col("release_domain_entry_time").dt.year().alias("release_domain_entry_year"),
        pl.col("release_domain_entry_time").dt.month().alias("release_domain_entry_month"),
    ).with_columns(
        (
            (pl.col("observed_span_hours") >= CURRENT_CORE["minimum_observed_span_hours"])
            & (pl.col("observed_positions") >= CURRENT_CORE["minimum_observed_positions"])
            & (pl.col("current_qualifying_positions") >= CURRENT_CORE["minimum_qualifying_positions"])
        ).alias("current_core_selected"),
        pl.sum_horizontal(
            "robust_qualifying_positions_winter",
            "robust_qualifying_positions_pre_monsoon",
            "robust_qualifying_positions_post_monsoon",
        ).alias("robust_qualifying_positions_off_monsoon"),
        pl.sum_horizontal(
            "physical_proxy_positions_winter",
            "physical_proxy_positions_pre_monsoon",
            "physical_proxy_positions_post_monsoon",
        ).alias("physical_proxy_positions_off_monsoon"),
    ).sort("track_id")
    tracks.sink_parquet(
        args.output,
        compression="zstd",
        compression_level=7,
        engine="streaming",
    )

    statistics = pl.scan_parquet(args.output).select(
        pl.len().alias("tracks"),
        pl.col("current_core_selected").sum().alias("current_core_tracks"),
        pl.col("observed_start_time").min().alias("first_observed_time"),
        pl.col("observed_end_time").max().alias("last_observed_time"),
    ).collect(engine="streaming").row(0, named=True)
    payload = {
        "schema": "lps-v5.6-allseason-parent-summary-v1",
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_domain": RELEASE_DOMAIN,
        "season_months": SEASON_MONTHS,
        "current_core": CURRENT_CORE,
        "robust_support": ROBUST_SUPPORT,
        "physical_support_proxy": PHYSICAL_SUPPORT_PROXY,
        "statistics": {
            key: value.isoformat() if hasattr(value, "isoformat") else int(value)
            for key, value in statistics.items()
        },
        "input": {"path": str(args.catalogue.resolve()), "sha256": sha256(args.catalogue)},
        "output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
    }
    args.summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
