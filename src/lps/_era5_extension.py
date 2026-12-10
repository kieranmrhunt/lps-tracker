"""Reconstruct the September 2026 increment with the frozen ERA5 workers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import era5

# January extends the previous terminal block. September ends the new one.
_INTERVALS = {
    "2025": (*era5._annual_months("2025"), "202601"),
    "2026": era5._annual_months("2026"),
}


_CHECKPOINT = "lps_v5.6-era5-202601-202609-core-release-candidate.parquet"


def _link_extension(replay: era5._Replay, collection: Path, bridge_reference: dict) -> None:
    local = replay.root / "production/v5.5"
    run = local / "run"
    files = json.loads(collection.read_bytes())["files"]
    protocol = replay._protocol(collection)
    protocol["period"] = dict(first_year=2025, last_year=2026, first_month="202501",
                              last_month="202609", block_count=2)
    protocol["purpose"] = "Link through September 2026 with December 2024 as the first overlap month."
    protocol["scientific_policy"]["candidate_policy"] = "Use all detector candidates in the listed months."
    protocol["outputs"] = dict(catalogue="tracks/bridge.csv", summary="tracks/bridge-summary.json",
                               run_manifest="tracks/bridge-manifest.json")
    era5._write(local / "link_protocol.json", protocol)

    # The frozen prepare command requires all 1,032 historical months.
    # Its worker and merge commands accept this two-row task manifest.
    paths = {item["month"]: item["path"] for item in files}
    tasks = []
    for index, (year, interval) in enumerate(_INTERVALS.items()):
        block = run / "tasks" / year
        block.mkdir(parents=True)
        listing = block / "candidate_list.txt"
        listing.write_text("".join(f"{paths[m]}\n" for m in interval), encoding="utf-8")
        tasks.append(dict(task_id=index, core_year=year, first_month=interval[0], last_month=interval[-1],
                          month_count=len(interval), candidate_list=listing, candidate_list_sha256=era5._digest(listing),
                          task_dir=block, tracks=block / "tracks.csv"))
    with (run / "task_manifest.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)

    expected = {"2025": bridge_reference, "2026": replay.references["blocks"]["2026"]}
    for task in tasks:
        year = task["core_year"]
        era5._run(replay.root, era5._LINK, "worker", "--task-id", task["task_id"])
        era5._check_links(task["task_dir"], expected[year])


def _adapt_workers(root: Path) -> None:
    """Limit the private copy of the historical workers to the new analysis period."""
    # The diagnostic period includes December, as a track can cross New Year.
    changes = {
        era5._STAGE: {
            'lps_v5.6-era5-1940-2025"': 'lps_v5.6-era5-202601-202609"',
            "lps_v5.5-era5-1940-2025-parallel.csv": "whole-parents.csv",
            "task_id >= 1032": "task_id >= 10",
            "year = 1940 + task_id // 12": "year = 2025 + (task_id + 11) // 12",
            "month = task_id % 12 + 1": "month = (task_id + 11) % 12 + 1",
        },
        "production/v5.5/reclassify_calibrated_intensity.py": {
            "2025-12-31 23:00:00": "2026-09-30 23:00:00",
        },
        "enrich_lps531_catalogue.py": {
            'collection.get("month_count") != 1032': 'collection.get("month_count") != 22',
            "candidate_path(candidate_dir, 1940, 1)": "candidate_path(candidate_dir, 2024, 12)",
        },
    }
    for name, replacements in changes.items():
        path = root / name
        code = path.read_text(encoding="utf-8")
        for before, after in replacements.items():
            if code.count(before) != 1:
                raise ValueError(f"Unexpected period definition in {name}")
            code = code.replace(before, after)
        path.write_text(code, encoding="utf-8")


def _whole_parents(bridge: Path, target: Path) -> None:
    """Keep the original decimal strings and all December fixes of a crossing track."""
    with bridge.open("rb") as stream:
        header = next(stream, b"")
        if not header.startswith(b"track_id,time,"):
            raise ValueError("Expected the v5.6 linked track table")
        parents = set()
        for line in stream:
            track, timestamp, _ = line.split(b",", 2)
            if not track or not timestamp:
                raise ValueError("Missing track ID or time in the linked track table")
            if timestamp.startswith(b"2026-"):
                parents.add(track)
    if not parents:
        raise ValueError("No linked tracks in 2026")
    with bridge.open("rb") as stream, target.open("xb") as output:
        output.write(next(stream))
        output.writelines(line for line in stream if line.partition(b",")[0] in parents)


def reconstruct(replay: era5._Replay, reference: dict, original: Path) -> Path:
    """Repeat detection or read 22 candidate files, then process both annual blocks."""
    from_files = "candidates" in replay.config
    months = era5._MONTHS[-13:] + era5._JAN_SEP_2026
    # Saved candidates eliminate the need for weather before December 2025
    # except November precipitation for the rolling accumulations.
    replay.weather(months[-10:] if from_files else months)
    collection = replay._collection(not from_files, months)
    _link_extension(replay, collection, reference["overlap_2025"])
    replay._merge_links(historical=False)
    root = replay.root
    _whole_parents(root / "tracks/bridge.csv", root / "tracks/whole-parents.csv")
    _adapt_workers(root)
    (root / "production/v5.6/audit").mkdir(exist_ok=True)
    replay._classify("tracks/whole-parents.csv", contour_months=10)
    target = root / "increment/lps_v5.6-era5-202601-202609-core.parquet"
    return _write_increment(replay, reference, original, target)


def _write_increment(replay: era5._Replay, reference: dict, original: Path, target: Path) -> Path:
    """Write the public columns in checkpoint order, including the New Year event."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    schema = pq.read_schema(original)
    if len(schema) != 58 or schema.field("track_id").type != pa.int64():
        raise ValueError("Unexpected v5.6 public schema")
    rows = pd.read_parquet(replay.root / "tracks" / _CHECKPOINT, columns=schema.names)
    # Physical selection reserves IDs even for rejected events. The last
    # published ID therefore cannot supply the offset.
    offset = reference["track_id_offset"]
    if type(offset) is not int or offset < 1 or rows.empty or (rows["track_id"] < 0).any():
        raise ValueError("Invalid track IDs or offset")
    rows["track_id"] += offset
    table = pa.Table.from_pandas(rows, schema=schema, preserve_index=False, safe=True)
    table = table.replace_schema_metadata(None)
    if any(col.null_count or (pa.types.is_floating(col.type) and
                             not pc.all(pc.is_finite(col)).as_py()) for col in table.columns):
        raise ValueError("Missing or non-finite value in the public increment")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd", compression_level=6)
    return target
