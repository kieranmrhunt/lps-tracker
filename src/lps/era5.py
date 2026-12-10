"""Relocatable replays of the v5.6 ERA5 production pipeline.

Every historical worker runs in a private directory using pinned package
resources. User input supplies data paths only, never commands or Python code.
"""

from __future__ import annotations

from collections.abc import Iterator
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from ._scratch import private_scratch

_RESOURCES = Path(__file__).parent / "resources" / "era5"
_REFERENCE_SHA256 = "44690a9f2cf986681549d8a256ce87164a60770a4140377c722152d12a5b9c5d"
_INPUTS_2026_SHA256 = "10c13a91a88be3aab3160c47047695753353d940d788f6de4129e7ed51d914f9"
_EXTENSION_SHA256 = "40dd9ef2db9e9d940c9a9516c72eba9a96507f558dc4f7d59062dd11c50c31d6"
_MONTHS = tuple(f"{year}{m:02d}" for year in range(1940, 2026) for m in range(1, 13))
_JAN_SEP_2026 = tuple(f"2026{m:02d}" for m in range(1, 10))
_WEATHER_MONTHS = _MONTHS + _JAN_SEP_2026 + ("202610",)
_PARTS = "parts_lps_v5.3.1_era5_1940_2025"
_DOMAIN = {
    "vorticity": "hourly_vorts_SA",
    "surface": "hourly_sfc_SA",
    "precipitation": "hourly_precip_SA",
    "auxiliary": "3hourly_pl_SA",
}
_STAGE = "production/v5.6/run_pipeline_stage.py"
_LINK = "production/v5.5/run_parallel_link.py"
_PREFIX = "tracks/lps_v5.5-era5-1940-2025-parallel"
_PARAMS = "params/lps_v5.4.2_liberal_poststitch_identity.json"


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: Path, expected: str) -> Path:
    actual = _digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path} (expected {expected}, got {actual})")
    return path


def _write(path: Path, data: dict) -> Path:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return path


def _bind(source: Path, target: Path) -> None:
    """Make only named, verified inputs visible to the historical code."""
    target.parent.mkdir(exist_ok=True, parents=True)
    target.symlink_to(source.resolve(strict=True))


def _run(root: Path, script: str, *args) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["POLARS_MAX_THREADS"] = env.get("POLARS_MAX_THREADS", "4")
    # Keep historical stdout away from the CLI's JSON. Preserve a log for
    # long runs and surface the tail even if temporary staging is cleaned up.
    log = root / "replay.log"
    with log.open("ab") as stream:
        command = [sys.executable, str(root / script), *map(str, args)]
        process = subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=stream)
    if process.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            message = stream.read().decode(errors="replace")
        raise RuntimeError(f"{script} exited with {process.returncode}\n{message}")


def _checked_qa(path: Path, schema: str) -> dict:
    data = json.loads(path.read_bytes())
    checks = data.get("checks")
    if (data.get("schema") != schema or data.get("status") != "pass"
            or not isinstance(checks, dict) or not checks
            or any(value is not True for value in checks.values())):
        raise ValueError(f"Expected complete passing checks for {schema} in {path}")
    return data


def _annual_months(year: str) -> tuple[str, ...]:
    if year == "2026":
        return ("202512", *_JAN_SEP_2026)
    if year not in {str(y) for y in range(1940, 2026)}:
        raise ValueError("link requires year from 1940 to 2026")
    start = _MONTHS.index(year + "01")
    return _MONTHS[max(0, start - 1):start + 13]


def _portable_rows(path: Path) -> Iterator[bytes]:
    """Retain every column but shorten source paths to relocatable filenames."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        header = next(rows, None)
        if not header or "source_file" not in header:
            raise ValueError(f"Missing source_file column in {path}")
        pos = header.index("source_file")
        writer.writerow(header)
        for row in rows:
            row[pos] = Path(row[pos]).name if row[pos] else ""
            writer.writerow(row)
            if buffer.tell() > 1024**2:
                yield buffer.getvalue().encode()
                buffer.seek(0)
                buffer.truncate()
        yield buffer.getvalue().encode()


def _track_digest(path: Path) -> str:
    h = hashlib.sha256()
    for chunk in _portable_rows(path):
        h.update(chunk)
    return h.hexdigest()


def _check_links(directory: Path, expected: dict) -> dict:
    for key, suffix in (("links", "csv"), ("summary", "json")):
        _verify(directory / f"{key}.{suffix}", expected[key])
    canonical = _track_digest(directory / "tracks.csv")
    if canonical != expected["canonical_tracks"]:
        raise ValueError(f"Linked positions differ from the frozen reference in {directory}")
    result = json.loads((directory / "summary.json").read_bytes())
    return {**result, "canonical_tracks_sha256": canonical, "links_sha256": expected["links"]}


class _Replay:
    def __init__(self, config: dict, output: Path, work: Path):
        self.config = config
        self.base = Path(config.get("_base", ".")).resolve()
        self.output = output
        self.root = work / "linking"
        self.detector = work / "detection"
        self.references = json.loads(_verify(_RESOURCES / "references.json", _REFERENCE_SHA256).read_bytes())
        self.inputs = self.references["inputs"]
        self.used = {}
        sources = _verify(_RESOURCES / "sources.json", self.references["sources"])
        for relative, source in json.loads(sources.read_bytes()).items():
            raw = (_RESOURCES / relative).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError(f"Frozen source changed in package: {relative}")
            target = work / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(raw)

    def path(self, key: str, relative: str = "", parent: str = "archive") -> Path:
        for field, suffix in ((key, ""), (parent, relative)):
            if field in self.config:
                value = self.config[field]
                if not isinstance(value, (str, Path)) or not str(value).strip():
                    raise ValueError(f"{field} must be a nonempty path")
                path = (self.base / Path(value).expanduser() / suffix).resolve()
                if not path.exists():
                    raise FileNotFoundError(f"Missing {key} input {path}")
                return path
        raise ValueError(f"Specify {key} or its parent directory {parent}")

    def checked(self, key: str) -> Path:
        entry = self.inputs[key]
        path = _verify(self.path(key, entry["path"]), entry["sha256"])
        self.used[key] = entry["sha256"]
        return path

    def package(self, source: Path, qa_path: Path, coverage_path: Path) -> dict:
        qa = _checked_qa(qa_path, "lps-v5.6-allseason-final-release-qa-v1")
        coverage = _checked_qa(coverage_path, "lps-v5.6-allseason-source-month-coverage-v2")
        if (coverage["analysis_period"]["calendar_months"] != len(_MONTHS)
                or qa["statistics"]["rows"] != 351810 or qa["statistics"]["events"] != 2115):
            raise ValueError("Unexpected ERA5 release period or event population")
        # Authenticate the original QA document first. The builder verifies the
        # checkpoint against its recorded SHA-256 and the relocated path below.
        qa["inputs"]["final"]["path"] = str(source)
        relocated = _write(self.root / "local-qa.json", qa)
        stage = self.root / "staged-release"
        _run(self.root, "production/v5.6/build_public_release.py",
             "--source", source, "--qa", relocated, "--output-dir", stage)
        for name, expected in self.references["outputs"].items():
            _verify(stage / name, expected)
        stage.rename(self.output / "public-release")
        return {"rows": 351810, "events": 2115, "columns": 58, "calendar_months": 1032,
                "public_sha256": self.references["outputs"],
                "qa_checks": len(qa["checks"]), "coverage_checks": len(coverage["checks"])}

    def extend(self, *, weather: bool = False) -> dict:
        """Reconstruct the September 2026 snapshot and check both output files."""
        import runpy

        reference = json.loads(_verify(_RESOURCES / "september-2026.json", _EXTENSION_SHA256).read_bytes())
        original = "lps_v5.6-era5-1940-2025-core.parquet"
        previous = self.path("catalogue", "production/v5.6/public-release/" + original)
        self.used["catalogue"] = self.references["outputs"][original]
        _verify(previous, self.used["catalogue"])
        if weather:
            from ._era5_extension import reconstruct

            increment = reconstruct(self, reference, previous)
        else:
            increment = self.path("increment", "increment/lps_v5.6-era5-202601-202609-core.parquet")
            self.used["increment"] = reference["increment_sha256"]
        _verify(increment, reference["increment_sha256"])

        import pyarrow as pa
        import pyarrow.parquet as pq

        # ParquetFile reads only the authenticated file, even under a Hive-style directory.
        old, new = (pq.ParquetFile(path).read(use_threads=False) for path in (previous, increment))
        if not old.schema.equals(new.schema) or len(old.schema) != 58:
            raise ValueError("Inconsistent ERA5 table schema")
        table = pa.concat_tables([old, new])
        if len(table) != reference["rows"] or len(table["track_id"].unique()) != reference["events"]:
            raise ValueError("Unexpected ERA5 event or position count")

        stage = self.root / "assembled"
        stage.mkdir()
        stem = "lps_v5.6-era5-1940-202609-core"
        parquet = stage / (stem + ".parquet")
        # Preserve the row groups of the v5.6 writer across the join.
        with pq.ParquetWriter(parquet, table.schema, compression="zstd", compression_level=6) as writer:
            for start in range(0, len(table), 65_536):
                writer.write_batch(table.slice(start, 65_536).combine_chunks().to_batches()[0])
        writer_module = runpy.run_path(str(self.root / "production/v5.5/build_public_release.py"))
        writer_module["write_csv_gzip"](parquet, stage / (stem + ".csv.gz"), overwrite=False)
        for name, expected in reference["outputs"].items():
            _verify(stage / name, expected)
        if weather:
            increment.parent.rename(self.output / "increment")
        stage.rename(self.output / reference["directory"])
        return {**reference, "extension_reference_sha256": _EXTENSION_SHA256}

    def validate(self) -> dict:
        """Repeat structural, retention, frequency and independent track checks."""
        coverage = self.checked("coverage")
        archived = json.loads(self.checked("qa").read_bytes())
        for key in ("checkpoint", "baseline", "baseline_internal", "imd_counts", "parent_selection",
                    "physical_selection", "ibtracs_ni", "ibtracs_wp"):
            _bind(self.checked(key), self.root / self.inputs[key]["path"])
        _run(self.root, _STAGE, "allseason_qa")
        qa = self.root / "production/v5.6/final_qa/final_release_qa.json"
        computed = json.loads(qa.read_bytes())
        for key in ("checks", "statistics", "frequency_calibration", "ibtracs_recall_225km",
                    "v551_observed_candidate_retention"):
            if computed[key] != archived[key]:
                raise ValueError(f"Historical and recalculated QA disagree for {key}")
        result = self.package(self.root / self.inputs["checkpoint"]["path"], qa, coverage)
        # Preserve computed checks while dropping scratch paths.
        for key, record in computed["inputs"].items():
            record["path"] = self.inputs["checkpoint" if key == "final" else key]["path"]
        computed["audit_outputs"] = {k: Path(v).name for k, v in computed["audit_outputs"].items()}
        qa.write_text(json.dumps(computed, indent=2) + "\n")
        qa.parent.rename(self.output / "final_qa")
        return result

    def release(self, classify: bool) -> dict:
        qa, coverage = self.checked("qa"), self.checked("coverage")
        if classify:
            contours = self.path("contours", "production/v5.6/closed_isobars")
            for month, expected in self.references["contours"].items():
                name = f"closed-isobars-{month}.parquet"
                _bind(_verify(contours / name, expected), self.root / "contours" / name)
            source = self.root / "reclassified.parquet"
            _run(self.root, "production/v5.6/reclassify_allseason_intensity.py",
                 "--input", self.checked("pre_intensity"), "--contour-dir", self.root / "contours",
                 "--output", source, "--summary", self.root / "classification.json")
            _verify(source, self.inputs["checkpoint"]["sha256"])
            classification = json.loads((self.root / "classification.json").read_bytes())
            classification["inputs"]["catalogue"]["path"] = self.inputs["pre_intensity"]["path"]
            classification["inputs"]["contour_directory"] = "production/v5.6/closed_isobars"
            classification["output"]["path"] = self.inputs["checkpoint"]["path"]
            _write(self.output / "classification.json", classification)
        else:
            source = self.checked("checkpoint")
        return self.package(source, qa, coverage)

    def add_2026_inputs(self) -> dict:
        """Keep the original 2025 link interval and its weather checksums intact."""
        path = _verify(_RESOURCES / "inputs-202609.json", _INPUTS_2026_SHA256)
        inputs = json.loads(path.read_bytes())
        self.references["months"].update(inputs["months"])
        self.references["blocks"]["2026"] = inputs["block"]
        for folder, files in inputs["weather"].items():
            self.references["weather"][folder].update(files)
        return {"source_status": inputs["source_status"], "inputs_2026_sha256": _INPUTS_2026_SHA256}

    def weather(self, months: tuple[str, ...]) -> None:
        _bind(self.checked("static"), self.root / self.inputs["static"]["path"])
        for key, folder in _DOMAIN.items():
            directory = self.path(key, folder, "weather")
            hashes = self.references["weather"][folder]
            wanted = list(months)
            if key == "precipitation" and months[0] != "194001":
                wanted.append(_WEATHER_MONTHS[_WEATHER_MONTHS.index(months[0]) - 1])
            if key == "auxiliary":
                wanted.append(_WEATHER_MONTHS[_WEATHER_MONTHS.index(months[-1]) + 1])
            for month in wanted:
                name = month + ".nc"
                _bind(_verify(directory / name, hashes[name]), self.root / "weather" / folder / name)
                self.used[f"{key}/{name}"] = hashes[name]

    def detect(self, month: str, target: Path, sample: bool = False) -> Path:
        script = "sample.py" if sample else "lps53_detect.py"
        _run(self.detector, script, month, "--quiet", "--out-dir", target,
             "--params", "params/lps_v5.3.1_frozen_control.json",
             "--vort-dir", self.root / "weather" / _DOMAIN["vorticity"],
             "--sfc-dir", self.root / "weather" / _DOMAIN["surface"],
             "--precip-dir", self.root / "weather" / _DOMAIN["precipitation"],
             "--aux-dir", self.root / "weather" / _DOMAIN["auxiliary"],
             "--static-file", self.root / self.inputs["static"]["path"])
        expected = self.references["sample"] if sample else self.references["months"][month]
        return _verify(target / f"candidates-{month}.csv", expected["sha256"])

    def candidates(self, month: str) -> Path:
        directory = self.path("candidates", _PARTS)
        expected = self.references["months"][month]["sha256"]
        self.used[f"candidates/{month}"] = expected
        return _verify(directory / f"candidates-{month}.csv", expected)

    def block(self, sample: bool) -> dict:
        if sample:
            self.weather(("194001",))
            paths = [self.detect("194001", self.root / "sample", True)]
            expected = self.references["sample"]
        else:
            year = str(self.config.get("year", ""))
            paths = [self.candidates(month) for month in _annual_months(year)]
            expected = self.references["blocks"][year]
        candidate_list = self.root / "candidates.txt"
        candidate_list.write_text("".join(f"{path}\n" for path in paths))
        block = self.root / "block"
        _run(self.root, "lps53_link.py", "--candidate-list", candidate_list, "--params", _PARAMS,
             "--tuning-light", "--out", block / "tracks.csv",
             "--summary-out", block / "summary.json", "--links-out", block / "links.csv",
             "--rejected-out", block / "rejected.csv")
        result = _check_links(block, expected)
        for name in ("tracks.csv", "rejected.csv"):
            with (self.output / name).open("xb") as stream:
                stream.writelines(_portable_rows(block / name))
        for name in ("links.csv", "summary.json"):
            (block / name).rename(self.output / name)
        if sample:
            paths[0].rename(self.output / paths[0].name)
        return result

    def _collection(self, regenerate: bool, months: tuple[str, ...] = _MONTHS) -> Path:
        """Build location-specific records only from authenticated candidate bytes."""
        records = []
        for month in months:
            if regenerate:
                path = self.detect(month, self.root / _PARTS)
            else:
                path = self.root / _PARTS / f"candidates-{month}.csv"
                _bind(self.candidates(month), path)
            expected = self.references["months"][month]
            manifest = _write(self.root / _PARTS / "manifests" / (month + ".json"), {
                "month": month, "candidate_file": str(path),
                "candidate_file_sha256": expected["sha256"], "rows": expected["rows"],
                "source": "detected" if regenerate else "verified_archive",
                "source_manifest_sha256": self.references["sources"],
                "references_sha256": _REFERENCE_SHA256,
            })
            records.append({
                "month": month, "path": str(path), "bytes": path.stat().st_size, **expected,
                "detector_manifest": str(manifest), "detector_manifest_sha256": _digest(manifest),
            })
        return _write(self.root / "tracks/lps_v5.3.json", {
            "schema": "lps-v5.3-candidate-collection-v2", "provenance_complete": True,
            "months": months, "month_count": len(records), "files": records,
            "candidate_rows": sum(row["rows"] for row in records),
            "candidate_bytes": sum(row["bytes"] for row in records),
        })

    def _protocol(self, collection: Path) -> dict:
        # Pin a run-specific protocol. The bundled original records the hash of
        # every calibration table. No external tables enter the frozen linker.
        original = _verify(_RESOURCES / "link_protocol.json",
                           self.references["freeze"]["link_protocol.json"])
        protocol = json.loads(original.read_bytes())
        local = self.root / "production/v5.5"
        (local / "original.json").write_bytes(original.read_bytes())
        protocol["development_evidence"] = {
            "original_protocol": {"path": "production/v5.5/original.json", "sha256": _digest(original)}
        }
        protocol["inputs"] = {
            "candidate_collection": {"path": "tracks/lps_v5.3.json", "sha256": _digest(collection)},
            "parameters": protocol["inputs"]["parameters"],
            "linker": protocol["inputs"]["linker"],
            "reconciler": protocol["inputs"]["reconciler"],
            "static_surface_fields": protocol["inputs"]["static_surface_fields"],
        }
        return protocol

    def _prepare_links(self, collection: Path) -> None:
        _write(self.root / "production/v5.5/link_protocol.json", self._protocol(collection))
        _run(self.root, _LINK, "prepare")

    def _link_all(self, collection: Path) -> None:
        self._prepare_links(collection)
        local = self.root / "production/v5.5"
        for task, year in enumerate(range(1940, 2026)):
            _run(self.root, _LINK, "worker", "--task-id", task)
            directory = local / "run" / "tasks" / str(year)
            _check_links(directory, self.references["blocks"][str(year)])
        self._merge_links(historical=True)

    def _merge_links(self, *, historical: bool) -> None:
        local = self.root / "production/v5.5"
        _run(self.root, _LINK, "merge")
        if historical:
            _run(self.root, "production/v5.6/audit_source_month_coverage.py")
        _run(self.root, "production/v5.4.1/collect_selected_stitches.py",
             "--run-dir", local / "run", "--out", local / "selected_stitches.csv",
             "--summary", local / "selected_stitches-summary.json")

    def full(self, regenerate: bool) -> dict:
        """Execute the complete two-pass all-season protocol serially, without a scheduler."""
        for key in ("baseline", "baseline_internal", "ibtracs_ni", "ibtracs_wp", "imd_counts"):
            _bind(self.checked(key), self.root / self.inputs[key]["path"])
        if not regenerate:
            self.path("candidates", _PARTS)
        self.weather(_MONTHS)
        self._link_all(self._collection(regenerate))
        prod = self.root / "production/v5.6"
        self._classify(_PREFIX + ".csv", len(_MONTHS))
        _run(self.root, _STAGE, "allseason_qa")
        return self.package(self.root / self.inputs["checkpoint"]["path"],
                            prod / "final_qa/final_release_qa.json", prod / "audit/source_month_coverage.json")

    def _classify(self, catalogue: str, contour_months: int) -> None:
        """Select, project and classify tracks using both passes of monthly diagnostics."""
        prod = self.root / "production/v5.6"
        _run(self.root, "production/v5.6/build_allseason_parent_summary.py",
             "--catalogue", catalogue, "--output", prod / "audit/allseason_parent_summary.parquet",
             "--summary", prod / "audit/allseason_parent_summary.json")
        for stage in ("core", "segment", "enrich", "project_initial", "partition_initial",
                      "physics_initial", "finalize_initial", "physical_gaps_initial", "reconcile",
                      "project", "row_ids", "partition", "physics", "wind", "finalize",
                      "wind_merge", "physical_gaps", "filter", "intensity", "closed_isobars",
                      "intensity_v551", "contemporaneous_audit"):
            if stage in {"physics_initial", "physics", "wind"}:
                prefix = "initial_" if stage == "physics_initial" else ""
                with (prod / f"{prefix}monthly_core_manifest.csv").open(newline="") as stream:
                    tasks = [int(row["task_id"]) for row in csv.DictReader(stream)]
                if not tasks or tasks != list(range(len(tasks))):
                    raise ValueError(f"Incomplete task list for {stage}")
            elif stage == "closed_isobars":
                tasks = range(contour_months)
            else:
                _run(self.root, _STAGE, stage)
                continue
            for task in tasks:
                _run(self.root, _STAGE, stage, "--task-id", task)

    def run(self, stage: str) -> dict:
        context = {}
        if (stage == "extend-weather"
                or (stage == "detect" and str(self.config.get("month")) in _JAN_SEP_2026)
                or (stage == "link" and str(self.config.get("year")) == "2026")):
            context = self.add_2026_inputs()
        if stage in {"release", "classify"}:
            result = self.release(stage == "classify")
        elif stage in {"extend-202609", "extend-weather"}:
            result = self.extend(weather=stage == "extend-weather")
        elif stage == "validate":
            result = self.validate()
        elif stage == "detect":
            month = str(self.config.get("month", ""))
            if month not in self.references["months"]:
                raise ValueError("detect requires month YYYYMM from 194001 to 202609")
            self.weather((month,))
            candidates = self.detect(month, self.root / "month")
            candidates.rename(self.output / candidates.name)
            result = {"month": month, **self.references["months"][month]}
        elif stage in {"sample", "link"}:
            result = self.block(stage == "sample")
            if stage == "link":
                result["core_year"] = int(self.config["year"])
            else:
                result["candidates_sha256"] = self.references["sample"]["sha256"]
        else:
            result = self.full(stage == "full")
        return {"recipe": "era5-v5.6", "stage": stage, "verified": True, **result, **context,
                "input_sha256": self.used, "sources_sha256": self.references["sources"],
                "references_sha256": _REFERENCE_SHA256}


def reproduce(config: dict, output: Path) -> dict:
    """Run one named ERA5 replay in a new directory. See docs/era5.md."""
    stage = config.get("stage", "release")
    fields = {
        "extend-202609": {"catalogue", "increment"},
        "extend-weather": {"catalogue", "weather", "static", "candidates", *_DOMAIN},
        "release": {"qa", "coverage", "checkpoint"},
        "validate": {"qa", "coverage", "checkpoint", "baseline", "baseline_internal", "imd_counts",
                     "parent_selection", "physical_selection", "ibtracs_ni", "ibtracs_wp"},
        "classify": {"qa", "coverage", "pre_intensity", "contours"},
        "detect": {"month", "weather", "static", *_DOMAIN},
        "sample": {"weather", "static", *_DOMAIN},
        "link": {"year", "candidates"},
        "full": {"weather", "static", *_DOMAIN, "baseline", "baseline_internal", "imd_counts",
                 "ibtracs_ni", "ibtracs_wp"},
    }
    fields["from_candidates"] = fields["full"] | {"candidates"}
    if not isinstance(stage, str) or stage not in fields:
        raise ValueError(f"Unknown ERA5 stage {stage!r}. Choose from {', '.join(fields)}")
    extra = set(config) - fields[stage] - {"recipe", "stage", "archive", "_base"}
    if extra:
        raise ValueError(f"Unexpected input for {stage}: {', '.join(sorted(map(str, extra)))}")
    output = Path(output).absolute()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    # Keep transient input links and NFS placeholders outside the output inventory.
    with private_scratch(output.parent, prefix=".era5-") as temp:
        return _Replay(config, output, temp).run(stage)
