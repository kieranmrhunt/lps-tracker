"""Content inventories for new, isolated run directories."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import zlib
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .parameters import parameter_sha256


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    return str(value)


def dumps(obj):
    return json.dumps(clean(obj), sort_keys=True, indent=2, allow_nan=False) + "\n"


def save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(dumps(obj))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(paths):
    return {str(f): {"bytes": f.stat().st_size, "sha256": digest(f)} for f in paths}


def dataset_inventory(dataset):
    """Identify normalized in-memory values without storing user arrays."""
    result = {}
    for name, array in dataset.variables.items():
        data = np.ascontiguousarray(array.values)
        result[name] = {"dimensions": list(array.dims), "shape": list(data.shape),
                        "dtype": data.dtype.str, "units": array.attrs.get("units"),
                        "sha256": hashlib.sha256(data.view("u1")).hexdigest()}
    return result


def _outputs(root):
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symbolic link {p}")
        if p.is_file() and p != root / "run.json":
            files[p.relative_to(root).as_posix()] = digest(p)
    return files


def environment():
    result = {"python": platform.python_version(), "platform": platform.platform(), "zlib": zlib.ZLIB_RUNTIME_VERSION}
    for name in ("numpy", "pandas", "scipy", "xarray", "netCDF4", "h5netcdf", "h5py",
                 "PyYAML", "eccodes", "eccodeslib", "pyarrow", "polars", "bottleneck", "pyproj"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return result


def finish(output, recipe, config, result):
    root = Path(__file__).resolve().parent
    code = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in {".py", ".json"}}
    files = _outputs(output)
    if not files:
        raise ValueError("Cannot certify an empty output")
    manifest = {"schema": 1, "version": __version__, "recipe": recipe, "status": "complete",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "config": {k: v for k, v in config.items() if not k.startswith("_")},
                "config_directory": config.get("_base", Path.cwd()),
                "environment": environment(), "code_sha256": code,
                "parameter_sha256": parameter_sha256(), "outputs": files, "result": result}
    path = output / "run.json"
    temporary = output / ".run.json.part"
    save(temporary, manifest)
    temporary.replace(path)
    return clean(result)


def _verified(output):
    root = Path(output)
    path = root / "run.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"No completed run manifest in {root}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema") != 1
            or manifest.get("status") != "complete" or not isinstance(manifest.get("outputs"), dict)
            or not isinstance(manifest.get("recipe"), str) or not manifest["recipe"]
            or not manifest["outputs"] or any(not isinstance(v, str) or len(v) != 64
                                               for v in manifest["outputs"].values())):
        raise ValueError(f"Invalid or incomplete run manifest in {root}")
    _compare(manifest["outputs"], _outputs(root), "Run integrity check")
    return manifest


def _compare(expected, actual, label):
    changed = sorted(k for k in set(expected) | set(actual) if k not in expected or k not in actual
                     or expected[k] != actual[k])
    if changed:
        raise ValueError(f"{label} failed for {len(changed)} file(s): {', '.join(changed[:10])}")


def verify(output, *, against=None):
    """Verify every output byte, optionally comparing two complete output inventories."""
    manifest = _verified(output)
    if against is not None:
        other = _verified(against)
        _compare(other["outputs"], manifest["outputs"], "Output comparison")
    return {"verified": True, "recipe": manifest["recipe"], "files": len(manifest["outputs"]),
            "against": str(against) if against is not None else None}
