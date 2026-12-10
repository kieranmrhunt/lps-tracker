"""Command-line entry point."""
import argparse
import json
from pathlib import Path
import sys

import yaml

from . import __version__, compare, inspect_inputs, plan, reproduce, track, verify
from .api import RECIPES
from .records import clean, dumps


def parser():
    p = argparse.ArgumentParser(prog="lps", description="Track low-pressure systems from gridded weather data.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    cmds = p.add_subparsers(dest="command", required=True)
    inspect = cmds.add_parser("inspect", help="Discover NetCDF fields and draft a YAML configuration")
    inspect.add_argument("files", nargs="+", help="Files or quoted glob patterns")
    inspect.add_argument("--write-config", type=Path, metavar="NEW.yml")
    cmds.add_parser("plan", help="Check a configuration without writing any files").add_argument("config")
    run = cmds.add_parser("track", help="Track a new dataset using a YAML or JSON configuration")
    run.add_argument("config")
    run.add_argument("--output", type=Path, required=True, help="New output directory")
    cmds.add_parser("recipes", help="List historical replays")
    replay = cmds.add_parser("reproduce", help="Run and check a historical recipe")
    replay.add_argument("recipe", choices=RECIPES)
    replay.add_argument("--inputs", required=True, help="YAML or JSON with local input paths")
    replay.add_argument("--output", type=Path, required=True, help="New output directory")
    check = cmds.add_parser("verify", help="Validate hashes of completed outputs")
    check.add_argument("directory")
    check.add_argument("--against", help="Compare all output bytes to another completed run")
    table = cmds.add_parser("compare", help="Compare CSV or Parquet values by row key")
    table.add_argument("expected")
    table.add_argument("actual")
    table.add_argument("--keys", nargs="+", required=True, metavar="COLUMN")
    table.add_argument("--columns", nargs="+", metavar="COLUMN")
    table.add_argument("--atol", type=float, default=0., help="Absolute tolerance for floating-point values")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in {"inspect", "plan"}:
            data = inspect_inputs(args.files) if args.command == "inspect" else plan(args.config)
            if args.command == "inspect" and args.write_config:
                with args.write_config.open("x", encoding="utf-8") as stream:
                    yaml.safe_dump(clean(data["config"]), stream, sort_keys=False)
            print(dumps(data), end="")
            return 0 if data["ready"] else 2
        if args.command == "compare":
            result = compare(args.expected, args.actual, keys=args.keys, columns=args.columns, atol=args.atol)
            print(dumps(result), end="")
            return 0 if result["equal"] else 1
        if args.command == "track":
            track(args.config, output=args.output)
            summary = json.loads((args.output / "summary.json").read_text())
            result = {key: summary[key] for key in ("candidate_count", "track_hours", "tracks", "tracks_24h")
                      if key in summary}
            result["output"] = args.output
        elif args.command == "reproduce":
            info = reproduce(args.recipe, args.inputs, output=args.output)
            result = {k: v for k, v in info.items() if isinstance(v, (int, bool, str, float))}
            result["output"] = args.output
        elif args.command == "recipes":
            result = RECIPES
        else:
            result = verify(args.directory, against=args.against)
        print(dumps(result), end="")
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError, yaml.YAMLError) as exc:
        print(f"lps: {exc}", file=sys.stderr)
        return 2
