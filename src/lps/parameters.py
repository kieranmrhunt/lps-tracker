"""Packaged and immutable on disk, returned as a fresh dict for each run."""
import hashlib
import json
from importlib.resources import files


def load_parameters():
    return json.loads(files("lps").joinpath("resources/parameters.json").read_bytes())


def parameter_sha256():
    return hashlib.sha256(files("lps").joinpath("resources/parameters.json").read_bytes()).hexdigest()
