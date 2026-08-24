#!/usr/bin/env python3
"""Install a pinned router artifact without trusting mutable startup downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected = args.sha256.casefold()
    if len(expected) != 64:
        raise ValueError("--sha256 must be a 64-character SHA-256 digest")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "router-model.zip"
        with urlopen(args.url, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("downloaded router archive failed SHA-256 verification")
        shutil.unpack_archive(archive, args.output)
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = args.output / manifest.get("model_file", "model.onnx")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_hash != str(manifest.get("sha256", "")).casefold():
        raise ValueError("installed router model does not match its manifest")


if __name__ == "__main__":
    main()
