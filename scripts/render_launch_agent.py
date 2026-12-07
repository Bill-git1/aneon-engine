#!/usr/bin/env python3
"""Render an optional user LaunchAgent for the single-session HTTP service."""

import argparse
import os
import plistlib
from pathlib import Path


LABEL = "io.github.billgit1.aneon-engine"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--volume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--context", type=int, default=6144)
    args = parser.parse_args()

    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    volume = args.volume.resolve(strict=True)
    if os.stat(volume).st_dev == os.stat("/").st_dev:
        parser.error("--volume is not a separate mounted filesystem")
    if not (repo / "scripts/run_aneon.sh").is_file() or not (repo / "build/aneon").is_file():
        parser.error("ANEon launcher or executable is missing")
    if not (model / "config.json").is_file():
        parser.error("model config.json is missing")
    if not 1 <= args.port <= 65535 or not 128 <= args.context <= 32768:
        parser.error("port or context value is out of range")
    cache = args.cache.resolve()
    if not cache.is_relative_to(volume):
        parser.error("cache must be on the required external volume")
    cache.mkdir(parents=True, exist_ok=True)
    spec = {
        "Label": LABEL,
        "ProgramArguments": [str(repo / "scripts/run_aneon.sh")],
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": {"PathState": {str(volume): True}},
        "ThrottleInterval": 120,
        "ProcessType": "Background",
        "EnvironmentVariables": {
            "ANEON_MODEL_DIR": str(model),
            "ANEON_DATA_DIR": str(cache),
            "ANEON_REQUIRED_VOLUME": str(volume),
            "ANEON_PORT": str(args.port),
            "ANEON_CONTEXT_TOKENS": str(args.context),
            "ANEON_LOG_TO_FILE": "1",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        plistlib.dump(spec, stream, sort_keys=False)
    os.chmod(args.output, 0o600)
    print(args.output)


if __name__ == "__main__":
    main()
