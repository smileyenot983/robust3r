#!/usr/bin/env python3
"""Robust3R inference from RGB images and optional matched geometry inputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from eval.benchmark.export_prefix_maps import main


if __name__ == "__main__":
    raise SystemExit(main())
