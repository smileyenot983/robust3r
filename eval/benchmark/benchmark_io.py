"""Manifest and provenance I/O for reproducible Robust3R runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence


def _frame_label(view: Mapping[str, object]) -> str:
    label = view.get("label")
    if isinstance(label, (list, tuple)):
        if len(label) != 1:
            raise ValueError(f"Expected one scene per batch, got labels={label}")
        label = label[0]
    elif hasattr(label, "numel") and hasattr(label, "item"):
        if label.numel() != 1:
            raise ValueError("Expected one scalar frame label per view")
        label = label.item()
    if label is None:
        raise ValueError("Dataset view is missing a root-independent label")
    return str(label)


def make_manifest_entry(
    dataset: str, data_idx: int, batch: Sequence[Mapping[str, object]], num_views: int
):
    if len(batch) != num_views:
        raise ValueError(
            f"Manifest view-count mismatch for {dataset}[{data_idx}]: "
            f"expected {num_views}, got {len(batch)}"
        )
    return {
        "dataset": str(dataset),
        "data_idx": int(data_idx),
        "frame_labels": [_frame_label(view) for view in batch],
        "num_views": int(num_views),
    }


def write_manifest(entries: Iterable[Mapping[str, object]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda item: (str(item["dataset"]), int(item["data_idx"])))
    with path.open("w", encoding="utf-8") as handle:
        for entry in ordered:
            handle.write(json.dumps(dict(entry), sort_keys=True) + "\n")


def load_manifest(path: Optional[Path], selected_datasets: Sequence[str]):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    grouped: Dict[str, list] = defaultdict(list)
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            required = {"dataset", "data_idx", "frame_labels", "num_views"}
            missing = required - set(entry)
            if missing:
                raise ValueError(
                    f"Manifest line {line_number} is missing fields {sorted(missing)}"
                )
            key = (str(entry["dataset"]), int(entry["data_idx"]))
            if key in seen:
                raise ValueError(f"Duplicate manifest entry {key}")
            seen.add(key)
            grouped[key[0]].append(entry)
    selected = set(selected_datasets)
    unknown = sorted(set(grouped) - selected)
    missing_datasets = sorted(selected - set(grouped))
    if unknown:
        raise ValueError(f"Manifest contains unselected datasets: {unknown}")
    if missing_datasets:
        raise ValueError(f"Manifest has no entries for datasets: {missing_datasets}")
    for entries in grouped.values():
        entries.sort(key=lambda item: int(item["data_idx"]))
    return dict(grouped)


def manifest_indices(manifest, dataset: str, dataset_length: int):
    if manifest is None:
        return list(range(dataset_length))
    indices = [int(entry["data_idx"]) for entry in manifest[dataset]]
    invalid = [index for index in indices if index < 0 or index >= dataset_length]
    if invalid:
        raise ValueError(
            f"Manifest indices out of range for {dataset} (length={dataset_length}): {invalid}"
        )
    return indices


def validate_manifest_entry(actual, expected) -> None:
    for key in ("dataset", "data_idx", "num_views", "frame_labels"):
        if actual[key] != expected[key]:
            raise ValueError(
                f"Manifest mismatch for {actual['dataset']}[{actual['data_idx']}] "
                f"field {key}: actual={actual[key]!r}, expected={expected[key]!r}"
            )


def expected_manifest_lookup(manifest, dataset: str):
    if manifest is None:
        return {}
    return {int(entry["data_idx"]): entry for entry in manifest[dataset]}


def sha256_file(path: str) -> Optional[str]:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(repo_path: Path):
    try:
        revision = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo_path), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return revision, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def write_run_description(
    path: Path,
    *,
    args,
    datasets: Mapping[str, object],
    scenarios: Sequence[str],
    repo_path: Path,
    resolved_config: Optional[Mapping[str, object]] = None,
) -> None:
    revision, dirty = git_revision(repo_path)
    description = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "command": list(sys.argv),
        "datasets": datasets,
        "scenarios": list(scenarios),
        "checkpoint": args.weights,
        "checkpoint_sha256": sha256_file(args.weights),
        "precision": str(getattr(args, "precision", "fp32")),
        "git_commit": revision,
        "git_dirty": dirty,
        "seed": int(args.seed),
        "size": int(args.size),
        "num_views": int(args.num_views),
        "seq_length": int(args.seq_length),
    }
    if resolved_config is not None:
        description["resolved_config"] = dict(resolved_config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(description, handle, indent=2, sort_keys=True)
        handle.write("\n")
