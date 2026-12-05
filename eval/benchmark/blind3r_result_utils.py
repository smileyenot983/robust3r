"""Result-table helpers for eval/benchmark Blind3r robustness runs."""

from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set


BENCHMARK_NAME = "Blind3r-Robustness"
SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
RESULT_FIELDS = [
    "benchmark",
    "scope",
    "dataset",
    "data_idx",
    "frame_index",
    "scenario",
    "window",
    "scenario_family",
    "paper_split",
    "severity",
    "severity_index",
    "depth_density",
    "affected_fraction",
    "depth_lag",
    "camera_lag",
    "metric",
    "value",
    "precision",
    "checkpoint",
    "size",
    "seed",
]


def scenario_seed(base_seed: int, scenario: str, data_idx: int) -> int:
    """Stable seed independent of scenario ordering or selector choice."""
    scenario_id = int.from_bytes(
        hashlib.sha256(scenario.encode("utf-8")).digest()[:4], "little"
    )
    return int((int(base_seed) + scenario_id + int(data_idx) * 1009) % (2**31 - 1))


def sanitize_path_component(value: object, fallback: str = "unknown") -> str:
    safe = SAFE_NAME_PATTERN.sub("_", str(value)).strip("._-")
    return safe or fallback


def _json_ready(value):
    try:
        import numpy as np
        import torch
    except Exception:
        np = None
        torch = None

    if isinstance(value, Path):
        return str(value)
    if torch is not None and isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    return value


def write_rows(rows: Sequence[Mapping[str, object]], csv_path: Path, jsonl_path: Path) -> None:
    import csv

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RESULT_FIELDS)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({k: _json_ready(v) for k, v in row.items()}) + "\n")


def write_presentation_views(
    rows: Sequence[Mapping[str, object]],
    output_dir: Path,
    recovery_frame_rows: Sequence[Mapping[str, object]] = (),
) -> None:
    """Write compact, plot-ready subsets without discarding the full matrix."""
    import csv

    output_dir.mkdir(parents=True, exist_ok=True)
    clean_scenarios = {
        "rgb_only",
        "rgb_depth",
        "rgb_poseintr",
        "rgb_depth_poseintr",
    }
    robustness_scenarios = {
        "rgb_depth_poseintr",
        "rgb_wrong_depth_poseintr",
        "rgb_depth_wrong_poseintr",
        "rgb_depth_lag2_poseintr",
        "rgb_depth_poseintr_lag2",
        "rgb_depth_lag2_poseintr_lag2",
        "rgb2_no_rgb_depth_poseintr2",
    }
    depth_noise_scenarios = {
        "rgb_depth",
        "rgb_corrupt_depth_mild",
        "rgb_corrupt_depth_medium",
        "rgb_corrupt_depth_strong",
    }
    camera_noise_scenarios = {
        "rgb_poseintr",
        "rgb_corrupt_poseintr_mild",
        "rgb_corrupt_poseintr_medium",
        "rgb_corrupt_poseintr_strong",
    }
    views = {
        "paper_clean_metrics.csv": [
            row
            for row in rows
            if not row["window"]
            and row["scenario"] in clean_scenarios
            and row["metric"] in {"acc", "comp", "chamfer", "nc", "depth_abs_rel", "camera_ate"}
        ],
        "paper_robustness_metrics.csv": [
            row
            for row in rows
            if not row["window"]
            and row["scenario"] in robustness_scenarios
            and row["metric"] in {"acc", "comp", "chamfer", "nc"}
        ],
        "plot_sparse_depth.csv": [
            row
            for row in rows
            if not row["window"]
            and row["scenario_family"] == "sparse_depth"
            and row["metric"] in {"acc", "comp", "chamfer", "depth_abs_rel"}
        ],
        "plot_depth_noise.csv": [
            row
            for row in rows
            if not row["window"]
            and row["scenario"] in depth_noise_scenarios
            and row["metric"] in {"acc", "comp", "chamfer", "nc", "depth_abs_rel"}
        ],
        "plot_camera_noise.csv": [
            row
            for row in rows
            if not row["window"]
            and row["scenario"] in camera_noise_scenarios
            and row["metric"] in {"acc", "comp", "chamfer", "nc", "camera_ate"}
        ],
    }
    recovery_groups: Dict[tuple, Dict[str, object]] = {}
    for row in recovery_frame_rows:
        key = (row["dataset"], row["scenario"], row["frame_index"], row["metric"])
        group = recovery_groups.setdefault(
            key, {"template": dict(row), "sum": 0.0, "count": 0}
        )
        group["sum"] += float(row["value"])
        group["count"] += 1
    recovery_plot_rows = []
    for group in recovery_groups.values():
        row = group["template"]
        row["scope"] = "frame_aggregate"
        row["data_idx"] = ""
        row["value"] = group["sum"] / group["count"]
        recovery_plot_rows.append(row)
    views["plot_recovery.csv"] = recovery_plot_rows
    for filename, selected in views.items():
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            writer.writerows(selected)


def metric_rows(
    stats: Mapping[str, float],
    *,
    dataset: str,
    scenario: str,
    window: str,
    checkpoint: str,
    size: int,
    seed: int,
    metadata: Mapping[str, object] | None = None,
    scope: str = "aggregate",
    data_idx: int | str = "",
    frame_index: int | str = "",
) -> List[Dict[str, object]]:
    metadata = dict(metadata or {})
    rows = []
    for metric, value in sorted(stats.items()):
        if value is None:
            continue
        rows.append(
            {
                "benchmark": BENCHMARK_NAME,
                "scope": scope,
                "dataset": dataset,
                "data_idx": data_idx,
                "frame_index": frame_index,
                "scenario": scenario,
                "window": window,
                "scenario_family": metadata.get("scenario_family", ""),
                "paper_split": metadata.get("paper_split", ""),
                "severity": metadata.get("severity", ""),
                "severity_index": metadata.get("severity_index", ""),
                "depth_density": metadata.get("depth_density", ""),
                "affected_fraction": metadata.get("affected_fraction", ""),
                "depth_lag": metadata.get("depth_lag", ""),
                "camera_lag": metadata.get("camera_lag", ""),
                "metric": metric,
                "value": value,
                "precision": metadata.get("precision", ""),
                "checkpoint": checkpoint,
                "size": size,
                "seed": seed,
            }
        )
    return rows


def _resolve_save_scenarios(
    selector: str | Iterable[str] | None,
    scenarios: Sequence[str],
    *,
    option_name: str,
) -> Set[str]:
    if selector is None:
        return set()
    if isinstance(selector, str):
        value = selector.strip()
        if value.lower() in ("none", "null", "false", "0", ""):
            return set()
        if value.lower() == "all":
            return set(scenarios)
        names = [part.strip() for part in value.split(",") if part.strip()]
    else:
        names = [str(name).strip() for name in selector if str(name).strip()]
    unknown = sorted(set(names) - set(scenarios))
    if unknown:
        raise ValueError(
            f"Unknown --{option_name} entries: {unknown}. "
            f"Requested: {list(scenarios)}"
        )
    return set(names)


def resolve_ply_scenarios(
    selector: str | Iterable[str] | None, scenarios: Sequence[str]
) -> Set[str]:
    return _resolve_save_scenarios(
        selector, scenarios, option_name="save_ply_scenarios"
    )


def resolve_depth_scenarios(
    selector: str | Iterable[str] | None, scenarios: Sequence[str]
) -> Set[str]:
    return _resolve_save_scenarios(
        selector, scenarios, option_name="save_depth_scenarios"
    )


def ply_output_path(
    output_dir: Path,
    dataset: str,
    scenario: str,
    data_idx: int,
    sample_idx: int,
) -> Path:
    return (
        output_dir
        / "ply_clouds"
        / sanitize_path_component(dataset, "dataset")
        / sanitize_path_component(scenario, "scenario")
        / f"sample{data_idx}_{sample_idx}.ply"
    )


def depth_output_dir(
    output_dir: Path,
    dataset: str,
    scenario: str,
    data_idx: int,
    sample_idx: int,
) -> Path:
    return (
        output_dir
        / "depth_maps"
        / sanitize_path_component(dataset, "dataset")
        / sanitize_path_component(scenario, "scenario")
        / f"sample{data_idx}_{sample_idx}"
    )


def rgb_output_dir(
    output_dir: Path,
    dataset: str,
    data_idx: int,
    sample_idx: int,
) -> Path:
    return (
        output_dir
        / "rgb_images"
        / sanitize_path_component(dataset, "dataset")
        / f"sample{data_idx}_{sample_idx}"
    )
