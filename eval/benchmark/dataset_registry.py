"""Configuration-driven dataset construction for Robust3R."""

from __future__ import annotations

import importlib
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import yaml


ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
RESERVED_KWARGS = frozenset(
    {"ROOT", "root", "resolution", "frame_cutoff", "seq_length"}
)

RUN_DEFAULTS = {
    "model_name": "Blind3r",
    "checkpoint": "weights/checkpoint-best.pth",
    "model_update_type": "state_afg_img_ttt3r",
    "afg_tau": None,
    "afg_pose_tau": None,
    "output_root": "./eval_results/benchmark",
    "run_name": "prior_shift",
    "datasets": "all",
    "scenarios": "all",
    "size": 512,
    "num_views": 16,
    "seq_length": None,
    "icp_max_points": 200_000,
    "reconstruction_max_points": 1_000_000,
    "seed": 0,
    "max_batches": None,
    "amp": False,
    "fast_inference": False,
    "fully_recurrent": False,
    "revisit": 1,
    "precision": None,
    "manifest": None,
    "manifest_out": None,
    "save_rgb_images": False,
    "save_ply_scenarios": "none",
    "save_depth_scenarios": "none",
    "save_ply_num_samples": 1,
    "save_ply_confidence_threshold": None,
    "save_max_points": None,
}
RUN_ENVIRONMENT = {
    "model_name": "MODEL_NAME",
    "checkpoint": "CHECKPOINT",
    "model_update_type": "MODEL_UPDATE_TYPE",
    "afg_tau": "AFG_TAU",
    "afg_pose_tau": "AFG_POSE_TAU",
    "output_root": "OUTPUT_ROOT",
    "run_name": "RUN_NAME",
    "datasets": "DATASETS",
    "scenarios": "SCENARIOS",
    "size": "SIZE",
    "num_views": "NUM_VIEWS",
    "seq_length": "SEQ_LENGTH",
    "icp_max_points": "ICP_MAX_POINTS",
    "reconstruction_max_points": "RECONSTRUCTION_MAX_POINTS",
    "seed": "SEED",
    "max_batches": "MAX_BATCHES",
    "amp": "AMP",
    "fast_inference": "FAST_INFERENCE",
    "fully_recurrent": "FULLY_RECURRENT",
    "revisit": "REVISIT",
    "precision": "PRECISION",
    "manifest": "MANIFEST",
    "manifest_out": "MANIFEST_OUT",
    "save_rgb_images": "SAVE_RGB_IMAGES",
    "save_ply_scenarios": "SAVE_PLY_SCENARIOS",
    "save_depth_scenarios": "SAVE_DEPTH_SCENARIOS",
    "save_ply_num_samples": "SAVE_PLY_NUM_SAMPLES",
    "save_ply_confidence_threshold": "SAVE_PLY_CONFIDENCE_THRESHOLD",
    "save_max_points": "SAVE_MAX_POINTS",
}
RUN_STRING_KEYS = frozenset(
    {
        "model_name",
        "checkpoint",
        "output_root",
        "run_name",
        "datasets",
        "scenarios",
        "save_ply_scenarios",
        "save_depth_scenarios",
    }
)
RUN_OPTIONAL_PATH_KEYS = frozenset({"manifest", "manifest_out"})
RUN_OPTIONAL_FLOAT_KEYS = frozenset(
    {"afg_tau", "afg_pose_tau", "save_ply_confidence_threshold"}
)
RUN_BOOLEAN_KEYS = frozenset(
    {"amp", "fast_inference", "fully_recurrent", "save_rgb_images"}
)
SUPPORTED_PRECISIONS = ("fp32", "tf32", "bf16", "fp16")
SUPPORTED_MODEL_UPDATE_TYPES = frozenset(
    {
        "cut3r",
        "ttt3r",
        "state_afg_img_ttt3r",
        "state_afg_pose_ttt3r",
    }
)
RUN_INTEGER_KEYS = frozenset(
    {
        "size",
        "num_views",
        "seq_length",
        "icp_max_points",
        "reconstruction_max_points",
        "seed",
        "max_batches",
        "revisit",
        "save_ply_num_samples",
        "save_max_points",
    }
)
FRAME_SWEEP_KEYS = frozenset({"num_views", "seq_length"})


def _expand_environment(value):
    if isinstance(value, str):
        def replace(match):
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ValueError(f"Dataset config requires environment variable {name}")

        return ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


def _parse_bool(value, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"Run setting {name!r} must be a boolean, got {value!r}")


def _validate_run_settings(values: Mapping[str, object]) -> Dict[str, object]:
    unknown = sorted(set(values) - set(RUN_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown run settings: {unknown}")
    result = dict(values)
    for key in RUN_STRING_KEYS:
        if key in result and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f"Run setting {key!r} must be a non-empty string")
    for key in RUN_OPTIONAL_PATH_KEYS:
        if key in result and result[key] is not None and not isinstance(result[key], str):
            raise ValueError(f"Run setting {key!r} must be a string or null")
    model_update_type = result.get("model_update_type")
    if model_update_type is not None:
        if not isinstance(model_update_type, str) or model_update_type not in SUPPORTED_MODEL_UPDATE_TYPES:
            raise ValueError(
                "Run setting 'model_update_type' must be null or one of "
                f"{sorted(SUPPORTED_MODEL_UPDATE_TYPES)}, got {model_update_type!r}"
            )
    for key in RUN_OPTIONAL_FLOAT_KEYS:
        if key not in result or result[key] is None:
            continue
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)):
            raise ValueError(f"Run setting {key!r} must be numeric or null")
        result[key] = float(result[key])
    for key in RUN_INTEGER_KEYS:
        if key not in result or result[key] is None:
            continue
        candidates = (
            result[key]
            if key in FRAME_SWEEP_KEYS and isinstance(result[key], list)
            else [result[key]]
        )
        if not candidates:
            raise ValueError(f"Run setting {key!r} list cannot be empty")
        if any(
            isinstance(item, bool) or not isinstance(item, int)
            for item in candidates
        ):
            suffix = ", a list of integers," if key in FRAME_SWEEP_KEYS else ""
            raise ValueError(
                f"Run setting {key!r} must be an integer{suffix} or null"
            )
    for key in RUN_BOOLEAN_KEYS:
        if key in result:
            result[key] = _parse_bool(result[key], name=key)
    precision = result.get("precision")
    if precision is not None:
        if not isinstance(precision, str) or precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                "Run setting 'precision' must be null or one of "
                f"{list(SUPPORTED_PRECISIONS)}, got {precision!r}"
            )
    if "size" in result and result["size"] not in (224, 512):
        raise ValueError("Run setting 'size' must be 224 or 512")
    num_views_values = result.get("num_views", [])
    if not isinstance(num_views_values, list):
        num_views_values = [num_views_values]
    if any(value <= 0 for value in num_views_values):
        raise ValueError("Run setting 'num_views' must be positive")
    seq_length_values = result.get("seq_length", [])
    if seq_length_values is None:
        seq_length_values = []
    elif not isinstance(seq_length_values, list):
        seq_length_values = [seq_length_values]
    if any(value <= 0 for value in seq_length_values):
        raise ValueError("Run setting 'seq_length' must be positive or null")
    _resolve_frame_pairs(result)
    if "icp_max_points" in result and result["icp_max_points"] <= 0:
        raise ValueError("Run setting 'icp_max_points' must be positive")
    if (
        "reconstruction_max_points" in result
        and result["reconstruction_max_points"] <= 0
    ):
        raise ValueError("Run setting 'reconstruction_max_points' must be positive")
    if "max_batches" in result and result["max_batches"] is not None and result["max_batches"] <= 0:
        raise ValueError("Run setting 'max_batches' must be positive or null")
    if "revisit" in result and result["revisit"] <= 0:
        raise ValueError("Run setting 'revisit' must be positive")
    if "save_ply_num_samples" in result and result["save_ply_num_samples"] < 0:
        raise ValueError("Run setting 'save_ply_num_samples' cannot be negative")
    confidence_threshold = result.get("save_ply_confidence_threshold")
    if confidence_threshold is not None and (
        not math.isfinite(confidence_threshold) or confidence_threshold < 1.0
    ):
        raise ValueError(
            "Run setting 'save_ply_confidence_threshold' must be finite and "
            "at least 1.0, or null"
        )
    if (
        "save_max_points" in result
        and result["save_max_points"] is not None
        and result["save_max_points"] <= 0
    ):
        raise ValueError("Run setting 'save_max_points' must be positive or null")
    return result


def _resolve_frame_pairs(values: Mapping[str, object]):
    """Expand scalar/list frame settings into deterministic zipped pairs."""
    if values.get("num_views") is None:
        return []
    raw_num_views = values["num_views"]
    num_views = (
        list(raw_num_views) if isinstance(raw_num_views, list) else [raw_num_views]
    )
    raw_seq_length = values.get("seq_length")
    if raw_seq_length is None:
        seq_lengths = list(num_views)
    else:
        seq_lengths = (
            list(raw_seq_length)
            if isinstance(raw_seq_length, list)
            else [raw_seq_length]
        )
    pair_count = max(len(num_views), len(seq_lengths))
    if len(num_views) not in (1, pair_count) or len(seq_lengths) not in (
        1,
        pair_count,
    ):
        raise ValueError(
            "Run settings 'num_views' and 'seq_length' lists must have equal "
            "lengths; a scalar may be broadcast across the other list"
        )
    if len(num_views) == 1:
        num_views *= pair_count
    if len(seq_lengths) == 1:
        seq_lengths *= pair_count
    pairs = list(zip(num_views, seq_lengths))
    for num_views_value, seq_length_value in pairs:
        if seq_length_value > num_views_value:
            raise ValueError(
                "Run setting 'seq_length' cannot exceed 'num_views' in pair "
                f"({num_views_value}, {seq_length_value})"
            )
    return pairs


def load_benchmark_config(path: Path) -> Dict[str, object]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or config.get("version") not in (1, 2):
        raise ValueError("Benchmark config must be a mapping with version: 1 or 2")
    version = int(config["version"])
    allowed_top_level = {"version", "datasets"} if version == 1 else {"version", "run", "datasets"}
    unknown_top_level = sorted(set(config) - allowed_top_level)
    if unknown_top_level:
        raise ValueError(f"Unknown benchmark config sections: {unknown_top_level}")
    if version == 2:
        run = config.get("run", {})
        if not isinstance(run, dict):
            raise ValueError("Benchmark config run section must be a mapping")
        unknown_run = sorted(set(run) - set(RUN_DEFAULTS))
        if unknown_run:
            raise ValueError(f"Unknown run settings: {unknown_run}")
    else:
        config["run"] = {}
    datasets = config.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Dataset config must define a non-empty datasets mapping")
    resolved = _expand_environment(deepcopy(config))
    resolved["run"] = _validate_run_settings(resolved["run"])
    for name, entry in resolved["datasets"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset {name!r} must be a mapping")
        if not entry.get("target") or not entry.get("root"):
            raise ValueError(f"Dataset {name!r} requires target and root")
        unknown_entry = sorted(set(entry) - {"target", "root", "kwargs"})
        if unknown_entry:
            raise ValueError(f"Dataset {name!r} has unknown settings {unknown_entry}")
        kwargs = entry.get("kwargs", {})
        if not isinstance(kwargs, dict):
            raise ValueError(f"Dataset {name!r} kwargs must be a mapping")
        if "kf_every" in kwargs:
            raise ValueError(
                f"Dataset {name!r} uses removed setting 'kf_every'; configure "
                "run.num_views as the frame cutoff and run.seq_length as the "
                "model input length"
            )
        conflicts = sorted(set(kwargs) & RESERVED_KWARGS)
        if conflicts:
            raise ValueError(
                f"Dataset {name!r} cannot override global arguments {conflicts}"
            )
    return resolved


def load_dataset_config(path: Path) -> Dict[str, object]:
    """Backward-compatible alias for callers that only consume datasets."""
    return load_benchmark_config(path)


def _coerce_environment_value(key: str, value: str):
    if key in RUN_BOOLEAN_KEYS:
        return _parse_bool(value, name=key)
    if key in RUN_INTEGER_KEYS:
        if key in ("max_batches", "save_max_points") and value.strip().lower() in (
            "",
            "none",
            "null",
        ):
            return None
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"Environment setting {RUN_ENVIRONMENT[key]} must be an integer") from exc
    if key in RUN_OPTIONAL_FLOAT_KEYS:
        if value.strip().lower() in ("", "none", "null"):
            return None
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"Environment setting {RUN_ENVIRONMENT[key]} must be numeric") from exc
    if key == "model_update_type" and value.strip().lower() in ("", "none", "null"):
        return None
    if key == "precision" and value.strip().lower() in ("", "none", "null"):
        return None
    if key in RUN_OPTIONAL_PATH_KEYS and not value:
        return None
    return value


def resolve_run_sweep_settings(
    config: Mapping[str, object],
    environment: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, object]] = None,
) -> list[Dict[str, object]]:
    """Resolve zipped frame-pair runs with overrides > environment > YAML > built-ins."""
    environment = os.environ if environment is None else environment
    values = dict(RUN_DEFAULTS)
    values.update(config.get("run", {}))
    for key, env_name in RUN_ENVIRONMENT.items():
        if env_name in environment:
            values[key] = _coerce_environment_value(key, environment[env_name])
    if "OUTPUT_ROOT" not in environment and environment.get("WORKDIR"):
        values["output_root"] = str(
            Path(environment["WORKDIR"]) / "eval_results" / "benchmark"
        )
    if overrides:
        values.update({key: value for key, value in overrides.items() if value is not None})
    values = _validate_run_settings(values)
    pairs = _resolve_frame_pairs(values)
    if len(pairs) != len(set(pairs)):
        raise ValueError(
            f"Duplicate (num_views, seq_length) pairs are not allowed: {pairs}"
        )
    runs = []
    for num_views, seq_length in pairs:
        run = dict(values)
        run["num_views"] = num_views
        run["seq_length"] = seq_length
        runs.append(_validate_run_settings(run))
    return runs


def resolve_run_settings(
    config: Mapping[str, object],
    environment: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Resolve one scalar run; use ``resolve_run_sweep_settings`` for YAML lists."""
    runs = resolve_run_sweep_settings(
        config, environment=environment, overrides=overrides
    )
    if len(runs) != 1:
        raise ValueError(
            "Multiple (num_views, seq_length) pairs are configured; use the "
            "benchmark launcher or resolve_run_sweep_settings()"
        )
    return runs[0]


def derive_output_dir(
    run_settings: Mapping[str, object], explicit_output_dir: Optional[str] = None
) -> str:
    if explicit_output_dir:
        return str(explicit_output_dir)
    return str(
        Path(str(run_settings["output_root"]))
        / f"{run_settings['model_name']}_{run_settings['run_name']}"
    )


def parse_dataset_names(selector: str | Iterable[str], available: Sequence[str]):
    if isinstance(selector, str):
        value = selector.strip()
        names = list(available) if value.lower() in ("", "all") else [
            part.strip() for part in value.split(",") if part.strip()
        ]
    else:
        names = [str(name).strip() for name in selector if str(name).strip()]
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(f"Unknown datasets {unknown}; configured datasets: {list(available)}")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate dataset selections are not allowed: {names}")
    if not names:
        raise ValueError("At least one dataset must be selected")
    return names


def parse_root_overrides(values: Sequence[str], available: Sequence[str]):
    overrides = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset root override must be NAME=PATH, got {value!r}")
        name, root = (part.strip() for part in value.split("=", 1))
        if name not in available:
            raise ValueError(f"Root override references unknown dataset {name!r}")
        if name in overrides:
            raise ValueError(f"Duplicate root override for dataset {name!r}")
        if not root:
            raise ValueError(f"Dataset root override for {name!r} is empty")
        overrides[name] = root
    return overrides


def _import_target(path: str):
    module_name, separator, attribute = path.rpartition(".")
    if not separator:
        raise ValueError(f"Dataset target must be module.Class, got {path!r}")
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ImportError(f"Dataset target not found: {path}") from exc


def build_datasets(
    config: Mapping[str, object],
    selected_names: Sequence[str],
    root_overrides: Mapping[str, str],
    *,
    size: int,
    num_views: Optional[int],
    seq_length: Optional[int] = None,
    validate_roots: bool = True,
):
    """Build loaders; num_views=None selects across each full sequence."""
    if seq_length is None:
        seq_length = num_views
    if seq_length is None:
        raise ValueError("Full-sequence sampling requires an explicit seq_length")
    _validate_run_settings({
        "num_views": seq_length if num_views is None else num_views,
        "seq_length": seq_length,
    })
    if size == 512:
        resolution = (512, 384)
    elif size == 224:
        resolution = 224
    else:
        raise ValueError(f"Unsupported benchmark size {size}; expected 224 or 512")
    datasets = {}
    for name in selected_names:
        entry = config["datasets"][name]
        root = Path(root_overrides.get(name, entry["root"])).expanduser()
        if validate_roots and not root.is_dir():
            raise FileNotFoundError(f"Dataset root for {name!r} does not exist: {root}")
        dataset_class = _import_target(str(entry["target"]))
        kwargs = dict(entry.get("kwargs", {}))
        try:
            datasets[name] = dataset_class(
                ROOT=str(root),
                resolution=resolution,
                frame_cutoff=num_views,
                seq_length=seq_length,
                **kwargs,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to construct dataset {name!r}") from exc
    return datasets


def resolved_dataset_description(
    config: Mapping[str, object],
    selected_names: Sequence[str],
    root_overrides: Mapping[str, str],
):
    return {
        name: {
            **dict(config["datasets"][name]),
            "root": str(Path(root_overrides.get(name, config["datasets"][name]["root"])).expanduser()),
        }
        for name in selected_names
    }
