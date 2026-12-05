#!/usr/bin/env python3
"""Deterministic Blind3r inference microbenchmark.

This intentionally measures synthetic, already-defined workloads. Dataset I/O,
quality metrics, and visualization remain in ``eval/benchmark/launch.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

import torch

from dust3r.architectures.Blind3r import Blind3r
from dust3r.inference import (
    INFERENCE_PRECISIONS,
    annotate_blind3r_prior_presence,
    fast_inference_context,
    inference_precision_context,
)
from dust3r.utils.device import to_cpu
from eval.benchmark.adapters import (
    SUPPORTED_MODEL_UPDATE_TYPES,
    apply_model_runtime_overrides,
)
from eval.benchmark.dataset_registry import RUN_DEFAULTS


SCENARIOS = ("all_geometry", "rgb_only", "no_rgb_depth", "interleaved")
BYTES_PER_GB = 1024**3


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_trials(values_ms: Sequence[float], num_views: int) -> Dict[str, float]:
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")
    median_ms = statistics.median(values_ms)
    return {
        "median_ms": float(median_ms),
        "p90_ms": float(percentile(values_ms, 0.90)),
        "min_ms": float(min(values_ms)),
        "max_ms": float(max(values_ms)),
        "ms_per_frame": float(median_ms / num_views),
        "fps": float(1000.0 * num_views / median_ms),
    }


def _scenario_presence(scenario: str, view_index: int):
    if scenario == "all_geometry":
        return True, True, True, True
    if scenario == "rgb_only":
        return True, False, False, False
    if scenario == "no_rgb_depth":
        return False, False, False, True
    if scenario == "interleaved":
        if view_index % 4 < 2:
            return True, False, False, False
        return False, True, True, True
    raise ValueError(f"unsupported scenario={scenario!r}; expected one of {SCENARIOS}")


def build_synthetic_views(
    *,
    scenario: str,
    batch_size: int,
    num_views: int,
    height: int,
    width: int,
    seed: int,
) -> list[dict]:
    if batch_size <= 0 or num_views <= 0 or height <= 0 or width <= 0:
        raise ValueError("batch size, view count, height, and width must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    focal = float(max(height, width)) * 0.8
    intrinsics = torch.tensor(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).unsqueeze(0).repeat(batch_size, 1, 1)

    views = []
    for view_index in range(num_views):
        img_present, pose_present, intrinsics_present, depth_present = (
            _scenario_presence(scenario, view_index)
        )
        image = torch.randn(
            batch_size, 3, height, width, generator=generator, dtype=torch.float32
        )
        depth = 1.0 + 0.1 * torch.rand(
            batch_size, height, width, generator=generator, dtype=torch.float32
        )
        pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
        pose[:, 0, 3] = view_index * 0.05
        bool_tensor = lambda value: torch.full(
            (batch_size,), bool(value), dtype=torch.bool
        )
        views.append(
            {
                "img": image,
                "true_shape": torch.tensor(
                    [[height, width]], dtype=torch.long
                ).repeat(batch_size, 1),
                "img_mask": bool_tensor(img_present),
                "ray_mask": bool_tensor(False),
                "camera_pose": pose.clone(),
                "camera_pose_noised": pose,
                "camera_intrinsics": intrinsics.clone(),
                "camera_intrinsics_noised": intrinsics.clone(),
                "depthmap": depth.clone(),
                "depthmap_noised": depth,
                "pose_present": bool_tensor(pose_present),
                "intrinsics_present": bool_tensor(intrinsics_present),
                "depth_present": bool_tensor(depth_present),
                "is_metric": bool_tensor(True),
                "update": bool_tensor(True),
                "reset": bool_tensor(False),
                "idx": view_index,
                "instance": str(view_index),
            }
        )
    annotate_blind3r_prior_presence(views)
    return views


def clone_views(views: Sequence[dict]) -> list[dict]:
    cloned = []
    for view in views:
        cloned.append(
            {
                key: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
                for key, value in view.items()
            }
        )
    return cloned


def move_views(views: Sequence[dict], device) -> list[dict]:
    moved = clone_views(views)
    for view in moved:
        for key, value in list(view.items()):
            if isinstance(value, torch.Tensor):
                view[key] = value.to(device)
    return moved


def synchronize(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class PhaseProfiler:
    """Accumulate phase durations without synchronizing inside model phases."""

    def __init__(self, device):
        self.device = torch.device(device)
        self._events = defaultdict(list)
        self._cpu_ms = defaultdict(float)

    @contextmanager
    def phase(self, name):
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._events[name].append((start, end))
        else:
            start_time = time.perf_counter()
            try:
                yield
            finally:
                self._cpu_ms[name] += (time.perf_counter() - start_time) * 1000.0

    def milliseconds(self) -> Dict[str, float]:
        if self.device.type == "cuda":
            return {
                name: float(sum(start.elapsed_time(end) for start, end in pairs))
                for name, pairs in self._events.items()
            }
        return dict(self._cpu_ms)


def _timed_model_forward(model, views, device):
    if torch.device(device).type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = model(views)
        end.record()
        synchronize(device)
        return output, float(start.elapsed_time(end))
    start_time = time.perf_counter()
    output = model(views)
    return output, float((time.perf_counter() - start_time) * 1000.0)


def _vram_metrics(device) -> Dict[str, float]:
    if torch.device(device).type != "cuda":
        return {}
    return {
        "peak_allocated_gb": float(torch.cuda.max_memory_allocated(device) / BYTES_PER_GB),
        "peak_reserved_gb": float(torch.cuda.max_memory_reserved(device) / BYTES_PER_GB),
    }


def measure_workload(
    *,
    model,
    cpu_views,
    device,
    precision: str,
    warmups: int,
    repetitions: int,
    return_cpu: bool,
    profile_phases: bool,
):
    device = torch.device(device)
    gpu_views = move_views(cpu_views, device)
    raw_model = model.module if hasattr(model, "module") else model
    model_trials = []
    e2e_trials = []
    phase_trials = defaultdict(list)

    with torch.inference_mode(), fast_inference_context(model), inference_precision_context(
        precision, device
    ):
        for _ in range(warmups):
            model(gpu_views)
        synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repetitions):
            _, elapsed_ms = _timed_model_forward(model, gpu_views, device)
            model_trials.append(elapsed_ms)
        model_vram = _vram_metrics(device)

        if profile_phases:
            for _ in range(min(repetitions, 3)):
                profiler = PhaseProfiler(device)
                raw_model.inference_phase_profiler = profiler
                try:
                    _timed_model_forward(model, gpu_views, device)
                finally:
                    raw_model.inference_phase_profiler = None
                for name, elapsed_ms in profiler.milliseconds().items():
                    phase_trials[name].append(elapsed_ms)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repetitions):
            synchronize(device)
            start_time = time.perf_counter()
            trial_views = move_views(cpu_views, device)
            output = model(trial_views)
            if return_cpu:
                to_cpu({"views": output.views, "pred": output.ress})
            synchronize(device)
            e2e_trials.append((time.perf_counter() - start_time) * 1000.0)
        e2e_vram = _vram_metrics(device)

    return {
        "model": {
            "raw_ms": model_trials,
            "summary": summarize_trials(model_trials, len(cpu_views)),
            "vram": model_vram,
        },
        "end_to_end": {
            "includes_device_to_host": bool(return_cpu),
            "raw_ms": e2e_trials,
            "summary": summarize_trials(e2e_trials, len(cpu_views)),
            "vram": e2e_vram,
        },
        "phases": {
            name: {
                "raw_ms": values,
                "summary": summarize_trials(values, len(cpu_views)),
            }
            for name, values in sorted(phase_trials.items())
        },
    }


def operator_profile(model, views, device, precision, trace_path=None, row_limit=30):
    device = torch.device(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.inference_mode(), fast_inference_context(model), inference_precision_context(
        precision, device
    ):
        with torch.profiler.profile(activities=activities) as profiler:
            model(views)
        synchronize(device)
    if trace_path is not None:
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(trace_path))
    sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    return profiler.key_averages().table(sort_by=sort_key, row_limit=row_limit)


def hardware_metadata(device) -> dict:
    device = torch.device(device)
    metadata = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            {
                "gpu": properties.name,
                "gpu_memory_gb": properties.total_memory / BYTES_PER_GB,
                "cudnn": torch.backends.cudnn.version(),
            }
        )
    return metadata


def default_output_path(checkpoint: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("eval_results/inference_profiles") / f"{Path(checkpoint).stem}_{timestamp}.json"


def get_args_parser():
    parser = argparse.ArgumentParser("Blind3r deterministic inference profiler")
    parser.add_argument("--checkpoint", "--weights", required=True)
    parser.add_argument(
        "--model-update-type",
        choices=sorted(SUPPORTED_MODEL_UPDATE_TYPES),
        default=RUN_DEFAULTS["model_update_type"],
        help="recurrent-state update strategy (default: %(default)s)",
    )
    parser.add_argument("--resolution", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"), default=(224, 224))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-views", type=int, default=16)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", nargs="+", choices=SCENARIOS, default=["all_geometry"])
    parser.add_argument("--precision", nargs="+", choices=INFERENCE_PRECISIONS, default=["fp32", "tf32"])
    parser.add_argument("--return-cpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile-phases", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--operator-profile", action="store_true")
    parser.add_argument("--profile-row-limit", type=int, default=30)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(args=None):
    args = get_args_parser().parse_args(args)
    if args.warmups < 0 or args.repetitions <= 0:
        raise ValueError("warmups must be non-negative and repetitions must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU", file=sys.stderr)
        device = torch.device("cpu")

    model = Blind3r.from_pretrained(args.checkpoint)
    apply_model_runtime_overrides(model, model_update_type=args.model_update_type)
    model = model.to(device).eval()
    result = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model_settings": {
            "model_update_type": model.model_update_type,
            "afg_tau": float(model.afg_tau),
            "afg_pose_tau": float(model.afg_pose_tau),
        },
        "hardware": hardware_metadata(device),
        "workload": {
            "resolution": list(args.resolution),
            "batch_size": args.batch_size,
            "num_views": args.num_views,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "seed": args.seed,
            "return_cpu": args.return_cpu,
        },
        "runs": [],
    }

    for scenario in args.scenario:
        cpu_views = build_synthetic_views(
            scenario=scenario,
            batch_size=args.batch_size,
            num_views=args.num_views,
            height=args.resolution[0],
            width=args.resolution[1],
            seed=args.seed,
        )
        for precision in args.precision:
            print(f"Profiling scenario={scenario} precision={precision}", flush=True)
            measurements = measure_workload(
                model=model,
                cpu_views=cpu_views,
                device=device,
                precision=precision,
                warmups=args.warmups,
                repetitions=args.repetitions,
                return_cpu=args.return_cpu,
                profile_phases=args.profile_phases,
            )
            run = {"scenario": scenario, "precision": precision, **measurements}
            if args.operator_profile:
                profile_views = move_views(cpu_views, device)
                run["operator_profile"] = operator_profile(
                    model,
                    profile_views,
                    device,
                    precision,
                    trace_path=args.trace,
                    row_limit=args.profile_row_limit,
                )
                print(run["operator_profile"])
            result["runs"].append(run)
            summary = measurements["model"]["summary"]
            print(
                f"  model median={summary['median_ms']:.2f} ms "
                f"p90={summary['p90_ms']:.2f} ms fps={summary['fps']:.2f}",
                flush=True,
            )

    output_path = args.output or default_output_path(args.checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    return result


if __name__ == "__main__":
    main()
