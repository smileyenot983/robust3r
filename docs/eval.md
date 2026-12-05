# Evaluation and benchmarking

The public evaluator is `eval/benchmark/`. It evaluates Robust3R reconstruction,
depth, and camera trajectories under the same selected frames and input scenario.
The default state update is image AFG + TTT3R (`state_afg_img_ttt3r`), matching
the published checkpoint. `--model-update-type cut3r` selects the CUT3R baseline
used in earlier comparisons; `--model-update-type ttt3r` selects TTT3R without AFG.
The runtime profiler accepts the same flag.
Run from the repository root:

```bash
bash eval/benchmark/run.sh --list-datasets
bash eval/benchmark/run.sh --list-scenarios

CHECKPOINT=weights/checkpoint_v64_afgimg.pth SEVEN_SCENES_ROOT=/data/7scenes \
  bash eval/benchmark/run.sh \
  --datasets 7scenes --scenarios input_modalities \
  --num-views 16 --seq-length 16 --precision fp32 \
  --output-dir eval_results/benchmark/example
```

`--dataset-root NAME=PATH` overrides roots directly. `--max-batches 1` limits a
smoke run. Save the first run's exact frames with `--manifest-out PATH` and reuse
that selection with `--manifest PATH`; keep the checkpoint, scenario, precision,
seed, and metric settings fixed. See the [benchmark README](../eval/benchmark/README.md)
for configuration, input formats, metrics, and output details.

For synthetic inference latency, throughput, and GPU memory profiling:

```bash
python eval/benchmark/profile_inference.py \
  --checkpoint weights/checkpoint_v64_afgimg.pth \
  --resolution 384 512 --num-views 16 --precision fp32
```

The profiler excludes dataset loading, quality metrics, and point-cloud export.
It does not replace the quality evaluation protocol.
