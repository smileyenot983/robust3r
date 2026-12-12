# Training and fine-tuning

The paper describes initialization from pretrained CUT3R, a depth encoder
initialized from RGB encoder blocks, and a curriculum of 4-, 16-, and 64-view
sequences. Training combines pointmap/confidence and pose supervision with
modality dropout and clean, noisy, sparse, and incorrect geometric priors.
The implementation uses AdamW with betas `(0.9, 0.95)`.

The exact sequence of training runs, restarts, and freezing choices that produced
the released checkpoint was not fully recovered. The paper reports 60 epochs;
the retained configurations below contain representative stage settings. They
are provided for fine-tuning and further training, without a claim that running
them consecutively reproduces the published model or paper scores.

## Fine-tuning the released checkpoint

Install the environment from the [installation guide](../INSTALL.md), prepare data following
[preprocess.md](preprocess.md), and run commands from the repository root.
Dataset roots in the training configs are subdirectories of `data_root`, which
defaults to `data/` and can be set with `ROBUST3R_DATA_ROOT=/path` or the Hydra
override `data_root=/path`. The example needs only `scannetpp_processed` and
`seven_scenes` under it (see `scannetpp_train` and `seven_test` in
[the 64-view config](../config/blind3r_depthenc_512_v64.yaml)); the full
configuration uses a larger mixture.

```bash
CUDA_VISIBLE_DEVICES=0 NUM_PROCESSES=1 \
  bash bash_scripts/train_robust3r.sh \
  --config-name blind3r_depthenc_512_v64 \
  pretrained=weights/checkpoint_v64_bcore1.pth resume=null \
  freeze_depth_encoder=True \
  'train_dataset="1000 @ ${scannetpp_train}"' \
  'test_dataset="100 @ ${seven_test}"' \
  num_views=4 num_test_views=4 batch_size=1 accum_iter=4 \
  epochs=10 lr=1e-6 exp_name=robust3r_finetune
```

`N @ Dataset(...)` samples N items per epoch. Adjust the sample counts, learning
rate, epochs, view count, and batch size for your data and compute budget. The
RGB encoder remains frozen by the retained model configuration. The example
also freezes the depth encoder, matching the saved release checkpoint;
`freeze_depth_encoder=False` explicitly enables depth-encoder adaptation.

Use `pretrained=...` to initialize a new fine-tuning run. The release checkpoint
does not contain optimizer/scaler state; use `resume=...` only with a full
training checkpoint saved by the trainer. Choose a new `exp_name` for a new run.
The configs initialize from `weights/checkpoint_v64_bcore1.pth` by default.

The retained training configs and the published `checkpoint_v64_bcore1.pth`
use `model_update_type=cut3r`. Image AFG + TTT3R is the inference/evaluation
default; to fine-tune with that update rule, pass
`model_update_type=state_afg_img_ttt3r` explicitly. To train with TTT3R without AFG, pass
`model_update_type=ttt3r`.

For a short training/validation check with the same data paths:

```bash
bash bash_scripts/train_robust3r.sh \
  pretrained=weights/checkpoint_v64_bcore1.pth resume=null \
  freeze_depth_encoder=True \
  'train_dataset="8 @ ${scannetpp_train}"' \
  'test_dataset="2 @ ${seven_test}"' \
  epochs=1 num_views=4 num_test_views=4 batch_size=1 accum_iter=1 \
  num_workers=0 seed=0 benchmark=False save_code=False save_pcd_num_batches=0 \
  exp_name=robust3r_smoke
```

This checks training and checkpoint saving. A small four-view, batch-size-one
run was verified on one NVIDIA A40; the full training schedule was not rerun.

## Retained training configurations

All three configs use 512-pixel inputs, weight decay `0.05`, mixed precision,
and the original training loaders and preprocessing.

| Config | Views | Epochs | Learning rate | Batch size per process | Gradient accumulation |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blind3r_depthenc_512_v4` | 4 | 20 | `2e-6` | 16 | 1 |
| `blind3r_depthenc_512_v16` | 16 | 20 | `3e-6` | 4 | 4 |
| `blind3r_depthenc_512_v64` | 64 | 10 | `1e-6` | 4 | 4 |

For a new curriculum experiment, start the 4-view stage from compatible CUT3R
weights and initialize each later stage from your own preceding checkpoint.
New prior/depth modules are initialized by the model's checkpoint-loading code.
Set initialization paths, dataset roots, and freezing choices explicitly for
each stage. The YAMLs expose modality dropout, structured missing modalities,
pose drift, depth noise/scale bias, and depth sparsification; these are the
settings used by the retained code and may differ from the paper's description.

The full mixture includes Waymo, Co3D, ScanNet++, ARKitScenes, DL3DV, WildRGBD,
ScanNet, MegaDepth, TartanAir, BlendedMVS, Hypersim, and MapFree. Select only
prepared datasets in `train_dataset`; unused dataset roots need not be present.

The Bash launcher forwards Hydra options unchanged. `PYTHON` selects an
interpreter, `MAIN_PROCESS_PORT` selects the distributed launcher port, and
`DRY_RUN=1` prints the command without starting training.

## Outputs

Checkpoints and JSON-line loss logs are written under `checkpoints/<exp_name>/`.
`output_dir`, `logdir`, and `hydra.run.dir` override the destinations. Trackio
0.8.1 uses `TRACKIO_DIR` for local storage and is initialized by the existing
trainer even with `wandb_logger=False`. Gaussian-rendered image logging is
optional and requires gsplat; normal training and validation do not import it.
