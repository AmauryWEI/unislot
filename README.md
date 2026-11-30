<div align="center">

# UniSlot

### Rethinking Object-Centric Representations for Video Dynamics

[Amaury Wei](https://scholar.google.com/citations?user=mSvGsL0AAAAJ), [Ismail Nejjar](https://scholar.google.com/citations?user=UWdDYtAAAAAJ), [Olga Fink](https://scholar.google.com/citations?user=eAcIoUgAAAAJ)

IMOS laboratory, EPFL (Switzerland)

<a href="https://www.epfl.ch/labs/imos/"><img src="assets/imos_logo.png" alt="IMOS laboratory" height="48"></a>
&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.epfl.ch/"><img src="assets/epfl_logo.svg" alt="EPFL" height="48"></a>

[![arXiv](https://img.shields.io/badge/arXiv-2606.23436-b31b1b.svg)](https://arxiv.org/abs/2606.23436)
[![Project page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://amaurywei.github.io/unislot/)

</div>

UniSlot learns object-centric video representations without supervision. Each slot is split into
appearance, position, scale and an activation gate; slots are grouped recurrently over time, decoded
in their own coordinate frame, and trained with temporal alignment, slot separation and monocular
depth pseudo-supervision (depth is only used during training). The resulting structured slots support
object tracking, dynamics prediction and visual question answering.

## Installation

We use [uv](https://docs.astral.sh/uv/). Tested on Linux (x86_64, CUDA 12.9) and macOS (Apple
Silicon, MPS), with Python 3.11.

```bash
git clone https://github.com/AmauryWEI/unislot.git
cd unislot
uv sync                  # creates .venv with all dependencies
uv sync --extra depth    # optional: Depth Anything 3, only needed to preprocess datasets with depth
```

Run commands with `uv run ...` or activate the environment with `source .venv/bin/activate`.

## Data

Datasets are stored as [WebDataset](https://github.com/webdataset/webdataset) shards. The download
scripts write the shards (and, unless `--no-depth` is passed, the Depth Anything 3 pseudo-depth used as
a training target) into `./data/<dataset>`. Set `UNISLOT_DATA_DIR` to read shards from another
directory.

```bash
uv sync --extra depth
uv run -m data.download_clevrer --split train ./data/clevrer
uv run -m data.download_movi --level c --split train ./data/movi_c   # --level a/b/c/e
uv run -m data.download_ytvis_2021 --split train ./data/ytvis2021
uv run -m data.download_ytvis_2019 --split train ./data/ytvis2019
uv run -m data.download_davis2017 --split validation ./data/davis2017
```

Run each command again with `--split validation` for the validation shards. See `--help` for options
(e.g. `--no-depth` for configs that do not use depth: `configs/unislot_nodepth/`, the ablations
built on them, and the baselines).

## Training and evaluation

```bash
# Train UniSlot with depth pseudo-supervision on YouTube-VIS 2021
uv run unislot-train configs/unislot/ytvis2021.yml --log-dir runs/ytvis2021

# Train UniSlot without depth on MOVi-C (shards with --no-depth suffice)
uv run unislot-train configs/unislot_nodepth/movic.yml --log-dir runs/movic_nodepth

# Evaluate a checkpoint on the validation set (ARI, FG-ARI, mBO, J&F; sequence and per-frame)
uv run unislot-eval configs/unislot_nodepth/movic.yml runs/movic_nodepth/checkpoints/step=200000.ckpt

# Measure inference speed, FLOPs and memory instead
uv run unislot-eval configs/unislot/ytvis2021.yml <checkpoint> --benchmark
```

- Training restarts from the last checkpoint in `--log-dir` when interrupted.
- `--compile` enables `torch.compile` (Linux with CUDA only).
- Weights & Biases logging is disabled by default; use `--wandb online` (or `offline`), with
  `--wandb-project` / `--wandb-entity`.
- The effective batch size is `NUM_GPUS x BATCH_SIZE_PER_GPU x ACCUMULATE_GRAD_BATCHES` (under
  `globals` in each config); lower `BATCH_SIZE_PER_GPU` and raise `ACCUMULATE_GRAD_BATCHES` to fit
  smaller GPUs. Validation runs on full-length videos.
- DAVIS 2017 is evaluation only: evaluate the YouTube-VIS 2021 checkpoint with
  `configs/unislot/davis2017.yml`.

### Configurations

Each experiment in the paper has a YAML config in `configs/`:

- `unislot/`: UniSlot on each dataset, and `unislot/ablations/` for the ablations;
- `unislot_nodepth/`: UniSlot without depth pseudo-supervision on each dataset;
- `slotformer/`: dynamics prediction on frozen slots (UniSlot and baselines);
- `baselines/`: the video and image-based baselines, following their official configurations.

Ablation configs start from another config with `base: <path>` and only list what changes.

### Object dynamics prediction

SlotFormer configs train a dynamics model on the slots of a frozen, trained object-centric model.
Set `model.load_weights` to the checkpoint of that model, then train and evaluate as above:

```bash
uv run unislot-train configs/slotformer/unislot/movic.yml --log-dir runs/slotformer_movic
```

### Visual question answering (CLEVRER)

```bash
# 1. CLEVRER question files
mkdir -p data/clevrer/questions
curl -L -o data/clevrer/questions/train.json https://data.csail.mit.edu/clevrer/questions/train.json
curl -L -o data/clevrer/questions/validation.json https://data.csail.mit.edu/clevrer/questions/validation.json

# 2. Extract slots of every video and roll them out with each method's SlotFormer
#    (checkpoint paths in vqa/run_pipeline.sh, or SLOT_CKPT_<METHOD> / SF_CKPT_<METHOD>)
bash vqa/run_pipeline.sh ./slots unislot

# 3. Train and evaluate the Aloe VQA model
uv run -m vqa.train vqa/configs/unislot.yml
```

## Pretrained models

Checkpoints will be released soon.

## Acknowledgements

This codebase builds on [VideoSAUR](https://github.com/martius-lab/videosaur) and
[SlotContrast](https://github.com/martius-lab/slotcontrast), and adapts code from
[SlotFormer](https://github.com/pairlab/SlotFormer), [SRL](https://github.com/hynnsk/SRL) and
[SlotCurri](https://github.com/wjun0830/SlotCurri). Pseudo-depth is computed with
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

This code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE): free for
noncommercial use, including research and teaching. For commercial use, please contact the author.

## Citation

```bibtex
@article{wei2026unislot,
  title   = {Rethinking Object-Centric Representations for Video Dynamics},
  author  = {Wei, Amaury and Nejjar, Ismail and Fink, Olga},
  journal = {arXiv preprint arXiv:2606.23436},
  year    = {2026}
}
```
