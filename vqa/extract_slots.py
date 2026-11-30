#!/usr/bin/env python3
"""Extract per-frame slots of full CLEVRER videos for the VQA experiment.

Runs a trained object-centric model over every video of a CLEVRER split (full
64-frame sequences, no augmentation) and saves the slots to a pickle:

    {
        "meta": {"method": ..., "features": ["v:128", "p:2", "s:2", "z:1"], ...},
        "video_00000.mp4": np.ndarray[float16] of shape [T, K, F],
        ...
    }

Keys match `video_filename` in the CLEVRER question files. Feature layout:
    v: slot appearance / slot vector (always)
    p, s: position and scale (only for models with Invariant Slot Attention)
    z: slot activation (only for adaptive models)

Inference is deterministic: no stochastic slot sampling, gates by argmax
(same settings as the SlotFormer configs).

Example:
    python -m vqa.extract_slots configs/unislot/clevrer.yml \
        checkpoints/unislot_clevrer.pth --split validation --out slots/unislot/validation.pkl
"""

import argparse
import pathlib
import pickle
import time

import numpy as np
from omegaconf import OmegaConf
import torch
import tqdm

from unislot import configuration, data, models
from unislot.modules.video import LatentProcessor
from vqa.wandb_utils import init_wandb
from unislot.utils import get_device

NUM_VIDEOS = {"train": 10000, "validation": 5000}
SHARDS = {
    "train": "clevrer/clevrer-train-{000000..000312}.tar",
    "validation": "clevrer/clevrer-validation-{000000..000156}.tar",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=pathlib.Path, help="Config of the object-centric model")
    parser.add_argument("checkpoint", type=pathlib.Path, help="Checkpoint of the object-centric model")
    parser.add_argument("--split", choices=list(SHARDS), required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output .pkl path")
    parser.add_argument("--method", default=None, help="Method name stored in meta (default: config stem)")
    parser.add_argument("--shards", default=None, help="Override shard pattern (e.g. a subset for testing)")
    parser.add_argument("--num-videos", type=int, default=None, help="Number of videos in --shards")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=str(get_device()))
    parser.add_argument("--seed", type=int, default=0, help="Seed (VideoSAUR samples its initial slots)")
    parser.add_argument("--wandb", default="disabled", choices=["disabled", "online", "offline"])
    return parser.parse_args()


def prepare_config(args: argparse.Namespace):
    config = configuration.load_config(args.config, [])

    # Iterate over the requested split with the deterministic validation pipeline:
    # full videos, no chunks, no augmentation, only the video key.
    OmegaConf.update(config, "dataset.val_shards", args.shards or SHARDS[args.split])
    OmegaConf.update(config, "dataset.val_size", args.num_videos or NUM_VIDEOS[args.split])
    OmegaConf.update(config, "dataset.val_batch_size", args.batch_size)
    OmegaConf.update(config, "dataset.num_val_workers", args.num_workers)
    OmegaConf.update(config, "dataset.val_pipeline.use_chunks", False)
    # Depth is never used for the slots, but models with a depth loss read it when computing targets
    losses = config.model.get("losses") or {}
    needs_depth = any(loss.get("target_key") == "depth" for loss in losses.values())
    keys = list(config.dataset.val_pipeline.get("keys") or ["video"])  # transforms expect these keys
    if needs_depth and "depth" not in keys:
        keys.append("depth")
    OmegaConf.update(config, "dataset.val_pipeline.keys", keys)
    configuration.set_input_normalization(config)
    return config


class _SkipDecoder(torch.nn.Module):
    """Replaces the decoder: slots do not need to be decoded, and decoding every slot of
    every frame (e.g. 7 slots x 64 frames at 256 x 256 for spatial broadcast decoders)
    dominates memory and time."""

    def forward(self, *args, **kwargs):
        return {}


def build_model(config, checkpoint: pathlib.Path, device: str):
    model = models.build(config.model, config.optimizer, train_metrics=None, val_metrics=None)
    model.load_weights_from_checkpoint(str(checkpoint))
    model.decoder = _SkipDecoder()
    model = model.to(device).float().eval()

    # Deterministic inference: use the predicted mean (no sampling), gates by argmax
    for module in model.modules():
        if isinstance(module, LatentProcessor):
            module.stochastic = False
            module.sample_gates = False
    return model


def slot_features(outputs) -> tuple[torch.Tensor, list[str]]:
    """Concatenate [v; p; s; z] from the model outputs -> ([B, T, K, F], layout)."""
    processor = outputs["processor"]
    parts = [processor["state"]]
    layout = [f"v:{processor['state'].shape[-1]}"]

    # Non-ISA / non-adaptive models return None (or lists of None over time) for these entries
    corrector = processor.get("corrector") or {}
    if torch.is_tensor(corrector.get("s_pos")) and torch.is_tensor(corrector.get("s_scale")):
        parts += [corrector["s_pos"].squeeze(-2), corrector["s_scale"].squeeze(-2)]
        layout += ["p:2", "s:2"]

    if torch.is_tensor(processor.get("slots_keep_decision")):
        parts.append(processor["slots_keep_decision"])
        layout.append("z:1")

    return torch.cat(parts, dim=-1), layout


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    config = prepare_config(args)

    dataset = data.build(config.dataset)
    dataset.setup("validate")
    model = build_model(config, args.checkpoint, args.device)

    method = args.method or args.config.stem
    wandb_run = init_wandb(
        args.wandb, name=f"extract-{method}-{args.split}", job_type="extract_slots", group=method,
        config={k: str(v) for k, v in vars(args).items()},
    )

    slots, layout, t_start = {}, None, time.time()
    for batch_idx, batch in enumerate(tqdm.tqdm(dataset.val_dataloader(), desc=f"Extracting {args.split}")):
        if wandb_run is not None and batch_idx % 20 == 0:
            wandb_run.log({"videos_done": len(slots), "videos_per_sec": len(slots) / max(time.time() - t_start, 1e-6)})
        keys = batch.pop("__key__")
        padding = batch.get("batch_padding_mask")
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}

        features, layout = slot_features(model(batch))
        features = features.to(torch.float16).cpu().numpy()
        for i, key in enumerate(keys):
            if padding is not None and bool(padding[i]):
                continue  # dummy sample added to fill the last batch
            slots[f"video_{int(key):05d}.mp4"] = features[i]

    expected = args.num_videos or NUM_VIDEOS[args.split]
    if len(slots) != expected:
        print(f"Warning: extracted {len(slots)} videos, expected {expected}.")

    shapes = {v.shape for v in slots.values()}
    meta = {
        "method": args.method or args.config.stem,
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "features": layout,
        "shapes": sorted(shapes),
        "frame_stride": 2,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"meta": meta, **slots}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(slots)} videos to {args.out} | features {layout} | shapes {sorted(shapes)}")

    if wandb_run is not None:
        stacked = np.stack(list(slots.values())[:500]).astype(np.float32)  # statistics on a subset [N, T, K, F]
        summary = {
            "num_videos": len(slots),
            "expected_videos": expected,
            "features": ",".join(layout),
            "shape": str(sorted(shapes)),
            "minutes": (time.time() - t_start) / 60,
            "nan": bool(np.isnan(stacked).any()),
            "mean_abs_frame_change": float(np.abs(np.diff(stacked, axis=1)).mean()),
        }
        if layout[-1] == "z:1":
            summary["active_slots_per_frame"] = float(stacked[..., -1].sum(-1).mean())
        wandb_run.summary.update(summary)
        wandb_run.finish()


if __name__ == "__main__":
    main()
