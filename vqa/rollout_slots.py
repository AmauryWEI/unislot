#!/usr/bin/env python3
"""Roll out a trained SlotFormer past the end of CLEVRER videos.

Reads slots written by `vqa/extract_slots.py` ([T, K, F] per video), feeds the
last `history_len` frames to the frozen SlotFormer, predicts `--steps` future frames,
and saves the observed + predicted slots ([T + steps, K, F] per video) in the same format.
Predictive VQA questions read the end of this sequence.

For structured (UniSlot) states, appearance, position and scale are predicted as updates of
the previous state.

Example:
    python -m vqa.rollout_slots configs/slotformer/unislot/clevrer.yml \
        checkpoints/slotformer_unislot_clevrer.pth \
        --slots slots/unislot/validation.pkl --out slots/unislot/validation_rollout.pkl
"""

import argparse
import pathlib
import pickle

import numpy as np
from omegaconf import OmegaConf
import torch
import tqdm

from unislot import configuration
from unislot.modules.dynamics import SlotFormer
from vqa.wandb_utils import init_wandb
from unislot.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=pathlib.Path, help="SlotFormer config")
    parser.add_argument("checkpoint", type=pathlib.Path, help="SlotFormer checkpoint")
    parser.add_argument("--slots", type=pathlib.Path, required=True, help="Input .pkl from vqa/extract_slots.py")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output .pkl path")
    parser.add_argument("--steps", type=int, default=16, help="Future frames to predict (16 at stride 2 = 32 original frames)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=str(get_device()))
    parser.add_argument("--wandb", default="disabled", choices=["disabled", "online", "offline"])
    return parser.parse_args()


def build_predictor(config_path: pathlib.Path, checkpoint_path: pathlib.Path) -> SlotFormer:
    """Build the SlotFormer from its config and load its weights."""
    config = configuration.load_config(config_path, [])
    kwargs = OmegaConf.to_container(config.model.dynamics_predictor, resolve=True)
    kwargs.pop("name")
    model = SlotFormer(**kwargs)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint = checkpoint.get("state_dict", checkpoint)
    prefix = "dynamics_predictor."
    state_dict = {k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)}
    model.load_state_dict(state_dict)
    return model.eval()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    model = build_predictor(args.config, args.checkpoint)
    model = model.to(args.device)
    print(f"SlotFormer: structured={model.structured_state}, history={model.history_len}")

    with open(args.slots, "rb") as f:
        slots = pickle.load(f)
    meta = slots.pop("meta")
    names = sorted(slots)

    rolled = {}
    for start in tqdm.tqdm(range(0, len(names), args.batch_size), desc="Rolling out"):
        batch_names = names[start : start + args.batch_size]
        observed = torch.from_numpy(np.stack([slots[n] for n in batch_names])).float()  # [B, T, K, F]
        history = observed[:, -model.history_len :].to(args.device)
        future = model(history, rollout_len=args.steps)["next_state"]
        full = torch.cat([observed, future.float().cpu()], dim=1).to(torch.float16).numpy()
        for name, value in zip(batch_names, full):
            rolled[name] = value

    meta = {
        **meta,
        "rollout": {
            "config": str(args.config),
            "checkpoint": str(args.checkpoint),
            "steps": args.steps,
            "observed_frames": int(observed.shape[1]),
        },
        "shapes": sorted({v.shape for v in rolled.values()}),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"meta": meta, **rolled}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(rolled)} videos to {args.out} | shapes {meta['shapes']}")

    method, split = meta.get("method", "unknown"), meta.get("split", "unknown")
    wandb_run = init_wandb(
        args.wandb, name=f"rollout-{method}-{split}", job_type="rollout_slots", group=method,
        config={**{k: str(v) for k, v in vars(args).items()}, "history_len": model.history_len},
    )
    if wandb_run is not None:
        sample = np.stack(list(rolled.values())[:500]).astype(np.float32)  # [N, T + steps, K, F]
        observed_t = meta["rollout"]["observed_frames"]
        obs_change = np.abs(np.diff(sample[:, :observed_t], axis=1)).mean()
        pred_change = np.abs(np.diff(sample[:, observed_t - 1 :], axis=1)).mean()
        wandb_run.summary.update({
            "num_videos": len(rolled),
            "shape": str(meta["shapes"]),
            "nan": bool(np.isnan(sample).any()),
            "mean_abs_frame_change_observed": float(obs_change),
            "mean_abs_frame_change_predicted": float(pred_change),
        })
        wandb_run.finish()


if __name__ == "__main__":
    main()
