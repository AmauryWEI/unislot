#!/usr/bin/env python3
"""Evaluate a trained Aloe VQA checkpoint on CLEVRER.

Rebuilds the model and the evaluation set from the config stored in the checkpoint, so only the
data paths need to be given. Writes all metrics (per-question and per-choice accuracy per question
type) to a JSON file.

Usage:
    python -m vqa.evaluate <run_dir>/last.pt --out results/videosaur.json [key=value ...]
    (overrides as in vqa.train, e.g. slots_dir=/data/vqa_slots question_dir=/data/clevrer/questions)
"""

import argparse
import json
import pathlib

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from vqa.dataset import clevrer_collate_fn
from vqa.model import CLEVRERAloe
from vqa.train import build_dataset, evaluate
from unislot.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("overrides", nargs="*", help="Config overrides (OmegaConf dotlist)")
    args = parser.parse_intermixed_args()  # overrides may come after the options

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = OmegaConf.merge(OmegaConf.create(ckpt["config"]), OmegaConf.from_dotlist(args.overrides))
    device = get_device()
    amp_dtype = torch.bfloat16 if (config.amp and device.type == "cuda") else None

    val_set = build_dataset(config, config.eval_split, train=False)
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=clevrer_collate_fn,
                        num_workers=config.num_workers, pin_memory=device.type == "cuda")
    example = val_set[0]["video_emb"]
    model = CLEVRERAloe(
        vision_dim=example.shape[-1], num_slots=example.shape[1], n_sample_frames=config.n_sample_frames,
        max_question_len=config.max_question_len, max_choice_len=config.max_choice_len, **config.model,
    ).to(device)
    model.load_state_dict(ckpt["model"])

    results = evaluate(model, loader, device, amp_dtype)
    record = {"checkpoint": str(args.checkpoint), "run_name": config.run_name, "method": config.method,
              "step": ckpt["step"], "epoch": ckpt.get("epoch"), "rollout": config.rollout,
              "features": OmegaConf.to_container(config.features) if config.features else None, **results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
