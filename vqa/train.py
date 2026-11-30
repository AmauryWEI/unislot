#!/usr/bin/env python3
"""Train and evaluate the Aloe VQA model on CLEVRER slots.

Usage:
    python -m vqa.train vqa/configs/unislot.yml [key=value ...]

The run config is merged on top of vqa/configs/base.yml, then command-line overrides
(OmegaConf dotlist, e.g. `slots_dir=/path optim.epochs=100 max_steps=1000`).

Outputs in <out_dir>/<run_name>/: config.yml, metrics.jsonl (training and evaluation logs),
last.pt (checkpoint at the end of every epoch, resumed automatically on restart), results.json (final validation accuracy per question type).
Training follows SlotFormer's Aloe setup (Adam, cosine decay with 10% linear warmup, lr 1e-3 to
1e-5, no weight decay, no gradient clipping); the final checkpoint is evaluated, no model selection.
"""

import json
import math
import pathlib
import random
import sys
import time

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from vqa.dataset import CLEVRERSlotsVQADataset, clevrer_collate_fn, load_slots
from vqa.model import CLEVRERAloe, VQAMetrics
from vqa.wandb_utils import init_wandb
from unislot.utils import get_device

BASE_CONFIG = pathlib.Path(__file__).parent / "configs" / "base.yml"


def load_config(argv):
    if not argv:
        raise SystemExit(__doc__)
    config = OmegaConf.merge(OmegaConf.load(BASE_CONFIG), OmegaConf.load(argv[0]), OmegaConf.from_dotlist(argv[1:]))
    if config.run_name is None:
        config.run_name = pathlib.Path(argv[0]).stem
    return config


def build_dataset(config, split: str, train: bool) -> CLEVRERSlotsVQADataset:
    name = f"{split}_rollout.pkl" if config.rollout else f"{split}.pkl"
    slots, meta = load_slots(str(pathlib.Path(config.slots_dir) / config.method / name), config.features)
    print(f"Loaded {len(slots)} videos from {config.method}/{name} | features {config.features or meta['features']}")
    return CLEVRERSlotsVQADataset(
        question_file=str(pathlib.Path(config.question_dir) / f"{split}.json"),
        vocab_file=config.vocab_file,
        slots=slots,
        rollout=config.rollout,
        video_len=config.video_len,
        n_sample_frames=config.n_sample_frames,
        frame_offset=config.frame_offset,
        max_question_len=config.max_question_len,
        max_choice_len=config.max_choice_len,
        train=train,
        zero_slots=config.zero_slots,
    )


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def cosine_with_warmup(total_steps: int, warmup_steps: int, min_ratio: float):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> dict:
    model.eval()
    metrics = VQAMetrics()
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch)
        metrics.update(batch, out)
    model.train()
    return metrics.compute()


def main(argv) -> None:
    config = load_config(argv)
    run_dir = pathlib.Path(config.out_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, run_dir / "config.yml")
    print(OmegaConf.to_yaml(config))

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = get_device()
    amp_dtype = torch.bfloat16 if (config.amp and device.type == "cuda") else None

    train_set = build_dataset(config, "train", train=True)
    val_set = build_dataset(config, config.eval_split, train=False)
    loader_args = dict(collate_fn=clevrer_collate_fn, num_workers=config.num_workers, pin_memory=device.type == "cuda")
    # Gradient accumulation: each optimizer step sees optim.batch_size questions, processed in
    # optim.grad_accum micro-batches (same update as one full batch, lower peak memory)
    accum = config.optim.grad_accum
    if config.optim.batch_size % accum:
        raise ValueError(f"optim.batch_size {config.optim.batch_size} not divisible by grad_accum {accum}")
    # Shuffling is reseeded every epoch (seed + epoch), so a resumed run sees the same data order
    shuffle_generator = torch.Generator()
    train_loader = DataLoader(
        train_set, batch_size=config.optim.batch_size // accum, shuffle=True, drop_last=True,
        generator=shuffle_generator, persistent_workers=config.num_workers > 0, **loader_args,
    )
    val_loader = DataLoader(val_set, batch_size=config.optim.batch_size * 2, shuffle=False, **loader_args)

    example = train_set[0]["video_emb"]  # [T, K, F]
    model = CLEVRERAloe(
        vision_dim=example.shape[-1],
        num_slots=example.shape[1],
        n_sample_frames=config.n_sample_frames,
        max_question_len=config.max_question_len,
        max_choice_len=config.max_choice_len,
        **config.model,
    ).to(device)
    print(f"Aloe: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, "
          f"{model.input_len} tokens, slot features {example.shape[-1]}")

    steps_per_epoch = len(train_loader) // accum
    total_steps = config.max_steps or config.optim.epochs * steps_per_epoch
    optimizer = torch.optim.Adam(model.parameters(), lr=config.optim.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        cosine_with_warmup(total_steps, int(config.optim.warmup_pct * total_steps), config.optim.min_lr_ratio),
    )
    print(f"{len(train_set)} train / {len(val_set)} eval questions | {steps_per_epoch} steps per epoch | "
          f"{total_steps} total steps")

    # Resume from <run_dir>/last.pt (written at the end of every epoch), e.g. after a preemption.
    # Checkpoints without optimizer state (older code) cannot be resumed: training restarts.
    ckpt_path = run_dir / "last.pt"
    step, epoch = 0, 0
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "optimizer" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            step, epoch = ckpt["step"], ckpt["epoch"]
            print(f"Resuming from {ckpt_path} at step {step} (epoch {epoch})")
        else:
            print(f"{ckpt_path} has no optimizer state: training from scratch")
        del ckpt

    def save_checkpoint() -> None:
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": step, "epoch": epoch,
                    "config": OmegaConf.to_container(config)}, tmp)
        tmp.replace(ckpt_path)  # atomic, so a preemption while saving keeps the previous checkpoint

    wandb_run = init_wandb(
        config.wandb.mode,
        name=config.run_name,
        job_type="train",
        config={**OmegaConf.to_container(config, resolve=True), "num_parameters": sum(p.numel() for p in model.parameters()),
                "num_train_questions": len(train_set), "num_eval_questions": len(val_set), "total_steps": total_steps},
        run_dir=run_dir,
        project=config.wandb.project,
        entity=config.wandb.entity,
        group=config.method,
    )

    log_file = open(run_dir / "metrics.jsonl", "a")

    def log(record: dict) -> None:
        print(json.dumps(record))
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()
        if wandb_run is None:
            return
        # train/* every log_interval, val/* at every evaluation, final/* once at the end (also in the summary)
        if "eval" in record:
            wandb_run.log({f"val/{k}": v for k, v in record["eval"].items()} | {"epoch": record["epoch"]}, step=record["step"])
        elif "final_eval" in record:
            final = {f"final/{k}": v for k, v in record["final_eval"].items()}
            wandb_run.log(final, step=record["step"])
            wandb_run.summary.update(final)
        else:
            wandb_run.log({f"train/{k}": v for k, v in record.items() if k != "step"}, step=record["step"])

    start_step, t_start = step, time.time()
    model.train()
    while step < total_steps:
        epoch += 1
        shuffle_generator.manual_seed(config.seed + epoch)
        micro_batches = iter(train_loader)
        for _ in range(steps_per_epoch):
            micro = [next(micro_batches) for _ in range(accum)]
            # Weight each micro-batch so the summed gradient equals that of the full-batch loss
            # (mean over descriptive questions + mean over multiple-choice options)
            num_cls = sum(len(b["cls_label"]) for b in micro)
            num_mc = sum(len(b["mc_label"]) for b in micro)
            optimizer.zero_grad(set_to_none=True)
            losses = {"cls_answer_loss": 0.0, "mc_answer_loss": 0.0, "loss": 0.0}
            for batch in micro:
                batch = to_device(batch, device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = model(batch)
                parts = CLEVRERAloe.loss(batch, out)
                cls_loss = parts["cls_answer_loss"] * (len(batch["cls_label"]) / max(num_cls, 1))
                mc_loss = parts["mc_answer_loss"] * (len(batch["mc_label"]) / max(num_mc, 1))
                (cls_loss + mc_loss).backward()
                losses["cls_answer_loss"] += cls_loss.detach()
                losses["mc_answer_loss"] += mc_loss.detach()
                losses["loss"] += (cls_loss + mc_loss).detach()
                del out, parts, cls_loss, mc_loss
            optimizer.step()
            scheduler.step()
            step += 1

            if step % config.log_interval == 0 or step == total_steps:
                sec_per_step = (time.time() - t_start) / (step - start_step)
                log({
                    "step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                    **{k: round(float(v), 5) for k, v in losses.items()},
                    "sec_per_step": round(sec_per_step, 4),
                    "eta_hours": round(sec_per_step * (total_steps - step) / 3600, 2),
                })
            if step >= total_steps:
                break

        if epoch % config.eval_interval == 0 and step < total_steps:
            log({"step": step, "epoch": epoch, "eval": evaluate(model, val_loader, device, amp_dtype)})
        save_checkpoint()

    results = evaluate(model, val_loader, device, amp_dtype)
    log({"step": step, "epoch": epoch, "final_eval": results})
    save_checkpoint()
    with open(run_dir / "results.json", "w") as f:
        json.dump({"run_name": config.run_name, "method": config.method, "step": step, **results}, f, indent=2)
    print(f"Final {config.eval_split} accuracy: " + ", ".join(
        f"{k[:-4]} {v:.4f}" for k, v in results.items() if k.endswith("_acc")))
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main(sys.argv[1:])
