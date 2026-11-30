import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import torch
from typing import Any, Dict

import cv2
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
import pytorch_lightning as pl
from pytorch_lightning.loggers import Logger, WandbLogger
from pytorch_lightning.utilities import rank_zero_info as log_info

from unislot import configuration, data, metrics, models
from unislot.utils import K8sProgressBar, find_last_checkpoint

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

# Force all C++ math and image decoding libraries to use exactly 1 thread per worker
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
cv2.setNumThreads(0)

CHECKPOINT_SUBDIR = "checkpoints"
RUN_FILE: str = "wandb_run.json"


def _setup_callbacks(
    args: argparse.Namespace, config: OmegaConf, log_path: pathlib.Path
) -> Dict[str, pl.Callback]:
    callbacks = {}

    # Explicitly construct model checkpoint to have control over checkpoints directory
    checkpointer = ModelCheckpoint(
        log_path / CHECKPOINT_SUBDIR,
        filename="{step}",
        every_n_train_steps=config.checkpoint_every_n_steps,
        monitor=None,  # Unlocks the checkpointer from validation
        save_top_k=-1,  # Optional: Keep all history
        verbose=args.verbose,
    )
    callbacks["checkpointer"] = checkpointer

    # Monitor learning rates (requires a logger)
    if args.wandb != "disabled":
        callbacks["lr_monitor"] = LearningRateMonitor(logging_interval="step")

    # Progress bar (Lightning rejects a progress bar callback when it is disabled with --quiet)
    if not args.quiet:
        callbacks["progress"] = K8sProgressBar(refresh_rate=1)

    return callbacks


def _setup_loggers(
    args: argparse.Namespace, log_path: pathlib.Path, config: OmegaConf
) -> Dict[str, Logger]:
    """Weights & Biases logger, only when enabled with `--wandb online|offline`."""
    if args.wandb == "disabled":
        return {}

    # Resume the W&B run of an interrupted training stored in the same log directory
    run_file = log_path / RUN_FILE
    wandb_run_id = None
    if run_file.is_file():
        wandb_run_id = json.loads(run_file.read_text())["run_id"]
        print(f"INFO: Resuming W&B run '{wandb_run_id}' from {run_file}")

    wandb_logger = WandbLogger(
        project=args.wandb_project,
        name=f"{config.experiment_group}_{config.experiment_name}",
        save_dir=log_path,
        # wandb.init() arguments below
        entity=args.wandb_entity,
        id=wandb_run_id,
        job_type="train",
        config=OmegaConf.to_container(config, resolve=True),
        mode=args.wandb,
    )
    if wandb_run_id is None:
        run_file.write_text(json.dumps({"run_id": wandb_logger.experiment.id}))

    # Summary values configuration
    wandb_logger.experiment.define_metric("train/loss", summary="last")
    if config.model.losses is not None:
        for loss in config.model.losses.keys():
            wandb_logger.experiment.define_metric(f"train/{loss}", summary="last")
    for metric in (config.val_metrics or {}).keys():
        wandb_logger.experiment.define_metric(f"val/{metric}", summary="max")

    return {"wandb": wandb_logger}


def _setup_trainer_config(trainer_config: Dict[str, Any]) -> Dict[str, Any]:
    # Configure number of training steps
    if "max_steps" not in trainer_config:
        raise RuntimeError("Missing 'max_steps' in 'trainer' configuration.")

    # Configure validation frequency
    if "val_check_interval" not in trainer_config:
        raise RuntimeError("Missing 'val_check_interval' in 'trainer' configuration.")

    # Configure logging frequency
    if "log_every_n_steps" not in trainer_config:
        raise RuntimeError("Missing 'log_every_n_steps' in 'trainer' configuration.")

    # Let Pytorch Lightning select the device if not specified otherwise.
    if "accelerator" not in trainer_config:
        trainer_config["accelerator"] = "auto"

    # Automatically select DDP as strategy if possible and not specified otherwise.
    if (
        "strategy" not in trainer_config
        and trainer_config.get("accelerator") != "cpu"
        and trainer_config.get("devices") != 1
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        strategy = "ddp_find_unused_parameters_false"
        if "find_unused_parameters" in trainer_config:
            if trainer_config["find_unused_parameters"]:
                strategy = "ddp"
            del trainer_config["find_unused_parameters"]
        log_info(f"Setting distributed strategy to {strategy}.")
        trainer_config["strategy"] = strategy

    return trainer_config


def main(args: argparse.Namespace) -> int:
    # 1. Load Configuration
    config = configuration.load_config(args.config)

    # Use CUDA optimizations for faster training
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # 2. Setup Random Seed
    seed = args.seed if args.seed is not None else config.seed
    if seed is not None:
        config.seed = pl.seed_everything(seed, workers=True)

    # 3. Model-Specific Normalization Configuration
    configuration.set_input_normalization(config)

    # 4. Build Data and Model
    dataset = data.build(config.dataset)
    if args.verbose:
        log_info(str(dataset))

    # Build metrics map
    train_metrics = {
        n: metrics.build(c) for n, c in (config.train_metrics or {}).items()
    }
    val_metrics = {n: metrics.build(c) for n, c in (config.val_metrics or {}).items()}

    model = models.build(
        config.model, config.optimizer, train_metrics, val_metrics, args.compile
    )

    # 5. Setup Trainer (Minimal Configuration)
    log_path = pathlib.Path(args.log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    callbacks = _setup_callbacks(args, config, log_path)
    loggers = _setup_loggers(args, log_path, config)
    trainer_config = _setup_trainer_config(config.setdefault("trainer", {}))
    resume_ckpt_path = find_last_checkpoint(log_path)
    if resume_ckpt_path is not None:
        print(f"INFO: Resuming training state from checkpoint '{resume_ckpt_path}'")
    else:
        print(f"DEBUG: No checkpoint found in {log_path}, starting from scratch")

    # We let PL handle the hardware selection automatically based on arguments
    trainer = pl.Trainer(
        max_epochs=-1,  # We control training duration using `max_steps`
        check_val_every_n_epoch=None,  # We do not use epochs for training
        default_root_dir=log_path,
        callbacks=[callback for callback in callbacks.values()],
        logger=[logger for logger in loggers.values()] if loggers else False,
        enable_progress_bar=not args.quiet,
        enable_model_summary=not args.quiet,
        enable_checkpointing="checkpointer" in callbacks,
        accumulate_grad_batches=config.globals.ACCUMULATE_GRAD_BATCHES,
        **trainer_config,
    )

    # 6. Start Training
    print("Starting training...")
    trainer.fit(
        model=model,
        datamodule=dataset,
        ckpt_path=str(resume_ckpt_path) if resume_ckpt_path is not None else None,
        weights_only=False,
    )

    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training script for UniSlot")
    parser.add_argument("config", help="Path to the configuration YAML file")
    parser.add_argument("--log-dir", required=True, help="Path to log directory")
    parser.add_argument("--seed", type=int, default=None, help="Manually set random seed")
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile() (Linux + CUDA only)"
    )
    parser.add_argument(
        "--wandb",
        choices=["disabled", "offline", "online"],
        default="disabled",
        help="Weights & Biases logging mode (default: disabled, no account needed)",
    )
    parser.add_argument("--wandb-project", default="unislot", help="W&B project name")
    parser.add_argument(
        "--wandb-entity", default=None, help="W&B entity (default: your W&B default entity)"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-v", "--verbose", action="store_true", help="Be verbose")
    group.add_argument("-q", "--quiet", action="store_true", help="Suppress outputs")
    return parser.parse_args(argv)


def cli() -> None:
    if sys.platform == "darwin":
        # Required to fix multiple workers with WebDataset on macOS
        mp.set_start_method("fork", force=True)
    sys.exit(main(parse_args()))


if __name__ == "__main__":
    cli()
