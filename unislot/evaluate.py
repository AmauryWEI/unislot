import argparse
import multiprocessing as mp
import pathlib
import sys
import os
import time
from typing import Any, Dict, Optional, Tuple

import pytorch_lightning as pl
import torch

from unislot import configuration, data, metrics, models
from unislot.utils import get_device


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _prepare_batch(
    model: models.ObjectCentricModel,
    batch: Dict[str, Any],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    if "batch_padding_mask" in batch:
        batch = model._remove_padding(batch, batch["batch_padding_mask"])
        if batch is None:
            return None
    return _move_to_device(batch, device)


def _count_frames(model: models.ObjectCentricModel, batch: Dict[str, Any]) -> int:
    inputs = batch[model.input_key]
    if inputs.ndim == 5:
        return inputs.shape[0] * inputs.shape[1]
    return inputs.shape[0]


def _run_forward(
    model: models.ObjectCentricModel,
    batch: Dict[str, Any],
    include_aux: bool,
) -> None:
    outputs = model(batch)
    if include_aux:
        model.aux_forward(batch, outputs)


def _profile_flops(
    model: models.ObjectCentricModel,
    batch: Dict[str, Any],
    include_aux: bool,
    device: torch.device,
) -> Tuple[int, float]:
    from torch.profiler import ProfilerActivity, profile

    batch = _move_to_device(batch, device)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    _synchronize(device)
    with profile(activities=activities, with_flops=True, record_shapes=True) as prof:
        with torch.inference_mode():
            _run_forward(model, batch, include_aux)
    _synchronize(device)

    flops = sum(event.flops or 0 for event in prof.key_averages())
    frames = _count_frames(model, batch)
    return flops, flops / frames / 1e9


def _run_benchmark(
    model: models.ObjectCentricModel,
    dataset: pl.LightningDataModule,
    args: argparse.Namespace,
) -> None:
    device = get_device()
    model.to(device)
    model.eval()

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    warmup_batches = 0
    timed_batches = 0
    dataloader_passes = 0
    total_frames = 0
    total_time = 0.0
    flops_batch = None

    print("\n--- Starting Benchmark ---")
    print(f"Device: {device}")
    print(f"Warmup batches: {args.benchmark_warmup_batches}")
    print(f"Timed batches: {args.benchmark_batches}")
    print(f"Include aux/mask post-processing: {args.benchmark_include_aux}")

    with torch.inference_mode():
        while timed_batches < args.benchmark_batches:
            dataloader_passes += 1
            valid_batches_this_pass = 0

            for batch in dataset.val_dataloader():
                batch = _prepare_batch(model, batch, device)
                if batch is None:
                    continue
                valid_batches_this_pass += 1

                if warmup_batches < args.benchmark_warmup_batches:
                    _run_forward(model, batch, args.benchmark_include_aux)
                    _synchronize(device)
                    warmup_batches += 1
                    continue

                if timed_batches == 0 and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                _synchronize(device)
                start = time.perf_counter()
                _run_forward(model, batch, args.benchmark_include_aux)
                _synchronize(device)

                total_time += time.perf_counter() - start
                total_frames += _count_frames(model, batch)
                timed_batches += 1
                if flops_batch is None:
                    flops_batch = _move_to_device(batch, torch.device("cpu"))

                if timed_batches >= args.benchmark_batches:
                    break

            if valid_batches_this_pass == 0:
                raise RuntimeError("No validation batches were available for benchmarking.")

    if timed_batches == 0:
        raise RuntimeError("No validation batches were available for benchmarking.")

    fps = total_frames / total_time
    print("\n--- Benchmark Results ---")
    print(f"Batches measured: {timed_batches}")
    print(f"Validation passes: {dataloader_passes}")
    print(f"Frames measured: {total_frames}")
    print(f"Elapsed model time: {total_time:.4f} s")
    print(f"FPS: {fps:.2f}")

    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        print(f"Peak CUDA memory allocated: {peak_allocated:.2f} GiB")
        print(f"Peak CUDA memory reserved: {peak_reserved:.2f} GiB")
    else:
        print("Peak CUDA memory allocated: unavailable (benchmark did not run on CUDA)")

    if flops_batch is not None:
        flops, gflops_per_frame = _profile_flops(
            model, flops_batch, args.benchmark_include_aux, device
        )
        print(f"Estimated FLOPs per benchmark batch: {flops / 1e9:.2f} GFLOPs")
        print(f"Estimated FLOPs per frame: {gflops_per_frame:.2f} GFLOPs")


def main(args: argparse.Namespace) -> int:
    # 1. Load Configuration
    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        sys.exit(1)

    config = configuration.load_config(args.config, [])

    # 2. Setup Data
    configuration.set_input_normalization(config)

    dataset = data.build(config.dataset)
    dataset.setup("validate")

    # 3. Setup Metrics
    # Only build validation metrics
    val_metrics = None
    if config.val_metrics is not None:
        val_metrics = {
            name: metrics.build(cfg) for name, cfg in config.val_metrics.items()
        }

    # 4. Build Model
    model = models.build(
        config.model,
        config.optimizer,
        train_metrics=None,
        val_metrics=val_metrics,
        enable_torch_compile=args.compile,
    )
    model.load_weights_from_checkpoint(args.checkpoint)

    if args.benchmark:
        _run_benchmark(model, dataset, args)
        return 0

    # 5. Setup Trainer
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,  # Don't write log files for simple eval
        enable_checkpointing=False,
        enable_model_summary=True,
        callbacks=[],
    )

    # 6. Run Validation
    print("\n--- Starting Evaluation ---")
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")

    # validate() loads the weights automatically if ckpt_path is provided
    trainer.validate(
        model=model,
        datamodule=dataset,
    )

    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation script for UniSlot")
    parser.add_argument("config", help="Path to the configuration YAML file")
    parser.add_argument("checkpoint", type=pathlib.Path, help="Path to the .ckpt file")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile()")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure inference FPS, peak CUDA memory, and FLOPs instead of validation.",
    )
    parser.add_argument(
        "--benchmark-batches",
        type=int,
        default=100,
        help="Number of validation batches to time for benchmarking.",
    )
    parser.add_argument(
        "--benchmark-warmup-batches",
        type=int,
        default=10,
        help="Number of validation batches to run before timing.",
    )
    parser.add_argument(
        "--benchmark-include-aux",
        action="store_true",
        help="Include aux_forward mask post-processing in the benchmark.",
    )
    return parser.parse_args(argv)


def cli() -> None:
    if sys.platform == "darwin":
        # Required to fix multiple workers with WebDataset on macOS
        mp.set_start_method("fork", force=True)
    sys.exit(main(parse_args()))


if __name__ == "__main__":
    cli()
