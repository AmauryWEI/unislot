from __future__ import annotations

from functools import lru_cache
import os

import cv2
import numpy as np
import torch


DEFAULT_DEPTH_BATCH_SIZE = 8
DEPTH_PERCENTILE_LOW = 2.0
DEPTH_PERCENTILE_HIGH = 98.0


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _stub_unused_da3_dependencies() -> None:
    """Register empty modules for dependencies that DA3 imports but monocular depth never uses.

    `depth_anything_3.api` imports its COLMAP and Gaussian-splatting exporters at import time.
    They need `pycolmap` (whose OpenMP runtime crashes next to PyTorch's on macOS) and
    `moviepy.editor` (removed in moviepy 2). Neither is installed by the `depth` extra.
    """
    import importlib.util
    import sys
    import types

    def installed(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:  # parent package missing
            return False

    if sys.platform == "darwin" or not installed("pycolmap"):
        sys.modules.setdefault("pycolmap", types.ModuleType("pycolmap"))
    if not installed("moviepy.editor"):
        if not installed("moviepy"):
            sys.modules.setdefault("moviepy", types.ModuleType("moviepy"))
        sys.modules.setdefault("moviepy.editor", types.ModuleType("moviepy.editor"))


@lru_cache(maxsize=1)
def _load_model():
    _stub_unused_da3_dependencies()
    # DA3 logs three INFO lines per inference batch; keep warnings and errors only (unless set).
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "Depth preprocessing requires Depth Anything 3. Install it with `uv sync --extra depth`."
        ) from exc

    model = DepthAnything3.from_pretrained("depth-anything/DA3MONO-LARGE")
    return model.to(device=_get_device())


def compute_depth_normalization_stats(
    depth: np.ndarray,
    low_percentile: float = DEPTH_PERCENTILE_LOW,
    high_percentile: float = DEPTH_PERCENTILE_HIGH,
) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    valid = np.isfinite(depth)
    if not np.any(valid):
        return np.zeros(2, dtype=np.float32)

    valid_depth = depth[valid]
    low = float(np.percentile(valid_depth, low_percentile))
    high = float(np.percentile(valid_depth, high_percentile))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(2, dtype=np.float32)

    return np.asarray([low, high], dtype=np.float32)


def normalize_depth_with_stats(depth: np.ndarray, stats: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    add_channel_dim = depth.ndim == 4 and depth.shape[-1] == 1
    if add_channel_dim:
        depth = depth[..., 0]

    stats = np.asarray(stats, dtype=np.float32).reshape(-1)
    if stats.size != 2:
        raise ValueError(f"Expected depth stats with 2 values, got shape {stats.shape}.")

    low, high = float(stats[0]), float(stats[1])
    valid = np.isfinite(depth)
    if not np.any(valid) or not np.isfinite(low) or not np.isfinite(high) or high <= low:
        normalized = np.zeros_like(depth, dtype=np.float32)
    else:
        normalized = np.clip(depth, low, high)
        normalized = (normalized - low) / (high - low)
        normalized = np.where(valid, normalized, 0.0).astype(np.float32, copy=False)

    if add_channel_dim:
        return normalized[..., None]
    return normalized


def normalize_depth_per_video(
    depth: np.ndarray,
    low_percentile: float = DEPTH_PERCENTILE_LOW,
    high_percentile: float = DEPTH_PERCENTILE_HIGH,
) -> np.ndarray:
    stats = compute_depth_normalization_stats(depth, low_percentile, high_percentile)
    return normalize_depth_with_stats(depth, stats)


def resize_depth_to_shape(depth: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if depth.ndim == 4:
        depth = depth[..., 0]

    if depth.shape[1:3] == (target_h, target_w):
        return depth[..., None].astype(np.float32, copy=False)

    resized = [
        cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        for frame in depth
    ]
    return np.stack(resized, axis=0).astype(np.float32, copy=False)[..., None]


def compute_video_depth(video: np.ndarray, batch_size: int = DEFAULT_DEPTH_BATCH_SIZE) -> np.ndarray:
    video = np.asarray(video)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected RGB video with shape [T, H, W, 3], got {video.shape}.")

    num_frames, height, width, _ = video.shape
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    batch_size = min(int(batch_size), num_frames)
    process_res = max(height, width)
    model = _load_model()

    depths = []
    for start in range(0, num_frames, batch_size):
        stop = min(start + batch_size, num_frames)
        batch = [frame for frame in video[start:stop]]
        prediction = model.inference(
            batch,
            export_dir=None,
            process_res=process_res,
            process_res_method="upper_bound_resize",
        )
        batch_depth = np.asarray(prediction.depth, dtype=np.float32)
        batch_depth = resize_depth_to_shape(batch_depth, (height, width))[..., 0]
        depths.append(batch_depth)

    depth = np.concatenate(depths, axis=0)
    return depth[..., None].astype(np.float32, copy=False)
