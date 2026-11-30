"""
Top-level script to download and pre-process a MOVi dataset directly from the Kubric
Google Storage bucket.
"""

import argparse
import json
import os
import os.path
import re
from typing import Any

import numpy as np
import tensorflow_datasets as tfds
import tqdm
import webdataset as wds

from data.depth_da3 import (
    DEFAULT_DEPTH_BATCH_SIZE,
    compute_depth_normalization_stats,
    compute_video_depth,
)

SUBSAMPLE_STEP = 1


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _video_identity_from_record(record: dict[str, Any]) -> tuple[int, str]:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict) or "video_name" not in metadata:
        raise KeyError("MOVi record is missing metadata.video_name.")

    raw_video_name = _decode_scalar(metadata["video_name"])
    if isinstance(raw_video_name, (np.integer, int)):
        video_id = int(raw_video_name)
        return video_id, str(video_id)

    video_name = str(raw_video_name)
    match = re.search(r"(\d+)$", video_name)
    if match is None:
        raise ValueError(
            f"Could not parse a numeric MOVi video id from metadata.video_name={video_name!r}."
        )
    return int(match.group(1)), video_name


def _normalize_video_array(video: Any) -> np.ndarray:
    video = np.asarray(video)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(
            f"Expected MOVi video to have shape [T, H, W, 3], got {video.shape}."
        )
    return video.astype(np.uint8, copy=False)


def _normalize_segmentations_array(segmentations: Any) -> np.ndarray:
    segmentations = np.asarray(segmentations)
    if segmentations.ndim == 3:
        segmentations = segmentations[..., np.newaxis]
    if segmentations.ndim != 4 or segmentations.shape[-1] != 1:
        raise ValueError(
            "Expected MOVi segmentations to have shape [T, H, W, 1] "
            f"(or [T, H, W]), got {segmentations.shape}."
        )
    return segmentations.astype(np.uint8, copy=False)


def _build_entry_prefix(record: dict[str, Any]) -> list[int]:
    instances = record.get("instances")
    if not isinstance(instances, dict) or "visibility" not in instances:
        raise KeyError("MOVi record is missing instances.visibility.")

    visibility = np.asarray(instances["visibility"])
    if visibility.ndim != 2:
        raise ValueError(
            f"Expected MOVi visibility to be rank-2, got shape {visibility.shape}."
        )

    num_frames = _normalize_video_array(record["video"]).shape[0]
    if visibility.shape[1] == num_frames:
        visibility_by_object = visibility
    elif visibility.shape[0] == num_frames:
        visibility_by_object = visibility.T
    else:
        raise ValueError(
            f"Visibility shape {visibility.shape} is incompatible with video length "
            f"{num_frames}."
        )

    visible = visibility_by_object > 0
    entry_mask = [0]
    for frame_idx in range(1, num_frames):
        has_entry = np.any(~visible[:, frame_idx - 1] & visible[:, frame_idx])
        entry_mask.append(int(has_entry))

    entry_prefix = [0]
    running_total = 0
    for entry in entry_mask:
        running_total += entry
        entry_prefix.append(running_total)
    return entry_prefix


def _write_entry_prefix_index(
    out_path: str, split: str, records: dict[str, dict[str, Any]]
) -> str:
    metadata_dir = os.path.join(out_path, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    output_path = os.path.join(metadata_dir, f"{split}_entry_prefix.json")
    payload = {
        "split": split,
        "subsample_stride": SUBSAMPLE_STEP,
        "videos": records,
    }
    with open(output_path, "w") as f:
        json.dump(payload, f)

    print(f"Wrote annotation index for {split} to {output_path}")
    return output_path


def write_movi_dataset(
    out_path: str,
    split: str = "validation",
    level: str = "a",
    image_size: int = 256,
    max_count: int = 32,
    version: str = "1.0.0",
    no_segmentations: bool = False,
    include_depth: bool = True,
    depth_max_batch_size: int = DEFAULT_DEPTH_BATCH_SIZE,
) -> int:
    ds, ds_info = tfds.load(
        f"movi_{level}/{image_size}x{image_size}:{version}",
        data_dir="gs://kubric-public/tfds",
        with_info=True,
    )  # type: ignore
    print(ds_info)
    data_iter = iter(tfds.as_numpy(ds[split]))

    output_pattern = os.path.join(out_path, f"movi_{level}-{split}-%06d.tar")

    keys_to_save = ["video"]
    if include_depth:
        keys_to_save.append("depth")
    if not no_segmentations:
        keys_to_save.append("segmentations")
    print("Storing properties:", *keys_to_save)

    metadata_records: dict[str, dict[str, Any]] = {}
    with wds.ShardWriter(output_pattern, maxcount=max_count) as sink:
        for record in tqdm.tqdm(data_iter):
            video_id, video_name = _video_identity_from_record(record)
            video = _normalize_video_array(record["video"])
            sample = {
                "__key__": str(video_id),
                "video.npy": video,
            }
            if include_depth:
                depth = compute_video_depth(video, batch_size=depth_max_batch_size)
                sample["depth.npy"] = depth
                sample["depth_stats.npy"] = compute_depth_normalization_stats(depth)
            if "segmentations" in keys_to_save:
                sample["segmentations.npy"] = _normalize_segmentations_array(
                    record["segmentations"]
                )
            sink.write(sample)

            metadata_records[str(video_id)] = {
                "video_id": video_id,
                "video_name": video_name,
                "entry_prefix": _build_entry_prefix(record),
            }

    _write_entry_prefix_index(out_path, split, metadata_records)

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        """Generate a sharded dataset from an original MOVi dataset"""
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "validation"],
        help="Which split to write",
    )
    parser.add_argument("--level", default="a")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument(
        "--max-count", type=int, default=32, help="Max number of samples per shard"
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--no-segmentations", action="store_true", help="Skip segmentation masks"
    )
    parser.add_argument(
        "--no-depth", action="store_true", help="Skip depth map generation"
    )
    parser.add_argument(
        "--depth-max-batch-size",
        type=int,
        default=DEFAULT_DEPTH_BATCH_SIZE,
        help="Maximum number of frames per Depth Anything 3 inference batch",
    )
    parser.add_argument(
        "out_path",
        help="Directory where shards are written",
    )
    args = parser.parse_args()
    if not os.path.isdir(os.path.join(args.out_path, ".")):
        os.makedirs(os.path.join(args.out_path, "."), exist_ok=True)
    ret = write_movi_dataset(
        args.out_path,
        args.split,
        args.level,
        args.image_size,
        args.max_count,
        version=args.version,
        no_segmentations=args.no_segmentations,
        include_depth=not args.no_depth,
        depth_max_batch_size=args.depth_max_batch_size,
    )
    exit(ret)
