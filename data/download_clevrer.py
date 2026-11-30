"""Top-level script to download and pre-process the CLEVRER dataset.

The CLEVRER dataset is automatically downloaded (if needed) on the disk from the
official CLEVRER web page: http://clevrer.csail.mit.edu/.
"""

import argparse
from collections import Counter
import glob
import json
import os
import shutil
import subprocess
import time

import cv2
from decord import VideoReader, cpu
import numpy as np
from pycocotools import mask as mask_utils
import tqdm
import webdataset as wds

from data.depth_da3 import (
    DEFAULT_DEPTH_BATCH_SIZE,
    compute_depth_normalization_stats,
    compute_video_depth,
)

# --- Configuration ---
URLS = {
    "train_videos": "http://data.csail.mit.edu/clevrer/videos/train/video_train.zip",
    "validation_videos": "http://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip",
    "proposals": "http://data.csail.mit.edu/clevrer/derender_proposals.zip",
}

SUBSAMPLE_STEP = 2


def _video_id_from_name(name: str) -> int:
    stem = os.path.splitext(os.path.basename(name))[0]
    return int(stem.split("_")[-1])


def _build_entry_prefix(visible_objects: list[list[tuple]]) -> list[int]:
    """Build an entry prefix from objects with non-empty cropped masks."""
    entry_prefix = [0]
    running_total = 0
    previous = None
    for frame_objects in visible_objects:
        current = Counter(frame_objects)
        if previous is not None and current - previous:
            running_total += 1
        entry_prefix.append(running_total)
        previous = current
    return entry_prefix


def _write_entry_prefix_index(
    out_path: str, split: str, image_size: int, records: dict[str, dict]
) -> str:
    metadata_dir = os.path.join(out_path, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    output_path = os.path.join(metadata_dir, f"{split}_entry_prefix.json")

    payload = {
        "split": split,
        "subsample_stride": SUBSAMPLE_STEP,
        "image_size": image_size,
        "entry_source": "cropped_derender_masks",
        "videos": records,
    }
    with open(output_path, "w") as f:
        json.dump(payload, f)

    print(f"Wrote cropped-mask entry index for {split} to {output_path}")
    return output_path


def download_clevrer(download_dir: str, split: str) -> int:
    """Downloads and extracts the necessary files for the specific split."""
    os.makedirs(download_dir, exist_ok=True)

    # Helper function to handle downloading, retrying, and cleanup
    def _download_with_retry(url: str, path: str, max_retries: int = 5):
        for attempt in range(1, max_retries + 1):
            try:
                if attempt > 1:
                    print(f"Retry {attempt}/{max_retries} for {url}...")

                # Call wget directly.
                # -q: quiet, --show-progress: keeps a single progress bar, -O: output document
                print(f"Starting download using wget: {url}")
                subprocess.run(
                    [
                        "wget",
                        "-q",
                        "--show-progress",
                        "--progress=bar:force:noscroll",
                        "-O",
                        path,
                        url,
                    ],
                    check=True,
                )
                return  # Success, exit loop

            except subprocess.CalledProcessError as e:
                print(f"Download failed on attempt {attempt}: {e}")

                if os.path.exists(path):
                    print(f"Cleaning up partial file: {path}")
                    os.remove(path)

                if attempt == max_retries:
                    print("Max retries reached. Download failed.")
                    raise

                time.sleep(5)

    def _download_if_missing(url_key: str, path: str):
        if not os.path.exists(path):
            print(f"Downloading {URLS[url_key]} to {path}")
            _download_with_retry(URLS[url_key], path)

    # 1. Handle Video Data
    video_root = os.path.join(download_dir, "videos")
    split_dir = os.path.join(video_root, split)

    # Map 'validation' split name to url key 'validation_videos'
    url_key = f"{split}_videos"

    if not os.path.exists(split_dir):
        print(f"Video directory for {split} not found. Downloading...")
        zip_name = f"video_{split}.zip"
        zip_path = os.path.join(download_dir, zip_name)

        # Download
        _download_if_missing(url_key, zip_path)

        # Extract
        print(f"Extracting {zip_path}...")
        shutil.unpack_archive(zip_path, extract_dir=split_dir)

        # Cleanup Zip
        os.remove(zip_path)
    else:
        print(f"Found existing video directory: {split_dir}")

    # 2. Handle Object Masks/Proposals
    proposal_dir = os.path.join(download_dir, "derender_proposals")

    if not os.path.exists(proposal_dir):
        print("Derender proposals not found. Downloading...")
        zip_path = os.path.join(download_dir, "derender_proposals.zip")

        _download_if_missing("proposals", zip_path)

        print(f"Extracting {zip_path}...")
        shutil.unpack_archive(zip_path, extract_dir=proposal_dir)

        # Cleanup
        os.remove(zip_path)
    else:
        print("Found existing derender proposals.")

    return 0


def numpy_resize_and_crop(
    image: np.ndarray, masks: list, target_size: int
) -> tuple[np.ndarray, list]:
    """
    Replicates A.SmallestMaxSize + A.CenterCrop using OpenCV/NumPy.
    """
    h, w = image.shape[:2]

    # --- 1. SmallestMaxSize (Resize) ---
    scale = target_size / min(h, w)

    # Use int(round()) to match standard resizing behavior closer than int()
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    # Resize Image (Lanczos4 for quality)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Resize Masks (Nearest Neighbor to preserve binary values)
    processed_masks = []
    if masks:
        # Optimization: Stack masks to resize them all at once (H, W, N)
        masks_stack = np.stack(masks, axis=-1).astype(np.uint8)
        masks_stack = cv2.resize(
            masks_stack, (new_w, new_h), interpolation=cv2.INTER_NEAREST
        )

        # Handle case where cv2.resize removes the channel dim for single mask
        if masks_stack.ndim == 2:
            masks_stack = masks_stack[..., np.newaxis]
    else:
        masks_stack = None

    # --- 2. CenterCrop ---
    # Center coordinates
    start_x = (new_w - target_size) // 2
    start_y = (new_h - target_size) // 2

    # Sanity check to prevent negative indices if rounding made dim < target_size
    start_x = max(0, start_x)
    start_y = max(0, start_y)

    # Crop Image
    image = image[start_y : start_y + target_size, start_x : start_x + target_size]

    # Crop Masks
    if masks_stack is not None:
        masks_stack = masks_stack[
            start_y : start_y + target_size, start_x : start_x + target_size
        ]
        # Unstack back to list of arrays
        if masks_stack.shape[-1] > 0:
            processed_masks = [
                masks_stack[..., i] for i in range(masks_stack.shape[-1])
            ]

    return image, processed_masks


def get_proposals(video_path: str, data_root: str) -> dict:
    vid_id = _video_id_from_name(video_path)
    json_path = os.path.join(data_root, "derender_proposals", f"proposal_{vid_id:05d}.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing CLEVRER derender proposal file: {json_path}")
    with open(json_path, "r") as f:
        return json.load(f)


def decode_raw_proposals(proposal: dict, frame_idx: int) -> tuple[list, list, list]:
    img_h, img_w = 320, 480

    if proposal is None or "frames" not in proposal:
        raise ValueError("CLEVRER proposal is missing frames.")

    if frame_idx >= len(proposal["frames"]):
        return [], [], []

    frame_dict = proposal["frames"][frame_idx]

    if "objects" not in frame_dict:
        return [], [], []

    objs = frame_dict["objects"]

    raw_masks = []
    obj_ids = []
    object_keys = []

    for i, obj in enumerate(objs):
        rle = obj.get("mask")
        if rle:
            if isinstance(rle.get("counts"), str):
                rle["counts"] = rle["counts"].encode("utf-8")

            m = mask_utils.decode(rle)
            bbox = mask_utils.toBbox(rle)

            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)

            if x2 > x1 and y2 > y1:
                raw_masks.append(m)
                obj_ids.append(i)
                object_keys.append(
                    (obj.get("color"), obj.get("material"), obj.get("shape"))
                )

    return raw_masks, obj_ids, object_keys


def write_clevrer_dataset(
    out_path: str,
    split: str = "validation",
    image_size: int = 256,
    max_count: int = 32,
    data_dir: str = "./data/clevrer",
    video_len: int = 24,
    include_depth: bool = True,
    depth_max_batch_size: int = DEFAULT_DEPTH_BATCH_SIZE,
) -> int:
    print(f"Scanning {split} split...")
    video_dir = os.path.join(data_dir, "videos", split)
    video_paths = sorted(glob.glob(os.path.join(video_dir, "**/*.mp4"), recursive=True))
    print(f"Found {len(video_paths)} videos.")

    os.makedirs(out_path, exist_ok=True)
    pattern = os.path.join(out_path, f"clevrer-{split}-%06d.tar")
    metadata_records = {}

    with wds.ShardWriter(pattern, maxcount=max_count) as sink:
        for v_path in tqdm.tqdm(video_paths):
            video_id = _video_id_from_name(v_path)
            proposal = get_proposals(v_path, data_dir)
            vr = VideoReader(v_path, ctx=cpu(0))

            # video_len counts output frames after fixed x2 temporal subsampling.
            take_len = min(len(vr), SUBSAMPLE_STEP * video_len)
            frame_indices = list(range(0, take_len, SUBSAMPLE_STEP))
            video_data = vr.get_batch(frame_indices).asnumpy()
            depth_data = (
                compute_video_depth(video_data, batch_size=depth_max_batch_size)
                if include_depth
                else None
            )

            processed_frames = []
            processed_depths = []
            processed_segs = []
            visible_objects = []

            depth_frames = depth_data if depth_data is not None else [None] * len(video_data)

            for frame, depth_frame, t_orig in zip(video_data, depth_frames, frame_indices):
                current_masks, current_labels, current_object_keys = decode_raw_proposals(
                    proposal, t_orig
                )

                aug_img, aug_masks = numpy_resize_and_crop(
                    image=frame, masks=current_masks, target_size=image_size
                )
                visible_objects.append(
                    [
                        object_key
                        for object_key, mask in zip(current_object_keys, aug_masks)
                        if np.any(mask)
                    ]
                )
                if depth_frame is not None:
                    aug_depth, _ = numpy_resize_and_crop(
                        image=depth_frame[..., 0], masks=[], target_size=image_size
                    )

                processed_frames.append(aug_img)
                if depth_frame is not None:
                    processed_depths.append(
                        aug_depth[..., None].astype(np.float32, copy=False)
                    )

                # Create Single-Channel Mask: [H, W] initialized to 0 (Background)
                frame_seg = np.zeros((image_size, image_size), dtype=np.uint8)

                for obj_idx, mask in zip(current_labels, aug_masks):
                    idx_int = int(obj_idx)

                    # Assign pixel value = proposal ID + 1 (so ID 0 becomes pixel val 1)
                    frame_seg[mask > 0] = idx_int + 1

                processed_segs.append(frame_seg)

            sample = {
                "__key__": str(video_id),
                "video.npy": np.stack(processed_frames).astype(
                    np.uint8
                ),  # [T/2, H, W, 3]
            }
            if include_depth:
                depth = np.stack(processed_depths).astype(np.float32)
                sample["depth.npy"] = depth
                sample["depth_stats.npy"] = compute_depth_normalization_stats(depth)

            # [T/2, H, W, 1] - uint8
            sample["segmentations.npy"] = np.stack(processed_segs).astype(np.uint8)[
                ..., np.newaxis
            ]

            sink.write(sample)

            metadata_records[str(video_id)] = {
                "video_id": video_id,
                "video_name": os.path.basename(v_path),
                "entry_prefix": _build_entry_prefix(visible_objects),
            }

    _write_entry_prefix_index(out_path, split, image_size, metadata_records)

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        """Generate a sharded dataset from the original CLEVRER dataset"""
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "validation"],
        help="Which split to write",
    )
    parser.add_argument(
        "--max-count",
        type=int,
        default=32,
        help="Max number of samples per shard",
    )
    parser.add_argument("--video-len", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=256)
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
        "--download-dir",
        default="./data/clevrer",
        help="Directory where CLEVRER videos and annotations are downloaded to",
    )
    parser.add_argument(
        "out_path",
        type=str,
        help="Directory where shards are written",
    )
    args = parser.parse_args()
    download_clevrer(args.download_dir, args.split)
    ret = write_clevrer_dataset(
        args.out_path,
        args.split,
        args.image_size,
        args.max_count,
        data_dir=args.download_dir,
        video_len=args.video_len,
        include_depth=not args.no_depth,
        depth_max_batch_size=args.depth_max_batch_size,
    )
    exit(ret)
