"""
Top-level script to download and pre-process the YouTube-VIS 2021 dataset directly from
Google Drive.
"""

import argparse
import json
import os

import einops
import gdown
import numpy as np
import torch
import tqdm
import webdataset as wds
from PIL import Image
import tarfile

from data.depth_da3 import (
    DEFAULT_DEPTH_BATCH_SIZE,
    compute_depth_normalization_stats,
    compute_video_depth,
    resize_depth_to_shape,
)
from .ytvis import YTVOS
from unislot.data.transforms import Resize
from unislot.data.transforms_video import FromTensorVideo, ToTensorVideo

# Source: https://codalab.lisn.upsaclay.fr/competitions/6064#participate-get_data
TRAIN_GDRIVE_ID = "1lU9jCX-H0ntwh87tt2cA0xEPeWOJzD6S"
TRAIN_GT_GDRIVE_ID = "1UV1un2Jnhuxs6-Zp5mIIs0kNofQ-ehBi"
VAL_GDRIVE_ID = "1bw8KcpzfrT08HYbuROZmY0bp4TkYl4_g"
VAL_GT_GDRIVE_ID = "1GyufMu7o5la1VUyg-1BwMvQWapeVWGAd"


def _build_entry_prefix(ytvis: YTVOS, vid_id: int, length: int) -> list[int]:
    entry_mask = np.zeros(length, dtype=bool)
    for ann_id in ytvis.getAnnIds(vidIds=[vid_id], iscrowd=False):
        visible = np.zeros(length, dtype=bool)
        for frame_id, segmentation in enumerate(
            ytvis.anns[ann_id].get("segmentations", [])
        ):
            if frame_id < length and segmentation:
                visible[frame_id] = True
        entry_mask[1:] |= ~visible[:-1] & visible[1:]

    entry_prefix = [0]
    running_total = 0
    for frame_id in range(length):
        if entry_mask[frame_id]:
            running_total += 1
        entry_prefix.append(running_total)
    return entry_prefix


def _write_entry_prefix_index(out_path: str, split: str, records: dict[str, dict]) -> None:
    metadata_dir = os.path.join(out_path, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    output_path = os.path.join(metadata_dir, f"{split}_entry_prefix.json")
    with open(output_path, "w") as f:
        json.dump({"split": split, "videos": records}, f)
    print(f"Wrote annotation index for {split} to {output_path}")


def write_ytvis_dataset(
    out_path: str,
    split: str = "validation",
    image_size: int = 256,
    max_count: int = 32,
    data_dir: str = "./data/ytvis2019",
    no_segmentations: bool = False,
    include_depth: bool = True,
    depth_max_batch_size: int = DEFAULT_DEPTH_BATCH_SIZE,
) -> int:
    annotations_file = os.path.join(data_dir, split, "instances.json")

    if not os.path.isdir(os.path.join(out_path, ".")):
        os.makedirs(os.path.join(out_path, "."), exist_ok=True)

    frames_dir = os.path.join(data_dir, split, "JPEGImages")
    output_pattern = os.path.join(out_path, f"ytvis-{split}-%06d.tar")

    # Define Resizers (Local scope)
    resize = Resize(
        image_size,
        "lanczos",
        clamp_zero_one=True,
        short_side_scale=True,
    )
    # Note: 'nearest-exact' is crucial for Integer Label Maps to avoid blending IDs
    segmentation_resize = Resize(
        image_size,
        "nearest-exact",
        clamp_zero_one=False,
        short_side_scale=True,
    )
    to_video = ToTensorVideo()
    from_video = FromTensorVideo()

    # Initialize YTVIS API
    ytvis = YTVOS(annotations_file)
    ids = ytvis.getVidIds()
    print(f"Saving {len(ids)} samples as {split} split of the dataset.")

    with wds.ShardWriter(output_pattern, maxcount=max_count) as sink:
        max_num_instances = 0
        metadata_records = {}

        for vid_id in tqdm.tqdm(ids):
            vid = ytvis.vids[vid_id]
            length = int(vid["length"])
            height = int(vid["height"])
            width = int(vid["width"])
            video = []

            # --- 1. Load Video Frames ---
            for _, file_name in enumerate(vid["file_names"]):
                frame_path = os.path.join(frames_dir, file_name)
                with Image.open(frame_path) as img:
                    img = np.asarray(img, dtype="uint8")
                video.append(img[None])

            raw_video = np.concatenate(video)
            assert raw_video.shape == (length, height, width, 3)
            if include_depth:
                depth = compute_video_depth(raw_video, batch_size=depth_max_batch_size)

            # --- 2. Resize Video ---
            video = to_video(torch.from_numpy(raw_video))
            # Swap to (C, T, H, W) for transform, then back
            resized_video = resize(video)
            video = from_video(resized_video).cpu().numpy()

            # --- 3. Process Annotations ---
            if split == "validation" and not no_segmentations:
                segmentations = []
                ann_ids = ytvis.getAnnIds(vidIds=[vid_id], iscrowd=False)
                if len(ann_ids) == 0:
                    raise RuntimeError(
                        f"No annotation for video {vid_id} ; check instances.json"
                    )

                anns = ytvis.loadAnns(ann_ids)

                if anns:
                    max_num_instances = max(max_num_instances, len(anns))

                    for f_id, _ in enumerate(vid["file_names"]):
                        # Create Integer Canvas: (H, W, 1), initialized to 0 (Background)
                        seg_frame = np.zeros(
                            (int(vid["height"]), int(vid["width"]), 1), dtype=np.uint8
                        )

                        # Paint instances
                        for i, ann in enumerate(anns):
                            try:
                                mask = ytvis.annToMask(ann, f_id)
                                # Only paint if mask exists (object is visible)
                                if mask is not None:
                                    # Assign ID = i + 1 (1-based index)
                                    # Overwrites previous ID if overlap occurs (Painter's Algo)
                                    seg_frame[mask > 0] = i + 1
                            except TypeError:
                                # Object not visible/present in this frame -> Skip
                                pass

                        segmentations.append(seg_frame)

                    segmentations = np.asarray(segmentations, dtype=np.uint8)
                    # Shape is [F, H, W, 1]

                else:
                    # Video exists but empty annotations -> All Background (0)
                    raise RuntimeError("Video 'ann_ids' does not have annotations")

                # --- 4. Resize Annotations ---
                segmentations = torch.from_numpy(segmentations)
                # Rearrange to [F, C, H, W] for resize transform
                segmentations = einops.rearrange(segmentations, "f h w c -> f c h w")
                segmentations = segmentation_resize(segmentations).cpu().numpy()
                # Rearrange back to [F, H, W, C]
                segmentations = einops.rearrange(segmentations, "f c h w -> f h w c")
            else:
                segmentations = None

            # --- 5. Write Sample ---
            sample = {
                "__key__": str(vid_id),
                "video.npy": video,
            }
            if include_depth:
                depth = resize_depth_to_shape(depth, video.shape[1:3])
                sample["depth.npy"] = depth
                sample["depth_stats.npy"] = compute_depth_normalization_stats(depth)
            if segmentations is not None:
                sample["segmentations.npy"] = segmentations

            sink.write(sample)
            metadata_records[str(vid_id)] = {
                "video_id": vid_id,
                "entry_prefix": _build_entry_prefix(ytvis, vid_id, length),
            }

    _write_entry_prefix_index(out_path, split, metadata_records)

    return 0


def download_ytvis(download_dir: str, split: str) -> int:
    data_dir = os.path.join(download_dir, split)
    if os.path.exists(data_dir) and os.listdir(data_dir):
        print(f"Already found existing YouTube-VIS at {os.path.abspath(data_dir)}")
        return 0
    os.makedirs(download_dir, exist_ok=True)

    if split == "train":
        url = "https://drive.google.com/uc?id=" + TRAIN_GDRIVE_ID
        annotations_url = "https://drive.google.com/uc?id=" + TRAIN_GT_GDRIVE_ID
    elif split == "validation":
        url = "https://drive.google.com/uc?id=" + VAL_GDRIVE_ID
        annotations_url = "https://drive.google.com/uc?id=" + VAL_GT_GDRIVE_ID
    else:
        raise RuntimeError(f"Unknown split '{split}'")

    # Download the ZIP archive
    gdown.download(url, output=os.path.join(download_dir, f"{split}.tar"))
    with tarfile.open(os.path.join(download_dir, f"{split}.tar"), "r") as f:
        f.extractall(download_dir)
    os.remove(os.path.join(download_dir, f"{split}.tar"))

    if split == "validation":
        # Specific fix to rename "valid" (default of YouTube-VIS) to "validation"
        os.rename(os.path.join(download_dir, "valid"), os.path.join(download_dir, split))

    # Download the annotations file
    gdown.download(
        annotations_url,
        output=os.path.join(download_dir, split, "instances.json"),
    )

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Generate sharded dataset from original YouTube-VIS 2019 data."
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "validation"],
        help="Which split to write",
    )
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
        "--download-dir",
        default="./data/ytvis2019",
        help="Directory where YTVIS 2019 videos and annotations are downloaded to",
    )
    parser.add_argument(
        "out_path",
        help="Directory where shards are written",
    )
    args = parser.parse_args()

    download_ytvis(args.download_dir, args.split)
    ret = write_ytvis_dataset(
        args.out_path,
        args.split,
        args.image_size,
        args.max_count,
        data_dir=args.download_dir,
        no_segmentations=args.no_segmentations,
        include_depth=not args.no_depth,
        depth_max_batch_size=args.depth_max_batch_size,
    )
    exit(ret)
