"""
Download and pre-process the DAVIS 2017 unsupervised TrainVal dataset.

The unsupervised DAVIS package used by the 2019 DAVIS Challenge contains the 60/30
DAVIS 2017 TrainVal sequences with annotations under ``Annotations_unsupervised``.
This script writes WebDataset shards with the same basic layout as the YouTube-VIS
scripts: ``video.npy`` for every split, and ``segmentations.npy`` for validation unless
requested otherwise.
"""

import argparse
import json
import os
import shutil
import urllib.request

import einops
import numpy as np
import torch
import tqdm
import webdataset as wds
from PIL import Image

from data.depth_da3 import (
    DEFAULT_DEPTH_BATCH_SIZE,
    compute_depth_normalization_stats,
    compute_video_depth,
    resize_depth_to_shape,
)
from unislot.data.transforms import Resize
from unislot.data.transforms_video import FromTensorVideo, ToTensorVideo


DATASET_URLS = {
    "480p": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip",
    "Full-Resolution": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-Full-Resolution.zip",
}

SPLIT_TO_IMAGESET = {
    "train": "train",
    "validation": "val",
    "val": "val",
}


def _normalize_split(split: str) -> str:
    if split == "val":
        return "validation"
    return split


def _find_davis_root(path: str) -> str | None:
    candidates = [
        path,
        os.path.join(path, "DAVIS"),
    ]
    for candidate in candidates:
        if (
            os.path.isdir(os.path.join(candidate, "JPEGImages"))
            and os.path.isdir(os.path.join(candidate, "ImageSets"))
            and os.path.isdir(os.path.join(candidate, "Annotations_unsupervised"))
        ):
            return candidate

    if os.path.isdir(path):
        for entry in os.listdir(path):
            candidate = os.path.join(path, entry)
            if (
                os.path.isdir(os.path.join(candidate, "JPEGImages"))
                and os.path.isdir(os.path.join(candidate, "ImageSets"))
                and os.path.isdir(os.path.join(candidate, "Annotations_unsupervised"))
            ):
                return candidate

    return None


def _download_with_progress(url: str, output_path: str) -> None:
    progress = tqdm.tqdm(unit="B", unit_scale=True, unit_divisor=1024)

    def reporthook(block_num: int, block_size: int, total_size: int):
        if total_size > 0:
            progress.total = total_size
        progress.update(block_num * block_size - progress.n)

    try:
        urllib.request.urlretrieve(url, output_path, reporthook=reporthook)
    finally:
        progress.close()


def download_davis(
    download_dir: str,
    resolution: str = "480p",
    keep_archive: bool = False,
) -> str:
    davis_root = _find_davis_root(download_dir)
    if davis_root is not None:
        print(f"Already found existing DAVIS dataset at {os.path.abspath(davis_root)}")
        return davis_root

    if resolution not in DATASET_URLS:
        raise ValueError(f"Unknown resolution '{resolution}'. Choose from {DATASET_URLS.keys()}")

    os.makedirs(download_dir, exist_ok=True)
    url = DATASET_URLS[resolution]
    archive_path = os.path.join(download_dir, os.path.basename(url))

    if not os.path.exists(archive_path):
        print(f"Downloading DAVIS 2017 unsupervised TrainVal from {url}")
        partial_archive_path = f"{archive_path}.part"
        if os.path.exists(partial_archive_path):
            os.remove(partial_archive_path)
        _download_with_progress(url, partial_archive_path)
        os.replace(partial_archive_path, archive_path)
    else:
        print(f"Found existing archive: {archive_path}")

    print(f"Extracting {archive_path}...")
    shutil.unpack_archive(archive_path, extract_dir=download_dir)

    if not keep_archive:
        os.remove(archive_path)

    davis_root = _find_davis_root(download_dir)
    if davis_root is None:
        raise RuntimeError(
            f"Could not find a DAVIS root under {download_dir} after extraction. Expected "
            "JPEGImages, ImageSets, and Annotations_unsupervised directories."
        )

    return davis_root


def _read_sequences(data_dir: str, split: str) -> list[str]:
    imageset_split = SPLIT_TO_IMAGESET[split]
    imageset_path = os.path.join(data_dir, "ImageSets", "2017", f"{imageset_split}.txt")
    if not os.path.exists(imageset_path):
        raise FileNotFoundError(
            f"DAVIS split file not found: {imageset_path}. Check that you downloaded the "
            "DAVIS 2017 unsupervised TrainVal package."
        )

    with open(imageset_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def _load_video_frames(sequence_dir: str) -> np.ndarray:
    frame_paths = sorted(
        os.path.join(sequence_dir, file_name)
        for file_name in os.listdir(sequence_dir)
        if file_name.endswith(".jpg")
    )
    if not frame_paths:
        raise RuntimeError(f"No JPEG frames found in {sequence_dir}")

    frames = []
    for frame_path in frame_paths:
        with Image.open(frame_path) as img:
            frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8)[None])

    return np.concatenate(frames, axis=0)


def _load_segmentation_frames(sequence_dir: str, expected_length: int) -> np.ndarray:
    mask_paths = sorted(
        os.path.join(sequence_dir, file_name)
        for file_name in os.listdir(sequence_dir)
        if file_name.endswith(".png")
    )
    if not mask_paths:
        raise RuntimeError(f"No PNG masks found in {sequence_dir}")
    if len(mask_paths) != expected_length:
        raise RuntimeError(
            f"Expected {expected_length} masks in {sequence_dir}, found {len(mask_paths)}"
        )

    masks = []
    for mask_path in mask_paths:
        with Image.open(mask_path) as img:
            mask = np.asarray(img, dtype=np.uint8)
        # DAVIS uses 255 as void/ignore. The repo's DAVIS transform expects dense
        # instance IDs with 0 as unlabeled/background, so void pixels are folded into 0.
        mask = np.where(mask == 255, 0, mask).astype(np.uint8)
        masks.append(mask[..., None][None])

    return np.concatenate(masks, axis=0)


def _build_entry_prefix(sequence_dir: str, expected_length: int) -> list[int]:
    mask_paths = sorted(
        os.path.join(sequence_dir, file_name)
        for file_name in os.listdir(sequence_dir)
        if file_name.endswith(".png")
    )
    if len(mask_paths) != expected_length:
        raise RuntimeError(
            f"Expected {expected_length} masks in {sequence_dir}, found {len(mask_paths)}"
        )

    entry_prefix = [0]
    running_total = 0
    previous_ids = set()
    for frame_id, mask_path in enumerate(mask_paths):
        with Image.open(mask_path) as img:
            object_ids = set(np.unique(np.asarray(img, dtype=np.uint8)).tolist()) - {0, 255}
        if frame_id > 0 and object_ids - previous_ids:
            running_total += 1
        entry_prefix.append(running_total)
        previous_ids = object_ids
    return entry_prefix


def _write_entry_prefix_index(out_path: str, split: str, records: dict[str, dict]) -> None:
    metadata_dir = os.path.join(out_path, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    output_path = os.path.join(metadata_dir, f"{split}_entry_prefix.json")
    with open(output_path, "w") as f:
        json.dump({"split": split, "videos": records}, f)
    print(f"Wrote annotation index for {split} to {output_path}")


def _resize_video(video: np.ndarray, image_size: int) -> np.ndarray:
    resize = Resize(
        image_size,
        "lanczos",
        clamp_zero_one=True,
        short_side_scale=True,
    )
    to_video = ToTensorVideo()
    from_video = FromTensorVideo()

    video_tensor = to_video(torch.from_numpy(video))
    resized_video = resize(video_tensor)
    return from_video(resized_video).cpu().numpy()


def _resize_segmentations(segmentations: np.ndarray, image_size: int) -> np.ndarray:
    segmentation_resize = Resize(
        image_size,
        "nearest-exact",
        clamp_zero_one=False,
        short_side_scale=True,
    )
    segmentations_tensor = torch.from_numpy(segmentations)
    segmentations_tensor = einops.rearrange(segmentations_tensor, "f h w c -> f c h w")
    segmentations_tensor = segmentation_resize(segmentations_tensor).cpu().numpy()
    return einops.rearrange(segmentations_tensor, "f c h w -> f h w c").astype(np.uint8)


def write_davis_dataset(
    out_path: str,
    split: str = "validation",
    image_size: int = 256,
    max_count: int = 32,
    data_dir: str = "./data/davis2017",
    resolution: str = "480p",
    no_segmentations: bool = False,
    include_train_segmentations: bool = False,
    include_depth: bool = True,
    depth_max_batch_size: int = DEFAULT_DEPTH_BATCH_SIZE,
) -> int:
    split = _normalize_split(split)
    if split not in ("train", "validation"):
        raise ValueError("split must be 'train', 'val', or 'validation'")

    os.makedirs(out_path, exist_ok=True)
    sequences = _read_sequences(data_dir, split)
    print(f"Saving {len(sequences)} samples as {split} split of the DAVIS dataset.")

    frames_root = os.path.join(data_dir, "JPEGImages", resolution)
    masks_root = os.path.join(data_dir, "Annotations_unsupervised", resolution)
    output_pattern = os.path.join(out_path, f"davis-{split}-%06d.tar")
    write_segmentations = (
        not no_segmentations and (split == "validation" or include_train_segmentations)
    )

    with wds.ShardWriter(output_pattern, maxcount=max_count) as sink:
        metadata_records = {}
        for sequence in tqdm.tqdm(sequences):
            sequence_frames_dir = os.path.join(frames_root, sequence)
            raw_video = _load_video_frames(sequence_frames_dir)
            video = _resize_video(raw_video, image_size)

            sample = {
                "__key__": sequence,
                "video.npy": video,
            }
            if include_depth:
                depth = compute_video_depth(raw_video, batch_size=depth_max_batch_size)
                depth = resize_depth_to_shape(depth, video.shape[1:3])
                sample["depth.npy"] = depth
                sample["depth_stats.npy"] = compute_depth_normalization_stats(depth)

            if write_segmentations:
                sequence_masks_dir = os.path.join(masks_root, sequence)
                segmentations = _load_segmentation_frames(sequence_masks_dir, len(video))
                segmentations = _resize_segmentations(segmentations, image_size)
                sample["segmentations.npy"] = segmentations
            else:
                sequence_masks_dir = os.path.join(masks_root, sequence)

            sink.write(sample)
            metadata_records[sequence] = {
                "video_id": sequence,
                "entry_prefix": _build_entry_prefix(sequence_masks_dir, len(video)),
            }

    _write_entry_prefix_index(out_path, split, metadata_records)

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Generate sharded dataset from original DAVIS 2017 unsupervised data."
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "validation"],
        help="Which split to write",
    )
    parser.add_argument(
        "--max-count", type=int, default=32, help="Max number of samples per shard"
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--resolution",
        default="480p",
        choices=sorted(DATASET_URLS.keys()),
        help="DAVIS resolution to download/read",
    )
    parser.add_argument(
        "--no-segmentations", action="store_true", help="Skip segmentation masks"
    )
    parser.add_argument(
        "--include-train-segmentations",
        action="store_true",
        help="Also write segmentation masks for the train split",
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
        default="./data/davis2017",
        help="Directory where DAVIS is downloaded/extracted, or an existing DAVIS root",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep the downloaded ZIP archive after extraction",
    )
    parser.add_argument(
        "out_path",
        help="Directory where shards are written",
    )
    args = parser.parse_args()

    davis_root = download_davis(args.download_dir, args.resolution, args.keep_archive)
    ret = write_davis_dataset(
        args.out_path,
        args.split,
        args.image_size,
        args.max_count,
        data_dir=davis_root,
        resolution=args.resolution,
        no_segmentations=args.no_segmentations,
        include_train_segmentations=args.include_train_segmentations,
        include_depth=not args.no_depth,
        depth_max_batch_size=args.depth_max_batch_size,
    )
    exit(ret)
