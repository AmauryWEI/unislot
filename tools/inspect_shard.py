import argparse
import os

import numpy as np
import webdataset as wds


def get_masks(sample):
    """
    Retrieves masks from the sample.
    """
    masks = None
    mask_type = "None"

    # segmentations.npy: [T, H, W, 1] or [T, H, W] (uint8)
    if "segmentations.npy" in sample:
        masks = sample["segmentations.npy"]
        if masks.ndim == 4 and masks.shape[-1] == 1:
            masks = masks[..., 0]
        mask_type = f"Semantic {masks.shape}"

    return masks, mask_type


def get_depth(sample):
    depth = None
    depth_type = "None"

    if "depth.npy" in sample:
        depth = sample["depth.npy"]
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        depth_type = f"Depth {depth.shape} ({depth.dtype})"

    return depth, depth_type


def colorize_depth(depth_frame: np.ndarray, percentile: float = 2.0) -> np.ndarray:
    from depth_anything_3.utils.visualize import visualize_depth

    return visualize_depth(
        np.asarray(depth_frame, dtype=np.float32),
        percentile=percentile,
        cmap="Spectral",
    )


def describe_sample(sample: dict):
    video = sample["video.npy"]  # [T, H, W, 3]
    masks, mask_type = get_masks(sample)
    depth, depth_type = get_depth(sample)

    T, H, W, C = video.shape
    print(
        f"Key: {sample['__key__']} | video_size: {T} | video shape: {video.shape} | "
        f"image_size: {H}x{W} | Mask Type: {mask_type} | Depth Type: {depth_type}"
    )

    if masks is not None and len(masks) != T:
        print(f"Warning: Mask length ({len(masks)}) != Video length ({T})")
    if depth is not None and len(depth) != T:
        print(f"Warning: Depth length ({len(depth)}) != Video length ({T})")


def visualize_sample(sample: dict, num_frames_to_show: int = 4):
    import matplotlib.pyplot as plt

    # 1. Unpack Data
    video = sample["video.npy"]  # [T, H, W, 3]
    masks, mask_type = get_masks(sample)
    depth, depth_type = get_depth(sample)

    T, H, W, C = video.shape

    # 2. Setup Plot (Horizontal Layout)
    fig_width = 3 * num_frames_to_show
    fig_height = 9

    fig, axes = plt.subplots(
        3, num_frames_to_show, figsize=(fig_width, fig_height), dpi=100, squeeze=False
    )
    fig.suptitle(f"Key: {sample['__key__']} (Size: {H}x{W})", fontsize=12)

    # Pick indices evenly spaced
    indices = np.linspace(0, T - 1, num_frames_to_show, dtype=int)

    for i, t in enumerate(indices):
        img = video[t]

        # --- Top Row: Raw Image ---
        ax_top = axes[0, i]
        ax_top.imshow(img)
        ax_top.set_title(f"t={t}", fontsize=10)
        ax_top.axis("off")

        # --- Middle Row: Mask Overlay ---
        ax_mid = axes[1, i]
        ax_mid.imshow(img)

        if masks is not None:
            msk = masks[t]

            # Mask out the background (ID 0) so the image shows through
            masked_overlay = np.ma.masked_where(msk == 0, msk)

            # 'tab20' gives distinct colors for up to 20 objects.
            # vmin=0, vmax=10 ensures consistent coloring for IDs 1..10
            ax_mid.imshow(
                masked_overlay,
                cmap="tab20",
                alpha=0.7,
                interpolation="nearest",
                vmin=0,
                vmax=10,
            )
        ax_mid.axis("off")

        # --- Bottom Row: Depth ---
        ax_bot = axes[2, i]
        if depth is not None:
            ax_bot.imshow(colorize_depth(depth[t]))
        ax_bot.axis("off")

    plt.tight_layout()
    plt.show()


def main(args):
    if not os.path.exists(args.shard):
        print(f"Error: Shard not found at {args.shard}")
        return 1

    # Standard decode handles .npy automatically
    dataset = wds.WebDataset(args.shard).decode()
    print(f"Opening {args.shard}...")

    for i, sample in enumerate(dataset):
        print(f"--- Sample {i} ---")
        describe_sample(sample)
        if not args.no_show:
            visualize_sample(sample, args.num_frames)
        if i + 1 >= args.max_samples:
            break

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Inspect CLEVRER Shards (Compact + BitPacking)")
    parser.add_argument(
        "shard",
        help="Path to a .tar shard file",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=4,
        help="Number of frames to visualize",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=3,
        help="Maximum number of samples to inspect",
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="Only print shard/sample information without opening matplotlib windows",
    )
    args = parser.parse_args()
    ret = main(args)
    exit(ret)
