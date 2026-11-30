import math
import random
from collections.abc import Sequence
from functools import partial
from typing import Dict, Optional

import numpy as np
import torch
from einops.layers.torch import Rearrange
from torchvision import transforms as tvt
from torchvision.transforms import functional as tvt_functional

from . import transforms_video

IMAGENET_DEFAULT_MEAN = [0.485, 0.456, 0.406]
IMAGENET_DEFAULT_STD = [0.229, 0.224, 0.225]

SAT493M_DEFAULT_MEAN = [0.430, 0.411, 0.296]
SAT493M_DEFAULT_STD = [0.213, 0.156, 0.143]

MOVI_DEFAULT_MEAN = [0.5, 0.5, 0.5]
MOVI_DEFAULT_STD = [0.5, 0.5, 0.5]
DEPTH_DEFAULT_MEAN = [0.5]
DEPTH_DEFAULT_STD = [0.5]

DATASET_TYPES = {
    "coco": "image",
    "davis": "video",
    "ytvis": "video",
    "movi": "video",
    "dummy": "video",
    "dummyimage": "image",
}


def _get_normalization_stats(name: str):
    if name == "IMAGENET":
        return IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    if name == "SAT493M":
        return SAT493M_DEFAULT_MEAN, SAT493M_DEFAULT_STD
    if name == "MOVi":
        return MOVI_DEFAULT_MEAN, MOVI_DEFAULT_STD
    raise RuntimeError(f"Unknown normalization scheme: {name}")


def build(config):
    dataset_split = config.name.split("_")
    assert len(dataset_split) == 2, "name should be in 'dataset_split' format"
    dataset, split = dataset_split
    assert dataset in DATASET_TYPES.keys(), f"{dataset} is not supported"
    assert split in ["train", "val", "test"]
    assert config.get("normalization") in ["IMAGENET", "SAT493M", "MOVi"]
    dataset_type = DATASET_TYPES[dataset]
    transform_type = config.get("type", "video")
    crop_type = config.get("crop_type", None)
    h_flip_prob = config.get("h_flip_prob", None)
    size = _to_2tuple(config.input_size)
    mask_size = _to_2tuple(config.mask_size) if config.get("mask_size") else size

    if dataset_type not in ("image", "video"):
        raise ValueError(f"Unsupported dataset type {transform_type}")
    if transform_type not in ("image", "video"):
        raise ValueError(f"Unsupported transform type {transform_type}")
    if transform_type == "video":
        assert dataset_type == "video"
    if dataset_type == "image":
        assert transform_type == "image"

    if crop_type is not None:
        if split == "train":
            assert crop_type in [
                "central",
                "random",
                "short_side_resize_random",
                "short_side_resize_central",
            ]

        resize_input = CropResize(
            dataset_type=dataset_type,
            crop_type=crop_type,
            size=size,
            resize_mode="lanczos",
            clamp_zero_one=True,
        )
        if split in ["val", "test"]:
            assert crop_type in [
                "central",
                "short_side_resize_central",
            ], f"Only central crops are supported for {split}."
            assert h_flip_prob is None, f"Horizontal flips are not supported for {split}."
            resize_segmentation = CropResize(
                dataset_type=dataset_type,
                crop_type=crop_type,
                size=mask_size,
                resize_mode="nearest-exact",
            )
    else:
        resize_input = Resize(size=size, mode="lanczos", clamp_zero_one=True)
        resize_segmentation = Resize(size=mask_size, mode="nearest-exact")

    mean, std = _get_normalization_stats(config.normalization)
    normalize = Normalize(dataset_type=dataset_type, mean=mean, std=std)
    input_transform = tvt.Compose(
        [
            ToTensorInput(dataset_type=dataset_type),
            resize_input,
            normalize,
        ]
    )
    if h_flip_prob is not None:
        input_transform.transforms.append(
            RandomHorizontalFlip(dataset_type=dataset_type, p=h_flip_prob)
        )
    if config.get("num_classes") is not None:
        segmentation_transformation = tvt.Compose(
            [
                ToTensorMask(),
                # Clamp the objects IDs of masks which should not theoretically be there
                tvt.Lambda(
                    lambda x: torch.where(
                        x >= config.num_classes, torch.tensor(0, dtype=x.dtype), x
                    )
                ),
                DenseToOneHotMask(num_classes=config.num_classes),
                resize_segmentation,
            ]
        )
    transforms = {transform_type: input_transform}

    if dataset == "movi":
        if "target_size" in config:
            target_size = _to_2tuple(config.target_size)
            transforms[f"target_{transform_type}"] = tvt.Compose(
                [
                    ToTensorInput(dataset_type=dataset_type),
                    Resize(size=target_size, mode="lanczos", clamp_zero_one=True),
                    normalize,
                ]
            )
        if config.get("num_classes") is not None:
            transforms["segmentations"] = segmentation_transformation
    elif dataset == "davis":
        if "target_size" in config:
            raise NotImplementedError("Separate targets not implemented for transform `davis`")
        if config.get("num_classes") is not None:
            transforms["segmentations"] = segmentation_transformation
    elif dataset == "coco":
        if "target_size" in config:
            raise NotImplementedError("Separate targets not implemented for transform `coco`")
        if config.get("num_classes") is not None:
            transforms["segmentations"] = tvt.Compose(
                [COCOToBinary(num_classes=config.num_classes), resize_segmentation]
            )
    elif dataset == "ytvis":
        if "target_size" in config:
            raise NotImplementedError("Separate targets not implemented for transform `ytvis`")

        if config.get("num_classes") is not None:
            transforms["segmentations"] = segmentation_transformation

    elif dataset == "dummy" or dataset == "dummyimage":
        if transform_type == "image":
            transforms["image"] = tvt.Compose(
                [
                    tvt.ToTensor(),
                    normalize,
                ]
            )
            transforms["masks"] = tvt.Compose(
                [
                    ToTensorMask(),
                    DenseToOneHotMask(num_classes=config.num_classes),
                ]
            )
        elif transform_type == "video":
            transforms["video"] = tvt.Compose(
                [
                    ToTensorInput(dataset_type=dataset_type),
                    normalize,
                ]
            )
            transforms["masks"] = tvt.Compose(
                [
                    ToTensorMask(),
                    DenseToOneHotMask(num_classes=config.num_classes),
                ]
            )
    else:
        raise ValueError(f"Unknown dataset transforms module `{dataset}`")
    if dataset != "dummy":
        # At this point in the transforms, videos are in CFHW format.
        # Now reorder to FCHW format.
        if dataset_type == "video":
            transforms[transform_type].transforms.append(CFHWToFCHWFormat())
            if f"target_{transform_type}" in transforms:
                transforms[f"target_{transform_type}"].transforms.append(CFHWToFCHWFormat())

        # We transform image-video datasets as one frame video
        # So need to remove first dimension in the end
        if transform_type == "image" and dataset_type == "video":
            squeeze_video_dim = partial(torch.squeeze, dim=0)
            for tf in transforms.values():
                tf.transforms.append(squeeze_video_dim)

    return transforms


def build_with_depth(config):
    transforms = dict(build(config))
    transforms.pop("video", None)
    return VideoDepthSampleTransform(config), transforms or None

def _to_2tuple(val):
    if val is None:
        return None
    elif isinstance(val, int):
        return (val, val)
    else:
        return val


class CFHWToFCHWFormat:
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.permute(tensor, dims=(1, 0, 2, 3))


class ToTensorInput:
    def __init__(self, dataset_type) -> None:
        self.dataset_type = dataset_type
        if dataset_type == "video":
            self.to_cfhw_tensor = transforms_video.ToTensorVideo()

    def __call__(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(array)
        if self.dataset_type == "video":
            tensor = self.to_cfhw_tensor(tensor)
        elif self.dataset_type == "image":
            tensor = tvt_functional.convert_image_dtype(tensor, dtype=torch.float)
            tensor = tensor.permute(2, 0, 1)
        return tensor


class ToTensorFloatVideo:
    def __call__(self, array: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = array if torch.is_tensor(array) else torch.from_numpy(array)
        if tensor.ndim != 4 or tensor.shape[-1] != 1:
            raise ValueError(
                "Expected depth video with shape [T, H, W, 1], "
                f"got {tuple(tensor.shape)}."
            )
        return tensor.permute(3, 0, 1, 2).float()


def _normalize_depth_tensor(
    depth: torch.Tensor, stats: np.ndarray | torch.Tensor
) -> torch.Tensor:
    stats_tensor = stats if torch.is_tensor(stats) else torch.as_tensor(stats)
    stats_tensor = stats_tensor.to(device=depth.device, dtype=depth.dtype).reshape(-1)
    if stats_tensor.numel() != 2:
        raise ValueError(
            f"Expected depth stats with 2 values, got shape {tuple(stats_tensor.shape)}."
        )

    low = float(stats_tensor[0].item())
    high = float(stats_tensor[1].item())
    valid = torch.isfinite(depth)
    if not bool(torch.any(valid)) or (not np.isfinite(low)) or (not np.isfinite(high)) or high <= low:
        return torch.zeros_like(depth)

    depth = torch.clamp(depth, min=low, max=high)
    depth = (depth - low) / (high - low)
    return torch.where(valid, depth, torch.zeros_like(depth))


class Normalize:
    def __init__(self, dataset_type: str, mean, std):
        if dataset_type == "image":
            self.norm = tvt.Normalize(mean=mean, std=std)
        elif dataset_type == "video":
            self.norm = transforms_video.NormalizeVideo(mean=mean, std=std)
        else:
            ValueError(f"Not valid dataset type: {dataset_type}")

    def __call__(self, tensor) -> torch.Tensor:
        return self.norm(tensor)


class CorruptDepth:
    """Corrupt depth targets to mimic monocular depth failures (training only).

    Input: per-video normalized depth in [0, 1], shape [C=1, T, H, W].
    - blur: Gaussian blur of each frame with std `sigma` pixels (lost or blurred object boundaries).
    - distortion: add a smooth random field, `amplitude * f` with f in [-1, 1] interpolated from a
      `grid_size` x `grid_size` grid, the same for all frames of a video (wrong relative depth), then
      clamp to [0, 1].
    """

    def __init__(self, type: str, sigma: float = 8.0, amplitude: float = 0.25, grid_size: int = 4):
        if type not in ("blur", "distortion"):
            raise ValueError(f"Unknown depth corruption `{type}`")
        self.type, self.sigma, self.amplitude, self.grid_size = type, sigma, amplitude, grid_size

    def __call__(self, depth: torch.Tensor) -> torch.Tensor:
        if self.type == "blur":
            kernel_size = 2 * math.ceil(3 * self.sigma) + 1
            frames = depth.transpose(0, 1)  # [T, 1, H, W]
            frames = tvt_functional.gaussian_blur(frames, kernel_size, self.sigma)
            return frames.transpose(0, 1)
        grid = torch.empty(1, 1, self.grid_size, self.grid_size).uniform_(-1, 1)
        field = torch.nn.functional.interpolate(grid, size=depth.shape[-2:], mode="bicubic", align_corners=True)
        field = field.clamp(-1, 1).to(dtype=depth.dtype)[0]  # [1, H, W], broadcast over frames
        return (depth + self.amplitude * field.unsqueeze(1)).clamp(0, 1)


class VideoDepthSampleTransform:
    def __init__(self, config) -> None:
        dataset_split = config.name.split("_")
        assert len(dataset_split) == 2, "name should be in 'dataset_split' format"
        dataset, _ = dataset_split
        dataset_type = DATASET_TYPES[dataset]
        if dataset_type != "video":
            raise ValueError("Depth side-channel is only supported for video datasets.")

        crop_type = config.get("crop_type", None)
        h_flip_prob = config.get("h_flip_prob", None)
        self.normalize_depth_per_video = config.get("normalize_depth_per_video", True)
        size = _to_2tuple(config.input_size)
        mean, std = _get_normalization_stats(config.normalization)

        if crop_type is not None:
            self.video_resize = CropResize(
                dataset_type="video",
                crop_type=crop_type,
                size=size,
                resize_mode="lanczos",
                clamp_zero_one=True,
            )
            self.depth_resize = CropResize(
                dataset_type="video",
                crop_type=crop_type,
                size=size,
                resize_mode="bilinear",
                clamp_zero_one=False,
            )
        else:
            self.video_resize = Resize(size=size, mode="lanczos", clamp_zero_one=True)
            self.depth_resize = Resize(size=size, mode="bilinear", clamp_zero_one=False)

        self.video_flip = (
            RandomHorizontalFlip(dataset_type="video", p=h_flip_prob)
            if h_flip_prob is not None
            else None
        )
        self.depth_flip = (
            RandomHorizontalFlip(dataset_type="video", p=h_flip_prob)
            if h_flip_prob is not None
            else None
        )
        self.video_to_tensor = ToTensorInput(dataset_type="video")
        self.depth_to_tensor = ToTensorFloatVideo()
        self.video_normalize = Normalize(dataset_type="video", mean=mean, std=std)
        self.depth_normalize = (
            Normalize(dataset_type="video", mean=DEPTH_DEFAULT_MEAN, std=DEPTH_DEFAULT_STD)
            if self.normalize_depth_per_video
            else None
        )
        self.to_fchw = CFHWToFCHWFormat()
        corruption = config.get("depth_corruption", None)
        if corruption is not None and not self.normalize_depth_per_video:
            raise ValueError("depth_corruption expects normalize_depth_per_video: true (depth in [0, 1])")
        self.depth_corruption = CorruptDepth(**corruption) if corruption is not None else None

    @staticmethod
    def _apply_shared_random_transform(
        video: torch.Tensor,
        depth: torch.Tensor,
        video_transform,
        depth_transform,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        py_state = random.getstate()
        torch_state = torch.random.get_rng_state()
        video = video_transform(video)
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)
        depth = depth_transform(depth)
        return video, depth

    def __call__(self, sample: Dict[str, np.ndarray | torch.Tensor]):
        video = self.video_to_tensor(sample["video"])
        depth = self.depth_to_tensor(sample["depth"])

        video, depth = self._apply_shared_random_transform(
            video, depth, self.video_resize, self.depth_resize
        )
        if self.video_flip is not None and self.depth_flip is not None:
            video, depth = self._apply_shared_random_transform(
                video, depth, self.video_flip, self.depth_flip
            )

        sample["video"] = self.to_fchw(self.video_normalize(video))
        if self.normalize_depth_per_video:
            if "depth_stats" not in sample:
                raise KeyError(
                    "Depth normalization requires `depth_stats.npy` in the shard. "
                    "Regenerate shards with depth stats or disable normalize_depth_per_video."
                )
            depth = _normalize_depth_tensor(depth, sample["depth_stats"])
            if self.depth_corruption is not None:
                depth = self.depth_corruption(depth)
            depth = self.depth_normalize(depth)
        sample["depth"] = self.to_fchw(depth)
        return sample


class RandomHorizontalFlip:
    """
    Flip the video or image clip along the horizonal direction with a given probability
    Args:
        p (float): probability of the clip being flipped. Default value is 0.5
    """

    def __init__(self, dataset_type: str, p: float = 0.5):
        if dataset_type == "image":
            self.flip = tvt.RandomHorizontalFlip(p)
        elif dataset_type == "video":
            self.flip = transforms_video.RandomHorizontalFlipVideo(p)
        else:
            ValueError(f"Not valid dataset type: {dataset_type}")

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.flip(tensor)


class CropResize:
    def __init__(
        self,
        dataset_type: str,
        crop_type: str,
        size: int,
        resize_mode: str,
        clamp_zero_one: bool = False,
        crop_params: Optional[Dict] = None,
    ):
        assert crop_type in [
            "random",
            "central",
            "short_side_resize_central",
            "short_side_resize_random",
        ]
        if crop_type == "random" and crop_params is None:
            crop_params = {}

        if dataset_type == "video":
            self.crop_resize = get_video_crop_resize(
                crop_type, crop_params, size, resize_mode, clamp_zero_one
            )

        elif dataset_type == "image":
            self.crop_resize = get_image_crop_resize(
                crop_type, crop_params, size, resize_mode, clamp_zero_one
            )
        else:
            raise ValueError(f"Unknown dataset_type dataset_type={dataset_type}")
        if clamp_zero_one and crop_type == "random" and resize_mode == "bicubic":
            # we clamp here only random crops
            # because central are already croped in Resize
            self.crop_resize = tvt.Compose([self.crop_resize, partial(torch.clamp, min=0, max=1)])

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.crop_resize(tensor)


def get_image_crop_resize(crop_type, crop_params, size, resize_mode, clamp_zero_one):
    if crop_type == "short_side_resize_random":
        short_side_resize = Resize(
            size,
            resize_mode,
            clamp_zero_one=clamp_zero_one,
            short_side_scale=True,
        )
        crop = tvt.RandomCrop(size=size)
        return tvt.Compose([short_side_resize, crop])
    elif crop_type == "central":
        central_crop = CenterFullCrop()
        resize = Resize(size, resize_mode, clamp_zero_one=clamp_zero_one)
        return tvt.Compose([central_crop, resize])
    elif crop_type == "short_side_resize_central":
        short_side_resize = Resize(
            size, resize_mode, clamp_zero_one=clamp_zero_one, short_side_scale=True
        )
        central_crop = CenterFullCrop()
        return tvt.Compose([short_side_resize, central_crop])
    elif crop_type == "random":
        return tvt.RandomResizedCrop(
            size=size,
            interpolation=tvt_functional.InterpolationMode[resize_mode.upper()],
            **crop_params,
        )
    else:
        ValueError(f"Not valid crop_type {crop_type}")


def get_video_crop_resize(crop_type, crop_params, size, resize_mode, clamp_zero_one):
    if crop_type == "central":
        central_crop = transforms_video.CenterFullCropVideo()
        resize = Resize(size, resize_mode, clamp_zero_one=clamp_zero_one)
        return tvt.Compose([central_crop, resize])
    elif crop_type == "short_side_resize_central":
        short_side_resize = Resize(
            size,
            resize_mode,
            clamp_zero_one=clamp_zero_one,
            short_side_scale=True,
        )
        central_crop = transforms_video.CenterFullCropVideo()
        return tvt.Compose([short_side_resize, central_crop])
    elif crop_type == "random":
        return transforms_video.RandomResizedCropVideo(
            size=size,
            interpolation_mode=resize_mode,
            **crop_params,
        )
    elif crop_type == "short_side_resize_random":
        short_side_resize = Resize(
            size,
            resize_mode,
            clamp_zero_one=clamp_zero_one,
            short_side_scale=True,
        )
        crop = transforms_video.RandomCropVideo(size)
        return tvt.Compose(
            [
                short_side_resize,
                crop,
            ]
        )
    else:
        ValueError(f"Not valid crop_type {crop_type}")


class Resize:
    def __init__(
        self,
        size: int,
        mode: str,
        clamp_zero_one: bool = False,
        short_side_scale: bool = False,
    ):

        self.mode = mode
        self.clamp_zero_one = clamp_zero_one
        self.short_side_scale = short_side_scale
        if short_side_scale:
            if isinstance(size, Sequence):
                assert size[0] == size[1]
                self.size = size[0]
            elif isinstance(size, int):
                self.size = size
            else:
                raise ValueError(f"size should be int or tuple but got {size}")
        else:
            self.size = size

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        is_image = len(tensor.shape) == 3
        if is_image:
            tensor = tensor[None]
        is_bool = False
        if tensor.dtype == torch.bool:
            is_bool = True
            tensor = tensor.to(torch.uint8)
        if self.short_side_scale:
            tensor = self.scale_short_side(tensor)
        elif self.mode == "lanczos":
            # Process a batch of images
            if len(tensor.shape) == 4 and tensor.shape[2:] != self.size:
                # Assume RGB dimension is 0
                images = []
                tensor = tensor.cpu()
                for image_idx in range(tensor.shape[1]):
                    # Convert to PIL => resize => back to tensor
                    pil_img = tvt_functional.to_pil_image(tensor[:, image_idx])
                    pil_resized = tvt_functional.resize(pil_img, self.size, interpolation=tvt_functional.InterpolationMode.LANCZOS)
                    images.append(tvt_functional.to_tensor(pil_resized))
                images = torch.stack(images, dim=1)
                tensor = images.to(tensor.device)
            elif len(tensor.shape) == 3 and tensor.shape[1:] != self.size:
                # Convert to PIL => resize => back to tensor
                pil_img = tvt_functional.to_pil_image(tensor.cpu())
                pil_resized = tvt_functional.resize(pil_img, self.size, interpolation=tvt_functional.InterpolationMode.LANCZOS)
                tensor = tvt_functional.to_tensor(pil_resized).unsqueeze(0).to(tensor.device)
        else:
            tensor = torch.nn.functional.interpolate(tensor, size=self.size, mode=self.mode)
        if self.clamp_zero_one and self.mode in ["bicubic", "lanczos"]:
            tensor = torch.clamp(tensor, min=0, max=1)
        if is_bool:
            tensor = tensor.to(torch.bool)
        if is_image:
            tensor = tensor[0]
        return tensor

    def scale_short_side(self, tensor: torch.Tensor) -> torch.Tensor:
        """Scales the shorter spatial dim to the given size.

        To maintain aspect ratio, the longer side is then scaled accordingly.

        Args:
            tensor: A 4D tensor of shape (C, T, H, W) or (C, B, H, W)

        Returns:
            tensor: Tensor with scaled spatial dims.
        """
        assert len(tensor.shape) == 4
        _, _, h, w = tensor.shape
        if w < h:
            new_h = int(math.floor((float(h) / w) * self.size))
            new_w = self.size
        else:
            new_h = self.size
            new_w = int(math.floor((float(w) / h) * self.size))
        
        if self.mode == "lanczos":
            # PIL fallback for Lanczos
            frames = []
            for i in range(tensor.shape[1]):
                # Extract (C, H, W) slice for this frame
                img_tensor = tensor[:, i, :, :]
                
                # Convert to PIL -> Resize -> Tensor
                img = tvt_functional.to_pil_image(img_tensor)
                img = tvt_functional.resize(
                    img, 
                    [new_h, new_w], 
                    interpolation=tvt_functional.InterpolationMode.LANCZOS
                )
                frames.append(tvt_functional.to_tensor(img))
            
            # Stack back along Time dimension (dim 1)
            # to_tensor returns (C, H, W), so stack(dim=1) -> (C, T, H, W)
            tensor = torch.stack(frames, dim=1).to(tensor.device)

            if self.clamp_zero_one:
                tensor = torch.clamp(tensor, 0.0, 1.0)

            return tensor

        # interpolate handles (C, T, H, W) natively
        return torch.nn.functional.interpolate(tensor, size=(new_h, new_w), mode=self.mode)


class CenterFullCrop:
    def __call__(self, img):
        """
        Args:
            image (torch.tensor): Image to be cropped. Size is (C, H, W)
        Returns:
            torch.tensor: central cropping of image. Size is
            (C, crop_size, crop_size)
        """
        min_size = int(min(img.shape[1:]))
        crop_size = (min_size, min_size)
        return tvt.functional.center_crop(img, crop_size)


class ToTensorMask:
    """Transform masks from numpy array uint8 array to float tensor."""

    def __call__(self, mask: np.ndarray):
        assert mask.shape[-1] == 1
        return torch.from_numpy(mask).squeeze(-1).to(torch.float32)


class COCOToBinary:
    """Transform COCO masks to stardart binary form with shape (I, H, W)."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes

    def __call__(self, mask: torch.Tensor):
        num_obj, h, w = mask.shape
        mask_binary = torch.zeros(self.num_classes, h, w, dtype=torch.bool)
        mask = torch.from_numpy(mask != 0).to(torch.bool)
        mask_binary[:num_obj] = mask
        return mask_binary


class DenseToOneHotMask:
    """Transform dense mask of shape (..., H, W) to (..., I, H, W).

    Potentially removes one-hot dim that corresponds to zeros.
    It is useful if all the instances are non-zero encoded,
    whereas zeros correspond to unlabeled pixels (e.g. in DAVIS dataset).
    """

    def __init__(self, num_classes: int, remove_zero_masks: bool = False):
        self.num_classes = num_classes
        self.remove_zero_masks = remove_zero_masks

    def __call__(self, mask: torch.Tensor):
        if self.remove_zero_masks:
            mask_oh = torch.nn.functional.one_hot(mask.to(torch.long), self.num_classes + 1)
            mask_oh = mask_oh[..., 1:]
        else:
            mask_oh = torch.nn.functional.one_hot(mask.to(torch.long), self.num_classes)
        if mask_oh.dim() == 3:
            mask_oh = mask_oh.permute(2, 0, 1)
        elif mask_oh.dim() == 4:
            mask_oh = mask_oh.permute(0, 3, 1, 2)
        return mask_oh.to(torch.bool)


class Denormalize:
    """
    Denormalization transform for both image and video inputs.

    In case of videos, expected format is FCHW
    as we apply Denormalize after switch from CFHW to FCHW.
    """

    def __init__(self, input_type, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD) -> None:
        if input_type == "video":
            denormalize = transforms_video.DenormalizeVideo(mean=mean, std=std)
            self.denormalize = tvt.Compose(
                [
                    Rearrange("F C H W -> C F H W"),
                    denormalize,
                    Rearrange("C F H W -> F C H W"),
                ]
            )

        elif input_type == "image":
            self.denormalize = DenormalizeImage(mean=mean, std=std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.denormalize(tensor)


class DenormalizeImage(tvt.Normalize):
    def __init__(self, mean, std):
        new_mean = [-m / s for m, s in zip(mean, std)]
        new_std = [1 / s for s in std]
        super().__init__(new_mean, new_std)
