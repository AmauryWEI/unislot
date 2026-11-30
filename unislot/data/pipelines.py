import abc
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import webdataset as wds

from unislot.data import transforms
from unislot.data.utils import remap_dict
from unislot.utils import config_as_kwargs


def build(config, name: Optional[str] = "VideoPipeline", **kwargs):
    name = config.get("name") or name
    if name in ("video", "VideoPipeline"):
        keys = tuple(config.get("keys") or ())
        sample_transform = None
        if config.transforms and "depth" in keys:
            sample_transform, tfs = transforms.build_with_depth(config.transforms)
        else:
            tfs = transforms.build(config.transforms) if config.transforms else None
        pipeline = VideoPipeline(
            transforms=tfs,
            sample_transform=sample_transform,
            **config_as_kwargs(config, to_filter=("transforms",), defaults=kwargs),
        )
    elif name in ("image", "ImagePipeline"):
        tfs = transforms.build(config.transforms) if config.transforms else None
        pipeline = ImagePipeline(
            transforms=tfs,
            **config_as_kwargs(config, to_filter=("transforms",), defaults=kwargs),
        )
    else:
        raise ValueError(f"Unknown pipeline `{name}`")

    return pipeline


class DataPipeline(abc.ABC):
    """Abstract base class for data pipelines.

    A data pipeline defines how a stream of raw data samples is transformed to the stream of
    output samples.
    """

    def __init__(self, keys: Optional[Tuple[str]]):
        self._keys = keys

    @property
    def keys(self) -> Optional[Tuple[str]]:
        """Keys of properties to keep in dataset after filtering."""
        return self._keys

    @abc.abstractmethod
    def get_num_samples(self, num_orig_samples: int) -> Optional[int]:
        """Number of samples after pipeline is applied, given original number of samples in dataset.

        If number can not be computed, may return `None`.
        """
        ...

    @abc.abstractmethod
    def apply(self, dataset: wds.WebDataset) -> wds.WebDataset:
        """Apply pipeline to dataset.

        Input dataset contains dicts of samples after decoding.
        """
        ...


class ImagePipeline(DataPipeline):
    def __init__(
        self,
        transforms: Dict[str, Optional[Callable]] = None,
        sample_transform: Optional[Callable] = None,
        keys: Optional[Tuple[str]] = None,
        is_video_dataset: bool = True,
        video_size: Optional[int] = None,
        one_frame_per_video: bool = False,
        shuffle: bool = False,
        shuffle_size: int = 1000,
        duplicate: Optional[Dict[str, str]] = None,
    ):
        super().__init__(keys)
        self.transforms = transforms
        self.sample_transform = sample_transform
        self.video_size = video_size
        self.shuffle = shuffle
        self.shuffle_size = shuffle_size
        self.is_video_dataset = is_video_dataset
        self.one_frame_per_video = one_frame_per_video
        self.duplicate = duplicate

    def get_num_samples(self, num_orig_samples: int) -> Optional[int]:
        if self.video_size is not None:
            return num_orig_samples * self.video_size
        else:
            return None  # Can not provide the number of samples

    def apply(self, dataset: wds.WebDataset) -> wds.WebDataset:
        if self.is_video_dataset:
            split_fn = partial(
                split_to_chunks,
                keys_to_split=self.keys,
                chunk_size=1,
                shuffle=self.shuffle,
                one_chunk_per_video=self.one_frame_per_video,
            )
            dataset = dataset.compose(split_fn)
            rename_video = partial(remap_dict, rename_dict={"video": "image"})
            dataset.map(rename_video)

        if self.shuffle:
            # First chunking, then shuffling
            dataset = dataset.shuffle(self.shuffle_size)

        if self.duplicate:
            dataset.map(partial(copy_dict_entries, copy_from_to=self.duplicate))

        if self.sample_transform is not None:
            dataset = dataset.map(self.sample_transform)

        if self.transforms is not None:
            dataset = dataset.map_dict(**self.transforms)

        return dataset


class VideoPipeline(DataPipeline):
    def __init__(
        self,
        transforms: Dict[str, Optional[Callable]] = None,
        sample_transform: Optional[Callable] = None,
        keys: Optional[Tuple[str]] = None,
        video_size: Optional[int] = None,
        chunk_size: int = 6,
        use_chunks: bool = True,
        sample_one_chunk_per_video: bool = False,
        filter_enter: bool = False,
        burn_in_frames: int = 0,
        shuffle: bool = False,
        shuffle_size: int = 100,
        duplicate: Optional[Dict[str, str]] = None,
    ):
        super().__init__(keys)
        self.transforms = transforms
        self.sample_transform = sample_transform
        self.video_size = video_size
        self.chunk_size = chunk_size
        self.use_chunks = use_chunks
        if sample_one_chunk_per_video and not use_chunks:
            raise ValueError("For sampling one chunk per video, use_chunks needs to be True")
        self.sample_one_chunk_per_video = sample_one_chunk_per_video
        self.filter_enter = filter_enter
        self.burn_in_frames = burn_in_frames
        if self.filter_enter:
            if not self.use_chunks:
                raise ValueError("For filtering entering objects, use_chunks needs to be True")
            if not 0 <= self.burn_in_frames < self.chunk_size:
                raise ValueError(
                    "For filtering entering objects, burn_in_frames must satisfy "
                    "0 <= burn_in_frames < chunk_size."
                )
        self.shuffle = shuffle
        self.shuffle_size = shuffle_size
        self.duplicate = duplicate

    def get_num_samples(self, num_orig_samples: int) -> Optional[int]:
        if self.filter_enter:
            return None
        if self.use_chunks:
            if self.sample_one_chunk_per_video:
                return num_orig_samples
            else:
                if self.video_size is not None:
                    return num_orig_samples * self.video_size // self.chunk_size
                else:
                    return None  # Can not provide the number of samples
        else:
            return num_orig_samples

    def apply(self, dataset: wds.WebDataset) -> wds.WebDataset:
        if self.filter_enter:
            raise ValueError(
                "VideoPipeline.apply() can not be used when filter_enter=True. Use "
                "apply_with_filter() instead."
            )

        if self.use_chunks:
            # If sampling chunks, need to shuffle as well to pick a random chunk
            shuffle = self.shuffle or self.sample_one_chunk_per_video
            split_fn = partial(
                split_to_chunks,
                keys_to_split=self.keys,
                shuffle=shuffle,
                one_chunk_per_video=self.sample_one_chunk_per_video,
                chunk_size=self.chunk_size,
            )
            dataset = dataset.compose(split_fn)

        return self._apply_postprocessing(dataset, deterministic=False)

    def apply_with_filter(
        self,
        dataset: wds.WebDataset,
        metadata_by_key: Dict[str, Dict[str, Any]],
        deterministic: bool,
    ) -> wds.WebDataset:
        if not self.filter_enter:
            raise ValueError("apply_with_filter() requires filter_enter=True.")

        split_fn = partial(
            split_to_chunks_with_filter,
            keys_to_split=self.keys,
            shuffle=self.shuffle and not deterministic,
            one_chunk_per_video=self.sample_one_chunk_per_video or deterministic,
            chunk_size=self.chunk_size,
            burn_in_frames=self.burn_in_frames,
            metadata_by_key=metadata_by_key,
            deterministic=deterministic,
            expected_video_size=self.video_size,
        )
        dataset = dataset.compose(split_fn)

        return self._apply_postprocessing(dataset, deterministic=deterministic)

    def get_num_filtered_samples(
        self, metadata_by_key: Dict[str, Dict[str, Any]], deterministic: bool = False
    ) -> int:
        if not self.filter_enter:
            raise ValueError("get_num_filtered_samples() requires filter_enter=True.")
        total = 0
        for metadata in metadata_by_key.values():
            video_size = self.video_size or len(metadata["entry_prefix"]) - 1
            valid_starts = compute_valid_chunk_starts(
                metadata["entry_prefix"],
                video_size,
                self.chunk_size,
                self.burn_in_frames,
            )
            if deterministic or self.sample_one_chunk_per_video:
                total += int(bool(valid_starts))
            else:
                total += len(valid_starts)

        return total

    def _apply_postprocessing(
        self, dataset: wds.WebDataset, deterministic: bool
    ) -> wds.WebDataset:
        if self.shuffle and not deterministic:
            # First chunking, then shuffling
            dataset = dataset.shuffle(self.shuffle_size)

        if self.duplicate:
            dataset.map(partial(copy_dict_entries, copy_from_to=self.duplicate))

        if self.sample_transform is not None:
            dataset = dataset.map(self.sample_transform)

        if self.transforms is not None:
            dataset = dataset.map_dict(**self.transforms)

        return dataset


def split_to_chunks(
    data,
    keys_to_split: Tuple[str],
    chunk_size: int,
    shuffle: bool,
    one_chunk_per_video: bool,
    axis: int = 0,
):
    """Split video to chunks with chunk_size size."""
    for sample in data:
        sample_key = sample["__key__"]
        video_size = sample[keys_to_split[0]].shape[0]

        num_chunks = video_size // chunk_size

        data_chunks = [
            np.array_split(
                sample[key],
                range(chunk_size, video_size, chunk_size),
                axis=axis,
            )[:num_chunks]
            for key in keys_to_split
        ]

        if shuffle:
            chunks_ids = np.random.permutation(range(num_chunks))
        else:
            chunks_ids = list(range(num_chunks))

        if one_chunk_per_video:
            chunks_ids = chunks_ids[:1]

        for chunk_id in chunks_ids:
            chunked_data = {
                split_key: data_key[chunk_id]
                for split_key, data_key in zip(keys_to_split, data_chunks)
            }
            for sample_field, value in sample.items():
                if sample_field in keys_to_split:
                    continue
                # Data that is not splitted is just repeated across all chunks
                chunked_data[sample_field] = value
            chunked_data["__key__"] = f"{sample_key}_{chunk_id}"
            yield chunked_data


def compute_valid_chunk_starts(
    entry_prefix: list[int],
    video_size: int,
    chunk_size: int,
    burn_in_frames: int,
) -> list[int]:
    if len(entry_prefix) < video_size + 1:
        raise ValueError(
            f"Metadata entry_prefix length {len(entry_prefix)} is too short for video size "
            f"{video_size}."
        )

    max_start = video_size - chunk_size
    if max_start < 0:
        return []

    valid_starts = []
    for start in range(max_start + 1):
        num_entries = entry_prefix[start + chunk_size] - entry_prefix[start + burn_in_frames]
        if num_entries == 0:
            valid_starts.append(start)

    return valid_starts


def split_to_chunks_with_filter(
    data,
    keys_to_split: Tuple[str],
    chunk_size: int,
    burn_in_frames: int,
    metadata_by_key: Dict[str, Dict[str, Any]],
    shuffle: bool,
    one_chunk_per_video: bool,
    deterministic: bool,
    expected_video_size: Optional[int],
    axis: int = 0,
):
    """Split videos into valid chunks whose prediction horizon contains no entry events."""
    for sample in data:
        sample_key = sample["__key__"]
        if sample_key not in metadata_by_key:
            raise KeyError(f"Missing filter metadata for video id {sample_key}.")

        if "video" in sample:
            video_size = sample["video"].shape[0]
        else:
            video_size = sample[keys_to_split[0]].shape[0]

        if expected_video_size is not None and video_size != expected_video_size:
            raise ValueError(
                f"Expected video size {expected_video_size}, but sample {sample_key} has "
                f"video size {video_size}."
            )

        valid_starts = compute_valid_chunk_starts(
            metadata_by_key[sample_key]["entry_prefix"],
            video_size,
            chunk_size,
            burn_in_frames,
        )
        if not valid_starts:
            continue

        if one_chunk_per_video:
            if deterministic:
                chunk_starts = [valid_starts[0]]
            else:
                chunk_starts = [int(np.random.choice(valid_starts))]
        elif shuffle:
            chunk_starts = list(np.random.permutation(valid_starts))
        else:
            chunk_starts = valid_starts

        for chunk_start in chunk_starts:
            chunked_data = {
                split_key: value[chunk_start : chunk_start + chunk_size]
                for split_key, value in sample.items()
                if split_key in keys_to_split
            }
            for sample_field, value in sample.items():
                if sample_field in keys_to_split:
                    continue
                chunked_data[sample_field] = value
            chunked_data["__key__"] = f"{sample_key}_{chunk_start}"
            yield chunked_data


def copy_dict_entries(dictionary: Dict[str, Any], copy_from_to: Dict[str, str]) -> Dict[str, Any]:
    for from_key, to_key in copy_from_to.items():
        dictionary[to_key] = dictionary[from_key]

    return dictionary
