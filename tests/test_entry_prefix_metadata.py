import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from data import (
    download_clevrer,
    download_davis2017,
    download_ytvis_2019,
    download_ytvis_2021,
)
from unislot.data.pipelines import VideoPipeline


class FakeYTVIS:
    def __init__(self):
        self.anns = {
            1: {"segmentations": [{"rle": 1}, {"rle": 1}, None, None, {"rle": 1}]},
            2: {"segmentations": [None, None, {"rle": 1}, {"rle": 1}, None]},
        }

    def getAnnIds(self, vidIds, iscrowd=False):
        return [1, 2]


class EntryPrefixMetadataTest(unittest.TestCase):
    def test_clevrer_prefix_uses_cropped_mask_visibility(self):
        blue_sphere = ("blue", "rubber", "sphere")
        red_cube = ("red", "metal", "cube")
        visible_objects = [
            [blue_sphere],
            [blue_sphere],
            [blue_sphere, red_cube],
            [blue_sphere, red_cube],
        ]

        self.assertEqual(
            download_clevrer._build_entry_prefix(visible_objects),
            [0, 0, 0, 1, 1],
        )

    def test_ytvis_prefix_counts_per_object_entries(self):
        ytvis = FakeYTVIS()
        expected = [0, 0, 0, 1, 1, 2]
        self.assertEqual(download_ytvis_2019._build_entry_prefix(ytvis, 7, 5), expected)
        self.assertEqual(download_ytvis_2021._build_entry_prefix(ytvis, 7, 5), expected)

    def test_davis_prefix_counts_new_mask_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for frame_id, mask in enumerate(
                (
                    np.array([[0, 1]], dtype=np.uint8),
                    np.array([[1, 2]], dtype=np.uint8),
                    np.array([[0, 2]], dtype=np.uint8),
                )
            ):
                Image.fromarray(mask).save(os.path.join(tmpdir, f"{frame_id:05d}.png"))

            self.assertEqual(download_davis2017._build_entry_prefix(tmpdir, 3), [0, 0, 1, 1])

    def test_filtered_count_accepts_variable_video_lengths(self):
        pipeline = VideoPipeline(
            keys=("video",),
            chunk_size=4,
            filter_enter=True,
            burn_in_frames=2,
            use_chunks=True,
        )
        metadata = {
            "short": {"entry_prefix": [0, 0, 0, 0, 0]},
            "long": {"entry_prefix": [0, 0, 0, 0, 0, 1, 1]},
        }

        self.assertEqual(pipeline.get_num_filtered_samples(metadata, deterministic=False), 2)


if __name__ == "__main__":
    unittest.main()
