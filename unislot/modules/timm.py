"""timm patches applied at import time.

Backbones are created with `timm.create_model` from the names in the configs (e.g.
`vit_base_patch16_224.dino`). This module only patches timm so that its ViTs can be traced with
`torch.fx` (used to extract intermediate features, see `unislot.modules.encoders.TimmExtractor`).
"""
import math
from typing import List, Optional

import timm
import torch
from torch import nn


def patch_timm_for_fx_tracing():
    """Patch timm to allow torch.fx tracing."""

    def resample_abs_pos_embed(
        posemb,
        new_size: List[int],
        old_size: Optional[List[int]] = None,
        num_prefix_tokens: int = 1,
        interpolation: str = "bicubic",
        antialias: bool = True,
        verbose: bool = False,
    ):
        """From timm.layers.pos_embed.resample_abs_pose_embed.

        To avoid control flow using dynamic variables, the check returning early for same size
        is not executed.
        """
        # sort out sizes, assume square if old size not provided
        num_pos_tokens = posemb.shape[1]

        if old_size is None:
            hw = int(math.sqrt(num_pos_tokens - num_prefix_tokens))
            old_size = hw, hw

        if num_prefix_tokens:
            posemb_prefix, posemb = posemb[:, :num_prefix_tokens], posemb[:, num_prefix_tokens:]
        else:
            posemb_prefix, posemb = None, posemb

        # do the interpolation
        embed_dim = posemb.shape[-1]
        orig_dtype = posemb.dtype
        posemb = posemb.float()  # interpolate needs float32
        posemb = posemb.reshape(1, old_size[0], old_size[1], -1).permute(0, 3, 1, 2)
        posemb = nn.functional.interpolate(
            posemb, size=new_size, mode=interpolation, antialias=antialias
        )
        posemb = posemb.permute(0, 2, 3, 1).reshape(1, -1, embed_dim)
        posemb = posemb.to(orig_dtype)

        # add back extra (class, etc) prefix tokens
        if posemb_prefix is not None:
            posemb = torch.cat([posemb_prefix, posemb], dim=1)

        return posemb

    # Monkey patch method in vision transformer
    timm.models.vision_transformer.resample_abs_pos_embed = resample_abs_pos_embed


torch.fx.wrap("int")  # Needed to allow tracing with int()
patch_timm_for_fx_tracing()
