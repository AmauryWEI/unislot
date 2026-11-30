from typing import Dict, List, Optional, Tuple, Union

import einops
import timm.layers.pos_embed
import torch
from torch import nn

from unislot.modules import networks, utils
from unislot.utils import config_as_kwargs, make_build_fn


@make_build_fn(__name__, "decoder")
def build(config, name: str):
    if name == "SpatialBroadcastDecoder":
        output_transform = None
        if config.get("output_transform"):
            output_transform = utils.build_module(config.output_transform)

        pos_embed = None
        if config.get("pos_embed"):
            pos_embed = utils.build_module(config.pos_embed)

        return SpatialBroadcastDecoder(
            backbone=utils.build_module(config.backbone, default_group="networks"),
            output_transform=output_transform,
            pos_embed=pos_embed,
            **config_as_kwargs(config, ("backbone", "output_transform", "pos_embed")),
        )
    elif name == "SpatialBroadcastDecoder3d":
        output_transform = None
        if config.get("output_transform"):
            output_transform = utils.build_module(config.output_transform)

        pos_embed = None
        if config.get("pos_embed"):
            pos_embed = utils.build_module(config.pos_embed)

        return SpatialBroadcastDecoder3d(
            backbone=utils.build_module(config.backbone, default_group="networks"),
            output_transform=output_transform,
            pos_embed=pos_embed,
            **config_as_kwargs(config, ("backbone", "output_transform", "pos_embed")),
        )
    elif name == "SlotMixerDecoder":
        output_transform = None
        if config.get("output_transform"):
            output_transform = utils.build_module(config.output_transform)

        return SlotMixerDecoder(
            allocator=utils.build_module(config.allocator, default_group="networks"),
            renderer=utils.build_module(config.renderer, default_group="networks"),
            output_transform=output_transform,
            pos_embed_mode=config.get("pos_embed_mode", "add"),
            **config_as_kwargs(
                config, ("allocator", "renderer", "output_transform", "pos_embed_mode")
            ),
        )
    else:
        return None


class MLPDecoder(nn.Module):
    """Decoder that reconstructs independently for every position and slot."""

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        hidden_dims: List[int],
        n_patches: int,
        activation: str = "relu",
        eval_output_size: Optional[Tuple[int]] = None,
        frozen: bool = False,
    ):
        super().__init__()
        self.outp_dim = outp_dim
        self.n_patches = n_patches
        self.eval_output_size = list(eval_output_size) if eval_output_size else None

        self.mlp = networks.MLP(
            inp_dim, outp_dim + 1, hidden_dims, activation=activation, frozen=frozen
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 1, n_patches, inp_dim) * inp_dim**-0.5)
        if frozen:
            self.pos_emb.requires_grad = False

    def forward(self, slots: torch.Tensor, s_pos, s_scale, slots_keep_decision) -> Dict[str, torch.Tensor]:
        bs, n_slots, dims = slots.shape

        if not self.training and self.eval_output_size is not None:
            pos_emb = timm.layers.pos_embed.resample_abs_pos_embed(
                self.pos_emb.squeeze(1),
                new_size=self.eval_output_size,
                num_prefix_tokens=0,
            ).unsqueeze(1)
        else:
            pos_emb = self.pos_emb

        slots = slots.view(bs, n_slots, 1, dims).expand(bs, n_slots, pos_emb.shape[2], dims)
        slots = slots + pos_emb

        recons, alpha = self.mlp(slots).split((self.outp_dim, 1), dim=-1)

        masks = torch.softmax(alpha, dim=1)

        # Adaptive Masking Logic
        if slots_keep_decision is not None:
            keep_mask = slots_keep_decision.view(bs, n_slots, 1, 1)
            
            # Zero out the masks for dropped slots
            masks = masks * keep_mask
            
            # Re-normalize so the remaining active slots sum to 1.0 per pixel
            # Add epsilon to avoid division by zero if all slots are dropped (rare)
            normalization_factor = masks.sum(dim=1, keepdim=True) + 1e-6
            masks = masks / normalization_factor

        recon = torch.sum(recons * masks, dim=1)

        return {"reconstruction": recon, "masks": masks.squeeze(-1)}


class SpatialBroadcastDecoder(nn.Module):
    """Decoder that reconstructs a spatial map independently per slot."""

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        backbone: nn.Module,
        initial_size: Union[int, Tuple[int, int]] = 8,
        normalize_mask: bool = False,
        patch_inputs: bool = True,
        backbone_dim: Optional[int] = None,
        pos_embed: Optional[nn.Module] = None,
        output_transform: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.patch_inputs = patch_inputs
        self.outp_dim = outp_dim
        self.normalize_mask = normalize_mask
        if isinstance(initial_size, int):
            self.initial_size = (initial_size, initial_size)
        else:
            self.initial_size = initial_size

        if pos_embed is None:
            self.pos_embed = utils.CoordinatePositionEmbed(inp_dim, self.initial_size)
        else:
            self.pos_embed = pos_embed

        self.backbone = backbone

        if output_transform is None:
            if backbone_dim is None:
                raise ValueError("Need to provide backbone dim if output_transform is unspecified")
            self.output_transform = nn.Conv2d(backbone_dim, outp_dim + 1, 1, 1)
        else:
            self.output_transform = output_transform

        self.init_parameters()

    def init_parameters(self):
        if isinstance(self.output_transform, nn.Conv2d):
            utils.init_parameters(self.output_transform)

    def forward(
            self,
            slots: torch.Tensor,
            s_pos: Optional[torch.Tensor] = None,
            s_scale: Optional[torch.Tensor] = None,
            slots_keep_decision: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
        bs, n_slots, _ = slots.shape

        slots = einops.repeat(slots, "b s d -> b s d h w", h=self.initial_size[0], w=self.initial_size[1]).contiguous()
        slots = self.pos_embed(slots, positions=s_pos, scales=s_scale)
        slots = einops.rearrange(slots, "b s d h w-> (b s) d h w").contiguous()

        # Spatial Broadcast Decoding + Deconvolution
        features = self.backbone(slots)
        outputs = self.output_transform(features) # [bs * n_slots, outp_dim + 1, H, W]

        # Split reconstruction dimensions and alpha dimension
        outputs = outputs.view(bs, n_slots, self.outp_dim + 1, outputs.shape[2], outputs.shape[3])
        recons = outputs[:, :, :self.outp_dim, :, :] # [bs, n_slots, outp_dim, H, W]
        alpha = outputs[:, :, -1:, :, :] # [bs, n_slots, 1, H, W]

        # Compute soft masks
        masks = torch.softmax(alpha, dim=1)         # [bs, n_slots, 1, H, W]

        # Discard some slots (for adaptive mode)
        if slots_keep_decision is not None:
            masks = masks * slots_keep_decision.view(*slots_keep_decision.shape, 1, 1)
            if self.normalize_mask:
                # Equivalent to "mask_normalized" strategy from AdaSlot
                masks = masks / (masks.sum(dim=1, keepdim=True) + 1e-5)

        # Compute final reconstruction
        recon = torch.sum(recons * masks, dim=1)    # [bs, outp_dim, H, W]

        if self.patch_inputs:
            # Flatten spatial grid back to patch dimension
            recon = recon.view(bs, self.outp_dim, -1).permute(0, 2, 1) # [bs, H*W, outp_dim]
            masks = masks.squeeze().view(bs, n_slots, -1)

        return {"reconstruction": recon, "masks": masks.squeeze()}


class SpatialBroadcastDecoder3d(SpatialBroadcastDecoder):
    """SpatialBroadcastDecoder with one extra decoded depth channel."""

    def __init__(self, *args, backbone_dim: Optional[int] = None, output_transform: Optional[nn.Module] = None, **kwargs):
        super().__init__(*args, backbone_dim=backbone_dim, output_transform=output_transform, **kwargs)
        if output_transform is None:
            if backbone_dim is None:
                raise ValueError("Need to provide backbone dim if output_transform is unspecified")
            self.output_transform = nn.Conv2d(backbone_dim, self.outp_dim + 2, 1, 1)
            self.init_parameters()

    def forward(
        self,
        slots: torch.Tensor,
        s_pos: Optional[torch.Tensor] = None,
        s_scale: Optional[torch.Tensor] = None,
        slots_keep_decision: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bs, n_slots, _ = slots.shape

        slots = einops.repeat(
            slots, "b s d -> b s d h w", h=self.initial_size[0], w=self.initial_size[1]
        ).contiguous()
        slots = self.pos_embed(slots, positions=s_pos, scales=s_scale)
        slots = einops.rearrange(slots, "b s d h w-> (b s) d h w").contiguous()

        features = self.backbone(slots)
        outputs = self.output_transform(features)

        outputs = outputs.view(bs, n_slots, self.outp_dim + 2, outputs.shape[2], outputs.shape[3])
        recons = outputs[:, :, :self.outp_dim, :, :]
        recons_depth = outputs[:, :, self.outp_dim : self.outp_dim + 1, :, :]
        alpha = outputs[:, :, -1:, :, :]

        masks = torch.softmax(alpha, dim=1)

        if slots_keep_decision is not None:
            masks = masks * slots_keep_decision.view(*slots_keep_decision.shape, 1, 1)
            if self.normalize_mask:
                masks = masks / (masks.sum(dim=1, keepdim=True) + 1e-5)

        recon = torch.sum(recons * masks, dim=1)
        recon_depth = torch.sum(recons_depth * masks, dim=1)

        if self.patch_inputs:
            recon = recon.view(bs, self.outp_dim, -1).permute(0, 2, 1)
            recon_depth = recon_depth.view(bs, 1, -1).permute(0, 2, 1)
            masks = masks.squeeze().view(bs, n_slots, -1)

        return {
            "reconstruction": recon,
            "reconstruction_depth": recon_depth,
            "masks": masks.squeeze(),
        }


class SlotMixerDecoder(nn.Module):
    """Slot mixer decoder reconstructing jointly over all slots, but independent per position.

    Introduced in Sajjadi et al., 2022: Object Scene Representation Transformer,
    http://arxiv.org/abs/2206.06922
    """

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        embed_dim: int,
        n_patches: int,
        allocator: nn.Module,
        renderer: nn.Module,
        renderer_dim: Optional[int] = None,
        output_transform: Optional[nn.Module] = None,
        pos_embed_mode: Optional[str] = None,
        use_layer_norms: bool = False,
        norm_memory: bool = True,
        temperature: Optional[float] = None,
        eval_output_size: Optional[Tuple[int]] = None,
    ):
        super().__init__()
        self.allocator = allocator
        self.renderer = renderer
        self.eval_output_size = list(eval_output_size) if eval_output_size else None

        att_dim = max(embed_dim, inp_dim)
        self.scale = att_dim**-0.5 if temperature is None else temperature**-1
        self.to_q = nn.Linear(embed_dim, att_dim, bias=False)
        self.to_k = nn.Linear(inp_dim, att_dim, bias=False)

        if use_layer_norms:
            self.norm_k = nn.LayerNorm(inp_dim, eps=1e-5)
            self.norm_q = nn.LayerNorm(embed_dim, eps=1e-5)
            self.norm_memory = norm_memory
            if norm_memory:
                self.norm_memory = nn.LayerNorm(inp_dim, eps=1e-5)
            else:
                self.norm_memory = nn.Identity()
        else:
            self.norm_k = nn.Identity()
            self.norm_q = nn.Identity()
            self.norm_memory = nn.Identity()

        if output_transform is None:
            if renderer_dim is None:
                raise ValueError("Need to provide render_mlp_dim if output_transform is unspecified")
            self.output_transform = nn.Linear(renderer_dim, outp_dim)
        else:
            self.output_transform = output_transform

        if pos_embed_mode is not None and pos_embed_mode not in ("none", "add", "concat"):
            raise ValueError("If set, `pos_embed_mode` should be 'none', 'add' or 'concat'")
        self.pos_embed_mode = pos_embed_mode
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, embed_dim) * embed_dim**-0.5)
        self.init_parameters()

    def init_parameters(self):
        layers = [self.to_q, self.to_k]
        if isinstance(self.output_transform, nn.Linear):
            layers.append(self.output_transform)
        utils.init_parameters(layers, "xavier_uniform")

    def forward(self, 
                slots: torch.Tensor, 
                s_pos: Optional[torch.Tensor] = None,
                s_scale: Optional[torch.Tensor] = None,
                slots_keep_decision: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # Set inactive slots to 0 in adaptive mode 
        if slots_keep_decision is not None:
            slots = slots * slots_keep_decision

        if not self.training and self.eval_output_size is not None:
            pos_emb = timm.layers.pos_embed.resample_abs_pos_embed(
                self.pos_emb,
                new_size=self.eval_output_size,
                num_prefix_tokens=0,
            )
        else:
            pos_emb = self.pos_emb

        pos_emb = pos_emb.expand(len(slots), -1, -1)
        memory = self.norm_memory(slots)
        query_features = self.allocator(pos_emb, memory=memory)
        q = self.to_q(self.norm_q(query_features))  # B x P x D
        k = self.to_k(self.norm_k(slots))  # B x S x D

        dots = torch.einsum("bpd, bsd -> bps", q, k) * self.scale
        attn = dots.softmax(dim=-1)

        mixed_slots = torch.einsum("bps, bsd -> bpd", attn, slots)  # B x P x D

        if self.pos_embed_mode == "add":
            mixed_slots = mixed_slots + pos_emb
        elif self.pos_embed_mode == "concat":
            mixed_slots = torch.cat((mixed_slots, pos_emb), dim=-1)

        features = self.renderer(mixed_slots)
        recons = self.output_transform(features)

        return {"reconstruction": recons, "masks": attn.transpose(-2, -1)}


class InvariantMLPDecoder(nn.Module):
    """
    Decoder that uses UniversalSoftPositionEmbed to create a 
    relative coordinate system for each slot.
    """

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        hidden_dims: List[int],
        initial_size: Union[int, Tuple[int, int]],
        normalize_mask: bool = False,
        activation: str = "relu",
        frozen: bool = False,
    ):
        super().__init__()
        self.outp_dim = outp_dim
        self.normalize_mask = normalize_mask
        if isinstance(initial_size, int):
            self.initial_size = (initial_size, initial_size)
        else:
            self.initial_size = initial_size
        self.n_pixels = self.initial_size[0] * self.initial_size[1]
        
        # 1. Position Embedding
        # flatten=True is crucial because MLP works on a sequence of pixels
        self.pos_embed = utils.UniversalSoftPositionEmbed(
            hidden_size=inp_dim,
            resolution=self.initial_size,
            mode="reciprocal", 
            flatten=True 
        )
        
        # 2. The main pixel-wise MLP
        # Input dim is same as slot dim because pos_embed adds to the slot features
        self.mlp = networks.MLP(
            inp_dim, outp_dim + 1, hidden_dims, activation=activation, frozen=frozen
        )

    def forward(
        self, 
        slots: torch.Tensor, 
        s_pos: torch.Tensor, 
        s_scale: torch.Tensor, 
        slots_keep_decision: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        slots:   [B, N, D]
        s_pos:   [B, N, 2]
        s_scale: [B, N, 2]
        """
        bs, n_slots, slot_dim = slots.shape

        # 1. Expand slots to pixel grid: [B, N, L, D]
        # We need to do this so we can add the position embeddings pixel-wise
        slots_expanded = slots.unsqueeze(2).expand(-1, -1, self.n_pixels, -1)

        # 2. Add Relative Position Embeddings
        # The class handles the logic: (grid - s_pos) / s_scale
        # Returns: [B, N, L, D]
        decoder_input = self.pos_embed(
            inputs=slots_expanded, 
            positions=s_pos, 
            scales=s_scale
        )

        # 3. Decode (Independent per pixel)
        # [B, N, L, Out+1]
        out = self.mlp(decoder_input)
        
        recons, alpha = out.split((self.outp_dim, 1), dim=-1)

        # 4. Masking & Reconstruction
        masks = torch.softmax(alpha, dim=1) # [B, N, L, 1]

        if slots_keep_decision is not None:
            keep_mask = slots_keep_decision.view(bs, n_slots, 1, 1)
            masks = masks * keep_mask
            if self.normalize_mask:
                masks = masks / (masks.sum(dim=1, keepdim=True) + 1e-5)

        # Weighted Sum over slots
        recon = torch.sum(recons * masks, dim=1) # [B, L, Out]

        # Reshape masks for output: [B, N, H*W]
        masks = masks.squeeze(-1)

        return {"reconstruction": recon, "masks": masks}
