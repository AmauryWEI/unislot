import math
import sys
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from unislot.modules import networks
from unislot.modules import utils
from unislot.modules.utils import UniversalSoftPositionEmbed
from unislot.utils import config_as_kwargs, make_build_fn


@make_build_fn(__name__, "grouper")
def build(config, name: str):
    if name == "InvariantSlotAttention":
        pos_embed = None
        if config.get("pos_embed"):
            pos_embed = utils.build_module(config.pos_embed)

        return InvariantSlotAttention(
            pos_embed=pos_embed,
            **config_as_kwargs(config, ("pos_embed",)),
        )
    else:
        return None


class DynamoGRUCell(nn.Module):
    """
    A 1:1 drop-in replacement for nn.GRUCell that torch.compile loves.
    Uses standard PyTorch primitives so Dynamo can fuse them into a single kernel.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Parameter names match nn.GRUCell exactly for checkpoint compatibility
        self.weight_ih = nn.Parameter(torch.empty((3 * hidden_size, input_size)))
        self.weight_hh = nn.Parameter(torch.empty((3 * hidden_size, hidden_size)))
        self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for weight in self.parameters():
            nn.init.uniform_(weight, -stdv, stdv)

    def forward(self, input: torch.Tensor, hx: torch.Tensor) -> torch.Tensor:
        # 1. Linear transformations
        gi = F.linear(input, self.weight_ih, self.bias_ih)
        gh = F.linear(hx, self.weight_hh, self.bias_hh)

        # 2. Chunk into Reset, Input, and New gates
        i_r, i_i, i_n = gi.chunk(3, 1)
        h_r, h_i, h_n = gh.chunk(3, 1)

        # 3. Apply activations (Dynamo will fuse all of these!)
        resetgate = torch.sigmoid(i_r + h_r)
        inputgate = torch.sigmoid(i_i + h_i)
        newgate = torch.tanh(i_n + resetgate * h_n)

        # 4. Final hidden state
        hy = newgate + inputgate * (hx - newgate)
        return hy


class SlotAttention(nn.Module):
    def __init__(
        self,
        inp_dim: int,
        slot_dim: int,
        kvq_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        n_iters: int = 3,
        eps: float = 1e-8,
        use_gru: bool = True,
        use_mlp: bool = True,
        frozen: bool = False,
        return_masks_for_regularization: bool = False,
    ):
        super().__init__()
        assert n_iters >= 1

        if kvq_dim is None:
            kvq_dim = slot_dim
        self.to_k = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.to_v = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.to_q = nn.Linear(slot_dim, kvq_dim, bias=False)

        if use_gru:
            if sys.platform == "linux" and torch.cuda.is_available():
                # For aggressive Kernel Fusion with torch.compile on the cluster
                self.gru = DynamoGRUCell(input_size=kvq_dim, hidden_size=slot_dim)
            else:
                # For fast Eager Mode execution on Mac/Windows
                self.gru = nn.GRUCell(input_size=kvq_dim, hidden_size=slot_dim)
        else:
            assert kvq_dim == slot_dim
            self.gru = None

        if hidden_dim is None:
            hidden_dim = 4 * slot_dim

        if use_mlp:
            self.mlp = networks.MLP(
                slot_dim, slot_dim, [hidden_dim], initial_layer_norm=True, residual=True
            )
        else:
            self.mlp = None

        self.norm_features = nn.LayerNorm(inp_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)

        self.n_iters = n_iters
        self.eps = eps
        self.scale = kvq_dim**-0.5
        self.return_masks_for_regularization = return_masks_for_regularization

        if frozen:
            for param in self.parameters():
                param.requires_grad = False

    def step(
        self, slots: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Perform one iteration of slot attention."""
        slots = self.norm_slots(slots)
        queries = self.to_q(slots)

        dots = torch.einsum("bsd, bfd -> bsf", queries, keys) * self.scale
        pre_norm_attn = torch.softmax(dots, dim=1)
        masks_for_regularization = (
            torch.softmax(dots, dim=-1) if self.return_masks_for_regularization else None
        )
        attn = pre_norm_attn + self.eps
        attn = attn / attn.sum(-1, keepdim=True)

        updates = torch.einsum("bsf, bfd -> bsd", attn, values)

        if self.gru:
            updated_slots = self.gru(updates.flatten(0, 1), slots.flatten(0, 1))
            slots = updated_slots.unflatten(0, slots.shape[:2])
        else:
            slots = slots + updates

        if self.mlp is not None:
            slots = self.mlp(slots)

        return slots, pre_norm_attn, masks_for_regularization

    def forward(
        self, slots: torch.Tensor, features: torch.Tensor, n_iters: Optional[int] = None
    ):
        features = self.norm_features(features)
        keys = self.to_k(features)
        values = self.to_v(features)

        if n_iters is None:
            n_iters = self.n_iters

        masks_for_regularization = None
        for _ in range(n_iters):
            slots, pre_norm_attn, iteration_masks = self.step(slots, keys, values)
            if iteration_masks is not None:
                if masks_for_regularization is None:
                    masks_for_regularization = iteration_masks
                else:
                    masks_for_regularization = masks_for_regularization + iteration_masks

        output = {"slots": slots, "masks": pre_norm_attn}
        if masks_for_regularization is not None:
            output["masks_for_regularization"] = masks_for_regularization / n_iters
        return output


class InvariantSlotAttention(nn.Module):
    """Invariant slot attention module that iteratively performs cross-attention."""

    def __init__(
        self,
        inp_dim: int,
        slot_dim: int,
        num_slots: int,
        resolution: tuple[int, int],
        pos_embed: Optional[nn.Module] = None,
        kvq_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        n_iters: int = 3,
        eps: float = 1e-6,
        use_gru: bool = True,
        use_mlp: bool = True,
        frozen: bool = False,
    ):
        super().__init__()
        self.in_features = inp_dim
        self.num_iterations = n_iters
        self.slot_size = slot_dim
        hidden_dim = hidden_dim if hidden_dim is not None else 4 * slot_dim
        self.eps = eps
        self.attn_scale = self.slot_size**-0.5
        self.resolution = tuple(resolution)
        self.num_slots = num_slots

        if pos_embed:
            self.pos_emb = pos_embed
        else:
            # Default Invariant Slot Attention positional embedding
            self.pos_emb = UniversalSoftPositionEmbed(
                self.slot_size, resolution, mode="linear", flatten=True
            )

        self.norm_inputs = nn.LayerNorm(self.in_features)

        # Linear maps for the attention module.
        if kvq_dim is None:
            kvq_dim = slot_dim
        self.project_q = nn.Sequential(
            nn.LayerNorm(self.slot_size),
            nn.Linear(self.slot_size, kvq_dim, bias=False),
        )
        self.project_k = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.project_v = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.mlp_kv = nn.Sequential(
            nn.LayerNorm(self.slot_size),
            nn.Linear(self.slot_size, 2 * self.slot_size),
            nn.ReLU(),
            nn.Linear(2 * self.slot_size, self.slot_size),
        )

        # Slot update functions.
        if use_gru:
            if sys.platform == "linux" and torch.cuda.is_available():
                # For aggressive Kernel Fusion with torch.compile on the cluster
                self.gru = DynamoGRUCell(input_size=kvq_dim, hidden_size=slot_dim)
            else:
                # For fast Eager Mode execution on Mac/Windows
                self.gru = nn.GRUCell(input_size=kvq_dim, hidden_size=slot_dim)
        else:
            assert kvq_dim == slot_dim
            self.gru = None

        if use_mlp:
            self.mlp = nn.Sequential(
                nn.LayerNorm(self.slot_size),
                nn.Linear(self.slot_size, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, self.slot_size),
            )
        else:
            self.mlp = None

        if frozen:
            for param in self.parameters():
                param.requires_grad = False

    def forward(
        self,
        slots: torch.Tensor,
        inputs: torch.Tensor,  # = encoder features
        s_pos: Optional[torch.Tensor] = None,
        s_scale: Optional[torch.Tensor] = None,
        n_iters: Optional[int] = None,
    ) -> dict:
        """Forward function.

        Args:
            slots (torch.Tensor): [B, num_slots, C] slot inits.
            inputs (torch.Tensor): [B, N, C], flattened per-pixel features.
            s_pos (torch.Tensor): [B, num_slots, 1, 2]
            s_scale (torch.Tensor): [B, num_slots, 1, 2]
            n_iters (int | None): number of iterations
        """
        # `inputs` has shape [B, num_inputs, inputs_size].
        # `num_inputs` is actually the spatial dim of feature map (H*W)
        bs, num_inputs, inputs_size = inputs.shape
        num_slots = slots.shape[1]
        inputs = self.norm_inputs(inputs)
        # Shape (B, num_inputs, slot_size)
        k = self.project_k(inputs)
        v = self.project_v(inputs)
        # Shape (B, num_slots, num_inputs, slot_size)
        k = k.unsqueeze(1).repeat((1, num_slots, 1, 1))
        v = v.unsqueeze(1).repeat((1, num_slots, 1, 1))

        # Initialize the slots. Shape: [B, num_slots, slot_size].
        assert len(slots.shape) == 3

        # Multiple rounds of attention.
        if n_iters is None:
            n_iters = self.num_iterations
        for _ in range(n_iters):
            slots_prev = slots

            # Attention. Shape: [B, num_slots, slot_size].
            q = self.project_q(slots)

            invariant_k = self.mlp_kv(self.pos_emb(k, s_pos, s_scale))
            invariant_v = self.mlp_kv(self.pos_emb(v, s_pos, s_scale))

            attn_logits = self.attn_scale * torch.einsum(
                "bsnc,bsc->bns", invariant_k, q
            )
            pre_norm_attn = F.softmax(attn_logits, dim=-1)
            # `attn` has shape: [B, num_inputs, num_slots].

            # Normalize along spatial dim and do weighted mean.
            attn = pre_norm_attn + self.eps
            attn = attn / torch.sum(attn, dim=1, keepdim=True)
            updates = torch.einsum("bsnc,bns->bsc", invariant_v, attn)
            # `updates` has shape: [B, num_slots, slot_size].

            # Slot update.
            # GRU is expecting inputs of size (N, L)
            # so flatten batch and slots dimension
            if self.gru:
                slots = self.gru(
                    updates.view(bs * num_slots, self.slot_size),
                    slots_prev.reshape(bs * num_slots, self.slot_size),
                )
            else:
                slots = slots + updates
            slots = slots.view(bs, num_slots, self.slot_size)

            if self.mlp is not None:
                slots = slots + self.mlp(slots)  # Could be reduced to self.mlp(slots)

            attn_pos_scale = attn.permute(0, 2, 1)
            # Shape (1, 1, H*W, 2)
            grid_flattened = self.pos_emb.grid
            # Shape (B, N_slots, 2)
            s_pos = torch.einsum(
                "bsn,bsnd->bsd", attn_pos_scale, grid_flattened
            ) / attn_pos_scale.sum(dim=-1, keepdim=True)
            # Shape (1, N_slots, H*W, 2)
            grid_flattened = grid_flattened.repeat((1, num_slots, 1, 1))
            s_scale = torch.einsum(
                "bsn,bsnd->bsd",
                attn_pos_scale + 1e-8,
                torch.square(grid_flattened - s_pos.unsqueeze(2)),
            )
            s_scale = torch.sqrt(
                s_scale / (attn_pos_scale + 1e-8).sum(dim=-1, keepdim=True)
            )
            s_pos = s_pos.unsqueeze(2)
            s_scale = s_scale.unsqueeze(2)
            s_scale = s_scale.clip(0.01, 2.0)

        return {
            "slots": slots,
            "masks": pre_norm_attn.swapdims(1, 2),
            "s_pos": s_pos,
            "s_scale": s_scale,
        }

    @property
    def dtype(self):
        return self.project_k.weight.dtype

    @property
    def device(self):
        return self.project_k.weight.device
