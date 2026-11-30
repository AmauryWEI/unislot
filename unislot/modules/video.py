from typing import Any, Dict, List, Mapping, Optional

from omegaconf import OmegaConf
import torch
from torch import nn
import torch.nn.functional as F

from unislot.utils import make_build_fn
from unislot.modules.groupers import InvariantSlotAttention


@make_build_fn(__name__, "video module")
def build(config, name: str, **kwargs):
    pass  # No special module building needed


class LatentProcessor(nn.Module):
    """Updates latent state based on inputs and state and predicts next state."""

    def __init__(
        self,
        corrector: nn.Module,
        slot_dim: int,
        stochastic: bool = True,
        predictor: Optional[nn.Module] = None,
        gumbel_score_network: Optional[nn.Module] = None,
        state_key: str = "slots",
        first_step_corrector_args: Optional[Dict[str, Any]] = None,
        sample_gates: bool = True,
    ):
        super().__init__()
        self.corrector = corrector
        self.predictor = predictor
        self.state_key = state_key
        self.slot_dim = slot_dim
        self.stochastic = stochastic
        self.gumbel_score_network = gumbel_score_network
        self.sample_gates = sample_gates

        # Explicit boolean for torch.compile optimization
        self.use_first_step_corrector = first_step_corrector_args is not None

        # Convert OmegaConf to a standard Python dictionary for torch.compile optimization
        if self.use_first_step_corrector:
            self.first_step_corrector_args = OmegaConf.to_container(
                first_step_corrector_args, 
                resolve=True
            )
        else:
            self.first_step_corrector_args = None
        
        # Predict the (\mu, \sigma) to sample from the slots (stochastic SA)
        self.kernel_dist_layer = nn.Linear(slot_dim, slot_dim * 2)
        
        if isinstance(corrector, InvariantSlotAttention):
            self.init_s_pos = nn.Parameter(2 * torch.rand(1, corrector.num_slots, 2) - 1)
            self.init_s_scale = nn.Parameter(0.1 + 0.01 * torch.randn(1, corrector.num_slots, 2))
    
    def __reset_isa_pos_scale(self, batch_size: int) -> None:
        """Reset the position and scale (per-slot) of Invariant Slot Attention"""
        if not isinstance(self.corrector, InvariantSlotAttention):
            raise RuntimeError("Cannot reset ISA parameters; ISA is not used")
        self.s_pos = self.init_s_pos.expand(batch_size, -1, -1)
        self.s_pos = self.s_pos.clip(-1.0, 1.0).unsqueeze(2) # [B, num_slots, 1, 2]
        self.s_scale = self.init_s_scale.expand(batch_size, -1, -1)
        self.s_scale = self.s_scale.clip(0.01, 2.0).unsqueeze(2) # [B, num_slots, 1, 2]
    
    def _sample_dist(self, dist: torch.Tensor) -> torch.Tensor:
        """Sample values from Gaussian distribution."""
        assert dist.shape[-1] == self.slot_dim * 2
        mu = dist[..., : self.slot_dim]
        # Not doing any sampling, just return the mean
        if not self.stochastic:
            return mu
        log_var = dist[..., self.slot_dim :]
        eps = torch.randn_like(mu).detach()
        sigma = torch.exp(log_var * 0.5)
        return mu + eps * sigma

    def forward(
        self, state: torch.Tensor, inputs: Optional[torch.Tensor], time_step: Optional[int] = None
    ) -> Dict[str, torch.Tensor | None]:
        # state: batch x n_slots x slot_dim
        assert state.ndim == 3
        # inputs: batch x n_inputs x input_dim
        assert inputs.ndim == 3

        if self.predictor:
            # Predict the current slots based on the previous slots
            predicted_state = self.predictor(state)
        else:
            predicted_state = state

        if inputs is not None:
            # Stochastic sampling from the previous slots
            kernel_dist = self.kernel_dist_layer(predicted_state)
            kernels = self._sample_dist(kernel_dist)

            if time_step == 0 and self.use_first_step_corrector:
                if isinstance(self.corrector, InvariantSlotAttention):
                    # Perform reset when we start a new video (i.e. time_step == 0)
                    self.__reset_isa_pos_scale(state.shape[0])
                    
                    corrector_output = self.corrector(
                        kernels,
                        inputs,
                        self.s_pos,
                        self.s_scale,
                        **self.first_step_corrector_args
                    )
                    # Update the internal space of this processor
                    self.s_pos = corrector_output["s_pos"]
                    self.s_scale = corrector_output["s_scale"]
                else:
                    corrector_output = self.corrector(kernels, inputs, **self.first_step_corrector_args)
            else:
                if isinstance(self.corrector, InvariantSlotAttention):
                    if time_step == 0:
                        # Perform reset when we start a new video (i.e. time_step == 0)
                        self.__reset_isa_pos_scale(state.shape[0])
                    corrector_output = self.corrector(kernels, inputs, self.s_pos, self.s_scale)
                    # Update the internal space of this processor
                    self.s_pos = corrector_output["s_pos"]
                    self.s_scale = corrector_output["s_scale"]
                else:
                    corrector_output = self.corrector(kernels, inputs)
            updated_state = corrector_output[self.state_key]

            # Apply Gumbel Softmax selection (if model is adaptive)
            if self.gumbel_score_network is not None:
                slots_keep_prob = self.gumbel_score_network(updated_state) # [B, K, 2]
                if self.sample_gates:
                    slots_keep_decision = F.gumbel_softmax(slots_keep_prob, hard=True, tau=1)[...,1].unsqueeze(-1)
                else:
                    slots_keep_decision = slots_keep_prob.argmax(dim=-1, keepdim=True).to(updated_state.dtype)
            else:
                slots_keep_decision = None
        else:
            # No updates based on current input, only using predictor
            corrector_output = None
            updated_state = predicted_state
            kernel_dist = None
            slots_keep_decision = None
        
        return {
            "state": updated_state,
            "state_and_activations": torch.cat([updated_state, slots_keep_decision], dim=-1) if slots_keep_decision is not None else None,
            "state_predicted": predicted_state,
            "corrector": corrector_output,
            "kernel_dist": kernel_dist,
            "slots_keep_decision": slots_keep_decision,
        }


class MapOverTime(nn.Module):
    """Wrapper applying wrapped module independently to each time step.

    Assumes batch is first dimension, time is second dimension.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args):
        batch_size = None
        seq_len = None
        flattened_args = []
        for idx, arg in enumerate(args):
            # Special case to skip None (when decoding with slots_keep_decision=None)
            if arg is None or isinstance(arg, list):
                flattened_args.append(None)
                continue

            B, T = arg.shape[:2]
            if not batch_size:
                batch_size = B
            elif batch_size != B:
                raise ValueError(
                    f"Inconsistent batch size of {B} of argument {idx}, was {batch_size} before."
                )

            if not seq_len:
                seq_len = T
            elif seq_len != T:
                raise ValueError(
                    f"Inconsistent sequence length of {T} of argument {idx}, was {seq_len} before."
                )

            flattened_args.append(arg.flatten(0, 1))

        outputs = self.module(*flattened_args)

        if isinstance(outputs, Mapping):
            unflattened_outputs = {
                k: v.unflatten(0, (batch_size, seq_len)) for k, v in outputs.items()
            }
        else:
            unflattened_outputs = outputs.unflatten(0, (batch_size, seq_len))

        return unflattened_outputs


class ScanOverTime(nn.Module):
    """Wrapper applying wrapped module recurrently over time steps"""

    def __init__(
        self,
        module: nn.Module,
        next_state_key: str = "state",
        pass_step: bool = True,
        cycle_on_eval: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self.next_state_key = next_state_key
        self.pass_step = pass_step
        self.cycle_on_eval = cycle_on_eval

    def forward(self, initial_state: torch.Tensor, inputs: torch.Tensor):
        # initial_state: batch x ...
        # inputs: batch x n_frames x ...
        seq_len = inputs.shape[1]

        state = initial_state
        outputs = []
        for t in range(seq_len):
            if self.pass_step:
                output = self.module(state, inputs[:, t], t)
            else:
                output = self.module(state, inputs[:, t])
            outputs.append(output)
            state = output[self.next_state_key]

        if self.cycle_on_eval and not self.training:
            cyclic_outputs = [outputs[-1]]
            state = outputs[-1][self.next_state_key]
            for t in range(seq_len - 2, -1, -1):
                if self.pass_step:
                    output = self.module(state, inputs[:, t], None)
                else:
                    output = self.module(state, inputs[:, t])
                cyclic_outputs.append(output)
                state = output[self.next_state_key]
            outputs = list(reversed(cyclic_outputs))

        return merge_dict_trees(outputs, axis=1)


def merge_dict_trees(trees: List[Mapping], axis: int = 0):
    """Stack all leafs given a list of dictionaries trees.

    Example:
    x = merge_dict_trees([
        {
            "a": torch.ones(2, 1),
            "b": {"x": torch.ones(2, 2)}
        },
        {
            "a": torch.ones(3, 1),
            "b": {"x": torch.ones(1, 2)}
        }
    ])

    x == {
        "a": torch.ones(5, 1),
        "b": {"x": torch.ones(3, 2)}
    }
    """
    out = {}
    if len(trees) > 0:
        ref_tree = trees[0]
        for key, value in ref_tree.items():
            values = [tree[key] for tree in trees]
            if isinstance(value, torch.Tensor):
                out[key] = torch.stack(values, axis)
            elif isinstance(value, Mapping):
                out[key] = merge_dict_trees(values, axis)
            else:
                out[key] = values

    return out
