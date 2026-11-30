import math
from typing import Any, Dict, Optional, Tuple

import einops
from pytorch_msssim import ssim
import torch
from torch import nn
from torch.nn.functional import cosine_similarity, normalize, relu

from unislot import modules, utils


@utils.make_build_fn(__name__, "loss")
def build(config, name: str):
    target_transform = None
    if config.get("target_transform"):
        target_transform = modules.build_module(config.get("target_transform"))

    cls = utils.get_class_by_name(__name__, name)
    if cls is not None:
        return cls(
            target_transform=target_transform,
            **utils.config_as_kwargs(config, ("target_transform",)),
        )
    else:
        raise ValueError(f"Unknown loss `{name}`")


class Loss(nn.Module):
    """Base class for loss functions.

    Args:
        video_inputs: If true, assume inputs contain a time dimension.
        patch_inputs: If true, assume inputs have a one-dimensional patch dimension. If false,
            assume inputs have height, width dimensions.
        pred_dims: Dimensions [from, to) of prediction tensor to slice. Useful if only a
            subset of the predictions should be used in the loss, i.e. because the other dimensions
            are used in other losses.
        remove_last_n_frames: Number of frames to remove from the prediction before computing the
            loss. Only valid with video inputs. Useful if the last frame does not have a
            correspoding target.
        target_transform: Transform that can optionally be applied to the target.
    """

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        video_inputs: bool = False,
        patch_inputs: bool = True,
        keep_input_dim: bool = False,
        pred_dims: Optional[Tuple[int, int]] = None,
        remove_last_n_frames: int = 0,
        target_transform: Optional[nn.Module] = None,
        input_key: Optional[str] = None,
    ):
        super().__init__()
        self.pred_path = pred_key.split(".")
        self.target_path = target_key.split(".")
        self.video_inputs = video_inputs
        self.patch_inputs = patch_inputs
        self.keep_input_dim = keep_input_dim
        self.input_key = input_key
        self.n_expected_dims = (
            2 + (1 if patch_inputs or keep_input_dim else 2) + (1 if video_inputs else 0)
        )

        if pred_dims is not None:
            assert len(pred_dims) == 2
            self.pred_dims = slice(pred_dims[0], pred_dims[1])
        else:
            self.pred_dims = None

        self.remove_last_n_frames = remove_last_n_frames
        if remove_last_n_frames > 0 and not video_inputs:
            raise ValueError("`remove_last_n_frames > 0` only valid with `video_inputs==True`")

        self.target_transform = target_transform
        self.to_canonical_dims = self.get_dimension_canonicalizer()

    def get_dimension_canonicalizer(self) -> torch.nn.Module:
        """Return a module which reshapes tensor dimensions to (batch, n_positions, n_dims)."""
        if self.video_inputs:
            if self.patch_inputs:
                pattern = "B F P D -> B (F P) D"
            elif self.keep_input_dim:
                return torch.nn.Identity()
            else:
                pattern = "B F D H W -> B (F H W) D"
        else:
            if self.patch_inputs:
                return torch.nn.Identity()
            else:
                pattern = "B D H W -> B (H W) D"

        return einops.layers.torch.Rearrange(pattern)

    def get_target(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> torch.Tensor:
        target = utils.read_path(outputs, elements=self.target_path, error=False)
        if target is None:
            target = utils.read_path(inputs, elements=self.target_path)

        target = target.detach()

        if self.target_transform:
            with torch.no_grad():
                if self.input_key is not None:
                    target = self.target_transform(target, inputs[self.input_key])
                else:
                    target = self.target_transform(target)

        # Convert to dimension order (batch, positions, dims)
        target = self.to_canonical_dims(target)

        return target

    def get_prediction(self, outputs: Dict[str, Any]) -> torch.Tensor:
        prediction = utils.read_path(outputs, elements=self.pred_path)
        if prediction.ndim != self.n_expected_dims:
            raise ValueError(
                f"Prediction has {prediction.ndim} dimensions (and shape {prediction.shape}), but "
                f"expected it to have {self.n_expected_dims} dimensions."
            )

        if self.video_inputs and self.remove_last_n_frames > 0:
            prediction = prediction[:, : -self.remove_last_n_frames]

        # Convert to dimension order (batch, positions, dims)
        prediction = self.to_canonical_dims(prediction)

        if self.pred_dims:
            prediction = prediction[..., self.pred_dims]

        return prediction

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        """Global step can be used to trigger the loss depending on the optimization step"""
        raise NotImplementedError("Implement in subclasses")


class TorchLoss(Loss):
    """Wrapper around PyTorch loss functions."""

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        loss: str,
        loss_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        loss_kwargs = loss_kwargs if loss_kwargs is not None else {}
        if hasattr(torch.nn, loss):
            self.loss_fn = getattr(torch.nn, loss)(reduction="mean", **loss_kwargs)
        else:
            raise ValueError(f"Loss function torch.nn.{loss} not found")

        # Cross entropy loss wants dimension order (batch, classes, positions)
        self.positions_last = loss == "CrossEntropyLoss"

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int] = None) -> torch.Tensor:
        if self.positions_last:
            prediction = prediction.transpose(-2, -1)
            target = target.transpose(-2, -1)

        return self.loss_fn(prediction, target)


class MSELoss(TorchLoss):
    def __init__(self, pred_key: str, target_key: str, **kwargs):
        super().__init__(pred_key, target_key, loss="MSELoss", **kwargs)


class SSIMLoss(Loss):
    """Three-dimensional SSIM over time and a square feature grid."""

    def get_dimension_canonicalizer(self) -> nn.Module:
        return nn.Identity()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        global_step: Optional[int] = None,
    ) -> torch.Tensor:
        if prediction.ndim != 4 or target.shape != prediction.shape:
            raise ValueError(
                "SSIMLoss expects matching [batch, time, patches, features] tensors."
            )

        batch, time, patches, features = prediction.shape
        size = math.isqrt(patches)
        if size * size != patches:
            raise ValueError(f"SSIMLoss requires a square patch grid, got {patches} patches.")

        def to_volume(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch, time, size, size, features).permute(0, 4, 1, 2, 3)

        prediction = to_volume(prediction)
        target = to_volume(target)
        reduce_dims = (1, 2, 3, 4)
        minimum = torch.minimum(
            prediction.amin(reduce_dims, keepdim=True),
            target.amin(reduce_dims, keepdim=True),
        ).detach()
        maximum = torch.maximum(
            prediction.amax(reduce_dims, keepdim=True),
            target.amax(reduce_dims, keepdim=True),
        ).detach()
        scale = (maximum - minimum).clamp_min(1e-6)
        prediction = (prediction - minimum) / scale
        target = (target - minimum) / scale

        return 1.0 - ssim(
            prediction,
            target,
            data_range=1.0,
            size_average=True,
            win_size=3,
        )


class CrossEntropyLoss(TorchLoss):
    def __init__(self, pred_key: str, target_key: str, **kwargs):
        super().__init__(pred_key, target_key, loss="CrossEntropyLoss", **kwargs)


class KLDLoss(Loss):
    def __init__(self, pred_key: str, target_key: str, slot_dim: int, kld_var: float = 1.0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.slot_dim = slot_dim
        self.kld_log_var = math.log(kld_var)
    
    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        """Compute Kullback-Leibler divergence between slots. (prediction = slots)"""
        # Compute the variance ratio in FP32 to avoid reduced-precision exp overflow
        log_var1 = prediction[..., self.slot_dim:].float()
        log_var_ratio = log_var1 - self.kld_log_var
        kld = 0.5 * (torch.exp(log_var_ratio) - 1.0 - log_var_ratio)
        return kld.sum(-1).mean()


class TimeAlignmentLoss(Loss):
    """Similarity-based loss to enforce alignment between predicted and actual slots

    This loss is not modified in adaptive mode and also enforces time alignment in
    unused slots.
    """

    def __init__(self, pred_key: str, target_key: str, slot_dim: int, adaptive: bool = False, trigger_step: int = 0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.slot_dim = slot_dim
        self.adaptive = adaptive
        self.trigger_step = trigger_step    # Global training step at which this loss starts acting

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        """Compute cosine similiarity-based time alignment loss between predicted
        stochastic slots (using t-1) and actual new slots (time t)."""
        # prediction = processor.kernel_dist (predicted stochastic slots using time t-1)
        # target = processor.state (states using the image at time t)
        if global_step is not None and global_step < self.trigger_step:
            return prediction.new_zeros([])
        elif global_step is not None:
            # Linear ramp-up for 50k training steps
            dynamic_loss_w = min((global_step - self.trigger_step) / 50000, 1.0)
        else:
            dynamic_loss_w = 1.0

        kernel_mu = prediction[..., :self.slot_dim] # [B,T,S,D]
        target_state = target[..., :self.slot_dim]  # [B,T,S,D]
        active_mask = target[..., -1]   # [B,T,S]

        # StoSAVi-style: slots_{t-1} vs mu_t
        cos = cosine_similarity(target_state[:, :-1], kernel_mu[:, 1:], dim=-1) # [B,T-1,S]

        if not self.adaptive:
            return dynamic_loss_w * (1.0 - cos.mean())
       
        # active_t AND active_{t-1}  (both must be active!)
        mask = active_mask[:, :-1] * active_mask[:, 1:]   # [B,T-1,S]

        return dynamic_loss_w * ((1.0 - cos) * mask).sum() / mask.sum().clamp(min=1.0)


class GeometryAlignmentLoss(Loss):
    """Ablation: temporal consistency on slot geometry (ISA position and scale).

    Used together with TimeAlignmentLoss to apply temporal consistency to the full
    slot state [v; p; s] instead of appearance only. Penalizes the squared change of
    (s_pos, s_scale) between consecutive frames, for slots active in both frames.
    """

    def __init__(self, pred_key: str, target_key: str, adaptive: bool = False, trigger_step: int = 0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.adaptive = adaptive
        self.trigger_step = trigger_step    # Global training step at which this loss starts acting

    def get_prediction(self, outputs: Dict[str, Any]) -> torch.Tensor:
        # pred_key = processor.corrector (dict with s_pos, s_scale of shape [B,T,S,1,2])
        corrector = utils.read_path(outputs, elements=self.pred_path)
        return torch.cat([corrector["s_pos"], corrector["s_scale"]], dim=-1).squeeze(-2)  # [B,T,S,4]

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        # Same trigger and linear ramp-up as TimeAlignmentLoss
        if global_step is not None and global_step < self.trigger_step:
            return prediction.new_zeros([])
        elif global_step is not None:
            dynamic_loss_w = min((global_step - self.trigger_step) / 50000, 1.0)
        else:
            dynamic_loss_w = 1.0

        sq_diff = (prediction[:, 1:] - prediction[:, :-1]).pow(2).mean(dim=-1)  # [B,T-1,S]

        if not self.adaptive:
            return dynamic_loss_w * sq_diff.mean()

        # target = processor.slots_keep_decision [B,T,S,1]; active_t AND active_{t-1}
        active_mask = target[..., 0]
        mask = active_mask[:, :-1] * active_mask[:, 1:]
        return dynamic_loss_w * (sq_diff * mask).sum() / mask.sum().clamp(min=1.0)


class SpatialSeparationLoss(Loss):
    """Loss to enforce inter-slots spatial separation at every timestep"""

    def __init__(self, pred_key: str, target_key: str, slot_num: int, adaptive: bool = False, trigger_step: int = 0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.slot_num = slot_num
        self.adaptive = adaptive
        self.trigger_step = trigger_step    # Global training step at which this loss starts acting

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        """Computes cosine similarity between all active slots

        Target should contain the active slots binary masks (only in adaptive mode)"""
        if global_step is not None and global_step < self.trigger_step:
            return prediction.new_zeros([])
        elif global_step is not None:
            # Linear ramp-up for 50k training steps
            dynamic_loss_w = min((global_step - self.trigger_step) / 50000, 1.0)
        else:
            dynamic_loss_w = 1.0

        # prediction = processor.state (i.e. slots at time t)
        eye = torch.eye(self.slot_num, device=prediction.device).view(1, 1, self.slot_num, self.slot_num)

        slots_norm = normalize(prediction, p=2, dim=-1)
        cos_sim = torch.matmul(slots_norm, slots_norm.transpose(-2, -1))
        cos_sim -= eye

        # Discard the slots which are inactive
        if self.adaptive:
            active_slot_pairs = target * target.squeeze().unsqueeze(-2)
            cos_sim = cos_sim * active_slot_pairs
        
        # Only penalize positive similarities
        return dynamic_loss_w * relu(cos_sim).mean()


class AdaptiveSlotAttentionLoss(Loss):
    """Loss to minimize the number of active slots at every timestep
    
    Official implementation of the Adaptive Slot Attention (AdaSA) loss
    https://arxiv.org/abs/2406.09196
    """

    def __init__(self, pred_key: str, target_key: str, trigger_step: int=0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.trigger_step = trigger_step    # Global training step at which this loss starts acting

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        """Computes the expectation-based Adaptive Slot Attention (AdaSA) loss

        Prediction should contain the active slots binary masks"""
        if global_step is not None and global_step < self.trigger_step:
            return prediction.new_zeros([])
        elif global_step is not None:
            # Linear ramp-up for 10k training steps
            dynamic_loss_w = min((global_step - self.trigger_step) / 10000, 1.0)
        else:
            dynamic_loss_w = 1.0

        active_slots_count = torch.sum(prediction)
        # Avoid division by zero if all slots are inactive
        return dynamic_loss_w * torch.mean(prediction) if active_slots_count > 0 else active_slots_count


class SlotSparsityLoss(Loss):
    """Loss to minimize the number of active slots at every timestep"""

    def __init__(self, pred_key: str, target_key: str, min_slot_count: int, lower_penalty: float, upper_penalty: float, trigger_step: int=0, **kwargs):
        super().__init__(pred_key, target_key, **kwargs)
        self.min_slot_count = min_slot_count
        self.lower_penalty = lower_penalty
        self.upper_penalty = upper_penalty
        self.trigger_step = trigger_step    # Global training step at which this loss starts acting

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int] = None) -> torch.Tensor:
        """Computes an asymmetric sparsity loss to minimize the number of active slots
        but avoid collapse to a single slot.

        Prediction should contain the active slots binary masks"""
        active_slots_count = torch.sum(prediction, dim=(2, 3)) # Sum per sample

        if global_step is not None and global_step < self.trigger_step:
            return active_slots_count.new_zeros([])
        elif global_step is not None:
            # Linear ramp-up for 10k training steps
            dynamic_loss_w = min((global_step - self.trigger_step) / 10000, 1.0)
        else:
            dynamic_loss_w = 1.0

        return dynamic_loss_w * torch.where(active_slots_count < self.min_slot_count, 
                        self.lower_penalty * torch.square(self.min_slot_count - active_slots_count), 
                        self.upper_penalty * (active_slots_count - self.min_slot_count)
                        ).mean()


class Slot_Slot_Contrastive_Loss(Loss):
    def __init__(
        self,
        pred_key: str,
        target_key: str,
        temperature: float = 0.1,
        batch_contrast: bool = True,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        self.criterion = nn.CrossEntropyLoss()
        self.temperature = temperature
        self.batch_contrast = batch_contrast

    def forward(self, slots, _, global_step: Optional[int]=None):
        slots = nn.functional.normalize(slots, p=2.0, dim=-1)
        if self.batch_contrast:
            slots = slots.split(1)  # [1xTxKxD]
            slots = torch.cat(slots, dim=-2)  # 1xTxK*BxD
        s1 = slots[:, :-1, :, :]
        s2 = slots[:, 1:, :, :]
        ss = torch.matmul(s1, s2.transpose(-2, -1)) / self.temperature
        B, T, S, D = ss.shape
        ss = ss.reshape(B * T, S, S)
        target = torch.arange(S, device=ss.device).expand(B * T, S)
        loss = self.criterion(ss, target)
        return loss


class _SRLSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features.squeeze(0)
        if features.ndim != 3:
            raise ValueError("SRL contrastive features must have shape [time, slots, dims].")

        time, slots, dims = features.shape
        positive_mask = torch.kron(
            torch.eye(slots, dtype=torch.bool, device=features.device),
            torch.ones((time, time), dtype=torch.bool, device=features.device),
        )
        denominator_mask = positive_mask.clone()
        for slot in range(slots):
            start = slot * time
            indices = torch.arange(start, start + time - 1, device=features.device)
            denominator_mask[indices, indices + 1] = False
            denominator_mask[indices + 1, indices] = False
        denominator_mask = ~denominator_mask

        features = features.permute(1, 0, 2).reshape(slots * time, dims)
        logits = torch.matmul(features, features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        diagonal = torch.eye(slots * time, dtype=torch.bool, device=features.device)
        positive_mask = positive_mask & denominator_mask & ~diagonal
        denominator_mask = denominator_mask & ~diagonal
        log_denominator = torch.logsumexp(
            logits.masked_fill(~denominator_mask, float("-inf")), dim=1, keepdim=True
        )
        log_prob = logits - log_denominator
        positive_count = positive_mask.sum(dim=1).clamp_min(1)
        mean_log_prob = torch.where(positive_mask, log_prob, 0.0).sum(dim=1) / positive_count
        return -(self.temperature / self.base_temperature) * mean_log_prob.mean()


class SRLSlotContrastiveLoss(Loss):
    """SRL's SupCon-style slot objective, distinct from SlotContrast's objective."""

    def __init__(
        self,
        pred_key: str,
        target_key: str,
        temperature: float = 0.1,
        batch_contrast: bool = True,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        self.batch_contrast = batch_contrast
        self.supcon = _SRLSupConLoss(temperature=temperature)

    def forward(self, slots, _, global_step: Optional[int] = None):
        slots = nn.functional.normalize(slots, p=2.0, dim=-1)
        if self.batch_contrast:
            slots = torch.cat(slots.split(1), dim=-2)
        return self.supcon(slots)


class SRLSlotRedundancyLoss(Loss):
    def __init__(
        self,
        pred_key: str,
        target_key: str,
        k: int = 5,
        train_start: int = 0,
        train_end: int = 10000,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        self.k = k
        self.train_start = train_start
        self.train_end = train_end

    def _choose_slots(self, attention: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        batch, _, n_slots, n_patches = attention.shape
        last_slots = nn.functional.normalize(slots[:, -1], dim=-1)
        similarities = torch.matmul(last_slots, last_slots.transpose(-1, -2))
        row, col = torch.triu_indices(n_slots, n_slots, offset=1, device=slots.device)
        pair_similarities = similarities[:, row, col]

        entropy = (attention.transpose(1, 2) * torch.log(attention.transpose(1, 2) + 1e-8)).sum(-1)
        kl_mean = (entropy + math.log(n_patches)).mean(-1)
        chosen = torch.full((batch, self.k), -1, dtype=torch.long, device=slots.device)
        banned = torch.zeros(batch, n_slots, dtype=torch.bool, device=slots.device)
        batch_indices = torch.arange(batch, device=slots.device)

        for step in range(self.k):
            valid_pairs = (~banned[:, row]) & (~banned[:, col])
            if not valid_pairs.any():
                break
            best_pair = pair_similarities.masked_fill(~valid_pairs, float("-inf")).argmax(1)
            has_pair = valid_pairs.any(1)
            left, right = row[best_pair], col[best_pair]
            selected = torch.where(
                kl_mean[batch_indices, left] <= kl_mean[batch_indices, right], left, right
            )
            selected = torch.where(has_pair, selected, torch.full_like(selected, -1))
            chosen[:, step] = selected
            valid = selected >= 0
            banned[batch_indices[valid], selected[valid]] = True

        return chosen

    def forward(self, attention, slots, global_step: Optional[int] = None):
        if global_step is not None and not self.train_start <= global_step <= self.train_end:
            return attention.new_zeros([])
        if attention.ndim != 4:
            raise ValueError(
                "SRL regularization masks must have shape [batch, time, slots, patches]."
            )

        batch, time, _, n_patches = attention.shape
        chosen = self._choose_slots(attention, slots)
        valid = chosen >= 0
        safe_chosen = chosen.clamp_min(0)
        gather_indices = safe_chosen[:, None, :, None].expand(batch, time, self.k, n_patches)
        selected = torch.gather(attention, dim=2, index=gather_indices)
        kl = (selected * (torch.log(selected + 1e-8) + math.log(n_patches))).sum(-1)
        valid = valid[:, None, :].expand(batch, time, self.k)
        kl = torch.where(valid, kl, 0.0)
        return (kl.sum(-1) / valid.sum(-1).clamp_min(1)).mean()


class _SRLConsistencyLoss(Loss):
    def __init__(self, *args, mask_key: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_path = mask_key.split(".")

    def get_target(self, inputs: Dict[str, Any], outputs: Dict[str, Any]):
        target = super().get_target(inputs, outputs)
        masks = utils.read_path(outputs, elements=self.mask_path).detach()
        return target, masks

    def _reshape_groups(self, tensor: torch.Tensor, group_frame: int) -> torch.Tensor:
        batch, time, patches, dims = tensor.shape
        if time % group_frame:
            if not self.training:
                return tensor.new_empty(0)
            raise ValueError(
                f"SRL group_frame={group_frame} requires a video length divisible by "
                f"{group_frame}, got {time}."
            )
        return tensor.reshape(batch * time // group_frame, group_frame * patches, dims)


class SRLDecoderConsistencyLoss(_SRLConsistencyLoss):
    def __init__(
        self,
        pred_key: str,
        target_key: str,
        mask_key: str = "processor.corrector.masks",
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        train_start: int = 20000,
        group_frame: int = 2,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, mask_key=mask_key, **kwargs)
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.train_start = train_start
        self.group_frame = group_frame

    def forward(self, prediction, target_and_masks, global_step: Optional[int] = None):
        if global_step is not None and global_step <= self.train_start:
            return prediction.new_zeros([])
        target, grouping_masks = target_and_masks
        prediction = self._reshape_groups(
            nn.functional.normalize(prediction, dim=-1), self.group_frame
        )
        target = self._reshape_groups(nn.functional.normalize(target, dim=-1), self.group_frame)
        if prediction.numel() == 0:
            return prediction.new_zeros([])

        batch, time, n_slots, n_patches = grouping_masks.shape
        labels = grouping_masks.reshape(batch * time, n_slots, n_patches).argmax(1)
        labels = labels.reshape(batch * time // self.group_frame, self.group_frame * n_patches)
        semi_positive = labels.unsqueeze(-1) == labels.unsqueeze(-2)
        semi_positive |= torch.eye(
            semi_positive.shape[-1], dtype=torch.bool, device=prediction.device
        )
        positive = torch.eye(
            semi_positive.shape[-1], dtype=torch.bool, device=prediction.device
        ).expand_as(semi_positive)

        log_prob = torch.log_softmax(
            torch.matmul(prediction, target.transpose(-1, -2)) / self.temperature, dim=-1
        )
        semi_mean = torch.where(semi_positive, log_prob, 0.0).sum(-1) / semi_positive.sum(-1)
        positive_mean = torch.where(positive, log_prob, 0.0).sum(-1)
        scale = -(self.temperature / self.base_temperature)
        return (scale * semi_mean + scale * positive_mean).mean() / 2


class SRLEncoderConsistencyLoss(_SRLConsistencyLoss):
    def __init__(
        self,
        pred_key: str,
        target_key: str,
        mask_key: str = "decoder.masks",
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        topk: int = 8,
        train_start: int = 20000,
        group_frame: int = 2,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, mask_key=mask_key, **kwargs)
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.topk = topk
        self.train_start = train_start
        self.group_frame = group_frame

    def forward(self, prediction, target_and_masks, global_step: Optional[int] = None):
        if global_step is not None and global_step <= self.train_start:
            return prediction.new_zeros([])
        target, decoder_masks = target_and_masks
        prediction = self._reshape_groups(
            nn.functional.normalize(prediction, dim=-1), self.group_frame
        )
        target = self._reshape_groups(nn.functional.normalize(target, dim=-1), self.group_frame)
        if prediction.numel() == 0:
            return prediction.new_zeros([])

        batch, time, n_slots, n_patches = decoder_masks.shape
        labels = decoder_masks.reshape(batch * time, n_slots, n_patches).argmax(1)
        labels = labels.reshape(batch * time // self.group_frame, self.group_frame * n_patches)
        semi_positive = labels.unsqueeze(-1) == labels.unsqueeze(-2)

        neighbors = self.topk * self.group_frame
        if neighbors > target.shape[1]:
            raise ValueError(
                f"SRL topk * group_frame is {neighbors}, but only {target.shape[1]} patches exist."
            )
        target_similarity = torch.matmul(target, target.transpose(-1, -2))
        threshold = target_similarity.topk(neighbors, dim=-1).values[..., -1:]
        positive = target_similarity >= threshold

        diagonal = torch.eye(
            prediction.shape[1], dtype=torch.bool, device=prediction.device
        ).unsqueeze(0)
        positive &= ~diagonal
        semi_positive &= ~diagonal
        logits = torch.matmul(prediction, prediction.transpose(-1, -2)) / self.temperature
        log_prob = torch.log_softmax(logits.masked_fill(diagonal, float("-inf")), dim=-1)
        positive_mean = torch.where(positive, log_prob, 0.0).sum(-1) / positive.sum(-1).clamp_min(1)
        semi_mean = torch.where(semi_positive, log_prob, 0.0).sum(-1) / semi_positive.sum(
            -1
        ).clamp_min(1)
        scale = -(self.temperature / self.base_temperature)
        return (scale * positive_mean + scale * semi_mean).mean() / 2


class DynamicsLoss(Loss):
    def __init__(
        self,
        pred_key: str,
        target_key: str,
        mask_key: Optional[str] = None,
        time_decay: float = 1.0,
        **kwargs,
    ):
        super().__init__(pred_key, target_key, **kwargs)
        if not 0.0 < time_decay <= 1.0:
            raise ValueError("time_decay must be in (0, 1].")
        self.mask_path = mask_key.split(".") if mask_key else None
        self.time_decay = time_decay

    def get_target(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> torch.Tensor:
        target = super().get_target(inputs, outputs)
        if self.mask_path is None:
            return target
        mask = utils.read_path(outputs, elements=self.mask_path).detach()
        mask = self.to_canonical_dims(mask)
        if mask.shape[:-1] != target.shape[:-1] or mask.shape[-1] != 1:
            raise ValueError(
                f"Dynamics mask shape {mask.shape} is incompatible with target shape {target.shape}."
            )
        return torch.cat([target, mask], dim=-1)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, global_step: Optional[int]=None) -> torch.Tensor:
        rollout_length = prediction.shape[1]
        target = target[:, -rollout_length:]
        if self.mask_path is None and self.time_decay == 1.0:
            return (prediction - target).square().mean()
        if prediction.ndim != 4:
            raise ValueError(
                "Masked or time-decayed dynamics losses require unflattened "
                "[batch, time, slots, features] tensors; set keep_input_dim=True."
            )
        if self.mask_path is None:
            mask = torch.ones_like(target[..., :1])
        else:
            target, mask = target[..., :-1], target[..., -1:]

        per_slot_error = (prediction - target).square().mean(dim=-1)
        active = mask.squeeze(-1).to(per_slot_error.dtype)
        active_count = active.sum(dim=(0, 2))
        per_timestep = (per_slot_error * active).sum(dim=(0, 2))
        per_timestep = per_timestep / active_count.clamp_min(1.0)
        weights = self.time_decay ** torch.arange(
            rollout_length, device=prediction.device, dtype=prediction.dtype
        )
        valid_weights = weights * (active_count > 0)
        return (per_timestep * valid_weights).sum() / valid_weights.sum().clamp_min(1.0)
