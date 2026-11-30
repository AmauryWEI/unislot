from copy import deepcopy
import gc
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from lightning.pytorch.utilities import grad_norm
import numpy as np
import pytorch_lightning as pl
import torch
import torch._dynamo
import torch._inductor.config as inductor_config
import torch.distributed as dist
import torchmetrics
from torch import nn
from torchvision.utils import make_grid

from unislot import configuration, losses, modules, optimizers, utils, visualizations
from unislot.data.transforms import Denormalize
from unislot.metrics import adjusted_rand_index
from unislot.modules.encoders import TimmExtractor, FrameEncoder
from unislot.modules.video import MapOverTime


def build(
    model_config: configuration.ModelConfig,
    optimizer_config,
    train_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
    val_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
    enable_torch_compile: bool = False,
):
    # Safety check of the stochastic flag
    if model_config.losses is None and model_config.stochastic == True:
        raise RuntimeError("A stochastic model requires a KLDLoss in model.losses")
    elif model_config.losses is not None:
        # Use SA in stochastic mode (\mu, \sigma) only if KLDLoss is configured
        is_loss_kld = [l["name"] == "KLDLoss" for l in model_config.losses.values()]
        if model_config.stochastic and not any(is_loss_kld):
            raise RuntimeError("A stochastic model requires a KLDLoss in model.losses")
        elif not model_config.stochastic and any(is_loss_kld):
            raise RuntimeError("KLDLoss in model.losses requires model.stochastic: True")
    
    # Safety check of the adaptive flag
    if model_config.adaptive == True and model_config.gumbel_score_network is None:
        raise RuntimeError("Adaptive SA requires a gumbel_score_network in model.")

    optimizer_builder = optimizers.OptimizerBuilder(**optimizer_config)

    initializer = modules.build_initializer(model_config.initializer)
    encoder = modules.build_encoder(model_config.encoder, "FrameEncoder")
    grouper = modules.build_grouper(model_config.grouper)
    decoder = modules.build_decoder(model_config.decoder)
    projector = (
        modules.build_module(model_config.projector) if model_config.projector else None
    )
    projector2 = (
        modules.build_module(model_config.projector2) if model_config.projector2 else None
    )

    if model_config.gumbel_score_network:
        gumbel_score_network = modules.build_module(model_config.gumbel_score_network)
    else:
        gumbel_score_network = None

    dynamics_predictor = None
    if model_config.dynamics_predictor:
        # A pre-trained slot-extraction model is required to train a dynamics_predictor
        if not model_config.load_weights:
            raise RuntimeError("You must pass a checkpoint in `model.load_weights` to train a dynamics_predictor.")
        dynamics_predictor = modules.build_dynamics_predictor(model_config.dynamics_predictor)

    input_type = model_config.get("input_type", "image")
    if input_type == "image":
        processor = modules.LatentProcessor(grouper, model_config.grouper["slot_dim"], model_config.stochastic, predictor=None)
    elif input_type == "video":
        encoder = modules.MapOverTime(encoder)
        decoder = modules.MapOverTime(decoder)
        if model_config.predictor is not None:
            predictor = modules.build_module(model_config.predictor)
        else:
            predictor = None
        if model_config.latent_processor:
            processor = modules.build_video(
                model_config.latent_processor,
                "LatentProcessor",
                corrector=grouper,
                slot_dim=model_config.grouper["slot_dim"],
                stochastic=model_config.stochastic,
                gumbel_score_network=gumbel_score_network,
                predictor=predictor,
            )
        else:
            processor = modules.LatentProcessor(
                corrector=grouper, 
                slot_dim=model_config.grouper["slot_dim"], 
                stochastic=model_config.stochastic,
                gumbel_score_network=gumbel_score_network,
                predictor=predictor,
            )
        processor = modules.ScanOverTime(
            processor, cycle_on_eval=model_config.cyclic_inference
        )
    else:
        raise ValueError(f"Unknown input type {input_type}")

    target_type = model_config.get("target_type", "features")
    if target_type == "input":
        default_target_key = input_type
    elif target_type == "features":
        default_target_key = "encoder.backbone_features"
    else:
        raise ValueError(f"Unknown target type {target_type}. Should be `input` or `features`.")

    loss_defaults = {
        "pred_key": "decoder.reconstruction",
        "target_key": default_target_key,
        "video_inputs": input_type == "video",
        "patch_inputs": target_type == "features",
    }
    if model_config.losses is None:
        loss_fns = {"mse": losses.build(dict(**loss_defaults, name="MSELoss"))}
    else:
        loss_fns = {
            name: losses.build({**loss_defaults, **loss_config})
            for name, loss_config in model_config.losses.items()
        }

    if model_config.mask_resizers:
        mask_resizers = {
            name: modules.build_utils(resizer_config, "Resizer")
            for name, resizer_config in model_config.mask_resizers.items()
        }
    else:
        mask_resizers = {
            "decoder": modules.build_utils(
                {
                    "name": "Resizer",
                    # When using features as targets, assume patch-shaped outputs. With other
                    # targets, assume spatial outputs.
                    "patch_inputs": target_type == "features",
                    "video_inputs": input_type == "video",
                    "resize_mode": "bilinear",
                }
            ),
            "grouping": modules.build_utils(
                {
                    "name": "Resizer",
                    "patch_inputs": True,
                    "video_inputs": input_type == "video",
                    "resize_mode": "bilinear",
                }
            ),
        }

    if model_config.masks_to_visualize:
        masks_to_visualize = model_config.masks_to_visualize
    else:
        masks_to_visualize = "decoder"

    model = ObjectCentricModel(
        optimizer_builder,
        initializer,
        encoder,
        processor,
        decoder,
        loss_fns,
        loss_weights=model_config.get("loss_weights", None),
        slot_curriculum=model_config.get("slot_curriculum", None),
        projector=projector,
        projector2=projector2,
        dynamics_predictor=dynamics_predictor,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        mask_resizers=mask_resizers,
        input_type=input_type,
        visualize=model_config.get("visualize", False),
        visualize_every_n_steps=model_config.get("visualize_every_n_steps", 1000),
        freeze_encoder_after_step=model_config.get("freeze_encoder_after_step", None),
        masks_to_visualize=masks_to_visualize,
        enable_torch_compile=enable_torch_compile,
    )

    if model_config.load_weights:
        model.load_weights_from_checkpoint(model_config.load_weights, model_config.modules_to_load)

    return model


class ObjectCentricModel(pl.LightningModule):
    def __init__(
        self,
        optimizer_builder: Callable,
        initializer: nn.Module,
        encoder: nn.Module,
        processor: nn.Module,
        decoder: nn.Module,
        loss_fns: Dict[str, losses.Loss],
        *,
        loss_weights: Optional[Dict[str, float]] = None,
        slot_curriculum: Optional[Dict[str, Any]] = None,
        projector: Optional[nn.Module] = None,
        projector2: Optional[nn.Module] = None,
        dynamics_predictor: Optional[nn.Module] = None,
        train_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
        val_metrics: Optional[Dict[str, torchmetrics.Metric]] = None,
        mask_resizers: Optional[Dict[str, modules.Resizer]] = None,
        input_type: str = "image",
        visualize: bool = False,
        visualize_every_n_steps: Optional[int] = None,
        freeze_encoder_after_step: Optional[int] = None,
        masks_to_visualize: Union[str, List[str]] = "decoder",
        enable_torch_compile: bool = False
    ):
        super().__init__()
        self.optimizer_builder = optimizer_builder
        self.initializer = initializer
        self.encoder = encoder
        self.processor = processor
        self.decoder = decoder
        self.projector = projector
        self.projector2 = projector2
        self.dynamics_predictor = dynamics_predictor
        self.slot_curriculum = slot_curriculum
        self._active_slot_count = initializer.n_slots

        # Disable strict loading for pre-trained ViT backbones in single-image models
        if isinstance(self.encoder, FrameEncoder) and isinstance(self.encoder.backbone, TimmExtractor):
            # Checkpoints with pre-trained ViT backbones do not include ViT weights
            self.strict_loading = False
        # Disable strict loading for pre-trained ViT backbones in video models
        elif isinstance(self.encoder, MapOverTime) and isinstance(self.encoder.module.backbone, TimmExtractor):
            # Checkpoints with pre-trained ViT backbones do not include ViT weights
            self.strict_loading = False

        if loss_weights is not None:
            # Filter out losses that are not used
            assert (
                loss_weights.keys() == loss_fns.keys()
            ), f"Loss weight keys {loss_weights.keys()} != {loss_fns.keys()}"
            loss_fns_filtered = {k: loss for k, loss in loss_fns.items() if loss_weights[k] != 0.0}
            loss_weights_filtered = {
                k: loss for k, loss in loss_weights.items() if loss_weights[k] != 0.0
            }
            self.loss_fns = nn.ModuleDict(loss_fns_filtered)
            self.loss_weights = loss_weights_filtered
        else:
            self.loss_fns = nn.ModuleDict(loss_fns)
            self.loss_weights = {}

        if slot_curriculum:
            self._configure_slot_curriculum(slot_curriculum)

        self.mask_resizers = mask_resizers if mask_resizers else {}
        self.mask_resizers["segmentation"] = modules.Resizer(
            video_inputs=input_type == "video", resize_mode="nearest-exact"
        )
        self.mask_soft_to_hard = modules.SoftToHardMask()
        self.train_metrics = torch.nn.ModuleDict(train_metrics)
        self.val_metrics = torch.nn.ModuleDict(val_metrics)

        self.visualize = visualize
        self._last_visualized_step: int = -1
        if visualize:
            assert visualize_every_n_steps is not None
        self.visualize_every_n_steps = visualize_every_n_steps
        self.freeze_encoder_after_step = freeze_encoder_after_step
        self.encoder_is_frozen = False
        if isinstance(masks_to_visualize, str):
            masks_to_visualize = [masks_to_visualize]
        for key in masks_to_visualize:
            if key not in ("decoder", "grouping", "dynamics_predictor"):
                raise ValueError(f"Unknown mask type {key}. Should be `decoder` or `grouping`.")
        self.mask_keys_to_visualize = [f"{key}_masks" for key in masks_to_visualize]

        if input_type == "image":
            self.input_key = "image"
            self.expected_input_dims = 4
        elif input_type == "video":
            self.input_key = "video"
            self.expected_input_dims = 5
        else:
            raise ValueError(f"Unknown input type {input_type}. Should be `image` or `video`.")

        # When training a dynamics_predictor, keep the rest of the model frozen
        if self.dynamics_predictor:
            self._freeze_modules_for_dynamics_predictor()

        # ==========================================
        # COMPILATION INJECTION
        # ==========================================
        if enable_torch_compile and sys.platform == "linux" and torch.cuda.is_available():
            # Restrict to 4 parallel workers
            inductor_config.compile_threads = 4

            # Tells Dynamo not to panic if masking changes output sizes
            torch._dynamo.config.capture_dynamic_output_shape_ops = True
            
            # Re-routes standard forward calls through the fused compiler graph!
            self.forward = torch.compile(self._pure_forward, dynamic=True)
        else:
            # Fallback for Mac/Local debugging
            self.forward = self._pure_forward
    
    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.dynamics_predictor:
            self._freeze_modules_for_dynamics_predictor()
        return self
 
    def configure_optimizers(self):
        # When training a dynamics_predictor, keep the rest of the model frozen
        if self.dynamics_predictor:
            modules = {"dynamics_predictor": self.dynamics_predictor}
        else:
            modules = {
                "initializer": self.initializer,
                "encoder": self.encoder,
                "processor": self.processor,
                "decoder": self.decoder,
            }
            if self.projector is not None:
                modules["projector"] = self.projector
            if self.projector2 is not None:
                modules["projector2"] = self.projector2
        return self.optimizer_builder(modules)

    def _configure_slot_curriculum(self, config: Dict[str, Any]) -> None:
        if not hasattr(self.initializer, "slots"):
            raise ValueError("Slot curriculum requires a learned fixed-slot initializer.")

        counts = tuple(int(value) for value in config["slot_counts"])
        steps = tuple(int(value) for value in config["expansion_steps"])
        if len(counts) != len(steps) + 1:
            raise ValueError("slot_counts must contain one more value than expansion_steps.")
        if not counts or counts[0] < 1 or any(count > self.initializer.n_slots for count in counts):
            raise ValueError("Curriculum slot counts must be within initializer.n_slots.")
        if counts[-1] != self.initializer.n_slots:
            raise ValueError("The final curriculum slot count must equal initializer.n_slots.")
        if any(first >= second for first, second in zip(counts, counts[1:])):
            raise ValueError("Curriculum slot counts must be strictly increasing.")
        if any(first >= second for first, second in zip(steps, steps[1:])):
            raise ValueError("Curriculum expansion steps must be strictly increasing.")
        if steps and steps[0] < 1:
            raise ValueError("Curriculum expansion steps must be positive.")

        reconstruction_loss = config.get("reconstruction_loss", "loss_featrec")
        if reconstruction_loss not in self.loss_fns:
            raise ValueError(
                f"Curriculum reconstruction loss `{reconstruction_loss}` is not configured."
            )

        self._curriculum_slot_counts = counts
        self._curriculum_steps = steps
        self._curriculum_reconstruction_loss = reconstruction_loss
        self._curriculum_noise_scale = float(config.get("clone_noise_scale", 0.2))
        if self._curriculum_noise_scale < 0:
            raise ValueError("Curriculum clone noise scale must be non-negative.")
        self._active_slot_count = counts[0]
        self.initializer.register_buffer(
            "_slot_curriculum_stage", torch.zeros((), dtype=torch.long)
        )
        self.initializer.register_buffer(
            "_slot_curriculum_errors", torch.zeros(self.initializer.n_slots)
        )

    def _prepare_slot_curriculum(self, global_step: int) -> None:
        if not self.slot_curriculum:
            return

        stage_buffer = self.initializer._slot_curriculum_stage
        stage = int(stage_buffer.item())
        while stage < len(self._curriculum_steps) and global_step >= self._curriculum_steps[stage]:
            self._expand_slots(stage)
            stage += 1
            stage_buffer.fill_(stage)
        self._active_slot_count = self._curriculum_slot_counts[stage]

    @torch.no_grad()
    def _expand_slots(self, stage: int) -> None:
        active_slots = self._curriculum_slot_counts[stage]
        next_slots = self._curriculum_slot_counts[stage + 1]
        new_slots = next_slots - active_slots
        errors = self.initializer._slot_curriculum_errors[:active_slots].clone()
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            dist.all_reduce(errors)
            errors /= dist.get_world_size()

        if not distributed or dist.get_rank() == 0:
            total = errors.sum()
            weights = (
                errors / total
                if torch.isfinite(total) and total > 0
                else torch.full_like(errors, 1.0 / active_slots)
            )
            exact_copies = weights * new_slots
            copies = exact_copies.floor().long()
            remainder = new_slots - int(copies.sum().item())
            if remainder:
                copies[torch.topk(exact_copies - copies, remainder).indices] += 1

            slots = self.initializer.slots.data
            normalized = nn.functional.normalize(slots[0], dim=-1)
            similarities = normalized @ normalized.T
            destination = active_slots
            for source, count in enumerate(copies.tolist()):
                if count == 0:
                    continue
                row = similarities[source].clone()
                row[source] = -torch.inf
                nearest = row.argmax()
                distance = (slots[0, source] - slots[0, nearest]).norm()
                norm_scale = slots[0, source].norm() / slots[0].norm(dim=-1).mean().clamp_min(1e-8)
                noise_scale = self._curriculum_noise_scale * distance * norm_scale
                noise = nn.functional.normalize(
                    torch.randn(count, slots.shape[-1], device=slots.device), dim=-1
                ) * noise_scale
                slots[:, destination : destination + count] = (
                    slots[:, source : source + 1].expand(-1, count, -1) + noise.unsqueeze(0)
                )
                destination += count

        if distributed:
            dist.broadcast(self.initializer.slots.data, src=0)
        self.initializer._slot_curriculum_errors.zero_()

    @torch.no_grad()
    def _record_slot_curriculum_errors(
        self, outputs: Dict[str, Any], global_step: int
    ) -> None:
        if not self.slot_curriculum:
            return
        stage = int(self.initializer._slot_curriculum_stage.item())
        if stage >= len(self._curriculum_steps) or global_step + 1 != self._curriculum_steps[stage]:
            return

        loss_fn = self.loss_fns[self._curriculum_reconstruction_loss]
        prediction = loss_fn.get_prediction(outputs)
        target = outputs["targets"][self._curriculum_reconstruction_loss]
        per_position_error = (prediction - target).square().mean(-1, keepdim=True)
        masks = outputs["decoder"]["masks"].permute(0, 1, 3, 2).flatten(1, 2)
        if masks.shape[:2] != per_position_error.shape[:2]:
            raise ValueError("Decoder masks do not align with curriculum reconstruction targets.")
        per_slot_error = (per_position_error * masks).mean((0, 1))
        errors = self.initializer._slot_curriculum_errors
        errors[: len(per_slot_error)].copy_(per_slot_error)

    def _freeze_modules_for_dynamics_predictor(self) -> None:
        for module in [self.initializer, self.encoder, self.processor, self.decoder]:
            module.requires_grad_(False)
            module.eval()
        self.encoder_is_frozen = True

    def _maybe_freeze_encoder(self) -> None:
        if self.freeze_encoder_after_step is None:
            return
        if self.encoder_is_frozen:
            self.encoder.eval()
            return
        if self.global_step < self.freeze_encoder_after_step:
            return

        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.encoder_is_frozen = True

    def _pure_forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        encoder_input = inputs[self.input_key]  # batch [x n_frames] x n_channels x height x width
        assert encoder_input.ndim == self.expected_input_dims
        # Mark Height and Width as static (last two dims) [B, T, C, H, W]
        torch._dynamo.mark_static(encoder_input, -1) 
        torch._dynamo.mark_static(encoder_input, -2)
        batch_size = len(encoder_input)

        encoder_output = self.encoder(encoder_input)
        features = encoder_output["features"]

        slots_initial = self.initializer(batch_size=batch_size)
        if self.slot_curriculum and self.training:
            slots_initial = slots_initial[:, : self._active_slot_count]
        processor_output = self.processor(slots_initial, features)
        slots = processor_output["state"]
        if "s_pos" in processor_output["corrector"].keys():
            # Pass InvariantSlotAttention relative grid to the SpatialBroadcastDecoder
            decoder_output = self.decoder(
                slots, 
                processor_output["corrector"]["s_pos"],
                processor_output["corrector"]["s_scale"],
                processor_output["slots_keep_decision"],
            )
        else:
            # Need to explicitly pass None, None for s_pos and s_scale
            decoder_output = self.decoder(slots, None, None, processor_output["slots_keep_decision"])

        if self.projector is not None:
            encoder_output["feat_orig_dec"] = self.projector(
                encoder_output["backbone_features"]
            ).detach()
            encoder_output["feat_recon"] = self.projector(decoder_output["reconstruction"])
        if self.projector2 is not None:
            encoder_output["feat_orig_enc"] = encoder_output["backbone_features"].detach()
            encoder_output["feat_trainable"] = self.projector2(features)

        outputs = {
            "batch_size": batch_size,
            "encoder": encoder_output,
            "processor": processor_output,
            "decoder": decoder_output,
        }

        if self.dynamics_predictor:
            if getattr(self.dynamics_predictor, "structured_state", False):
                history_len = self.dynamics_predictor.history_len
                positions = processor_output["corrector"]["s_pos"].squeeze(-2)
                scales = processor_output["corrector"]["s_scale"].squeeze(-2)
                activations = processor_output["slots_keep_decision"]
                # Preserve inactive-slot memory; activation is a separate state component.
                state = torch.cat([slots, positions, scales, activations], dim=-1)
                prediction = self.dynamics_predictor(
                    state[:, :history_len], rollout_len=state.shape[1] - history_len
                )
                outputs["dynamics_predictor"] = prediction
                decoded_predicted_slots = self.decoder(
                    prediction["next_slots"],
                    prediction["next_pos"].unsqueeze(-2),
                    prediction["next_scale"].unsqueeze(-2),
                    (prediction["next_activation"] >= 0.5).to(slots.dtype),
                )
                outputs["dynamics_targets"] = {
                    "slots": slots[:, history_len:],
                    "pos_delta": positions[:, history_len:] - positions[:, history_len - 1:-1],
                    "scale": scales[:, history_len:],
                    "activation": activations[:, history_len:],
                }
            else:
                outputs["dynamics_predictor"] = self.dynamics_predictor(slots)
                predicted_slots = outputs["dynamics_predictor"].get("next_state")
                decoded_predicted_slots = self.decoder(predicted_slots, None, None, processor_output["slots_keep_decision"])
            decoded_predicted_slots = {
                f"predicted_{key}": value for key, value in decoded_predicted_slots.items()
            }
            outputs["decoder"].update(decoded_predicted_slots)

        outputs["targets"] = self.get_targets(inputs, outputs)

        return outputs

    def process_masks(
        self,
        masks: torch.Tensor,
        inputs: Dict[str, Any],
        resizer: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if masks is None:
            return None, None, None

        if resizer is None:
            masks_for_vis = masks
            masks_for_vis_hard = self.mask_soft_to_hard(masks)
            masks_for_metrics_hard = masks_for_vis_hard
        else:
            masks_for_vis = resizer(masks, inputs[self.input_key])
            masks_for_vis_hard = self.mask_soft_to_hard(masks_for_vis)
            target_masks = inputs.get("segmentations")
            if target_masks is not None and masks_for_vis.shape[-2:] != target_masks.shape[-2:]:
                masks_for_metrics = resizer(masks, target_masks)
                masks_for_metrics_hard = self.mask_soft_to_hard(masks_for_metrics)
            else:
                masks_for_metrics_hard = masks_for_vis_hard

        return masks_for_vis, masks_for_vis_hard, masks_for_metrics_hard

    @torch.no_grad()
    def aux_forward(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Compute auxilliary outputs only needed for metrics and visualisations."""
        decoder_masks = outputs["decoder"].get("masks")
        decoder_masks, decoder_masks_hard, decoder_masks_metrics_hard = self.process_masks(
            decoder_masks, inputs, self.mask_resizers.get("decoder")
        )

        grouping_masks = outputs["processor"]["corrector"].get("masks")
        grouping_masks, grouping_masks_hard, grouping_masks_metrics_hard = self.process_masks(
            grouping_masks, inputs, self.mask_resizers.get("grouping")
        )

        aux_outputs = {}
        if decoder_masks is not None:
            aux_outputs["decoder_masks"] = decoder_masks
        if decoder_masks_hard is not None:
            aux_outputs["decoder_masks_vis_hard"] = decoder_masks_hard
        if decoder_masks_metrics_hard is not None:
            aux_outputs["decoder_masks_hard"] = decoder_masks_metrics_hard
        if grouping_masks is not None:
            aux_outputs["grouping_masks"] = grouping_masks
        if grouping_masks_hard is not None:
            aux_outputs["grouping_masks_vis_hard"] = grouping_masks_hard
        if grouping_masks_metrics_hard is not None:
            aux_outputs["grouping_masks_hard"] = grouping_masks_metrics_hard
        
        if self.dynamics_predictor:
            dynamics_predictor_masks = outputs["decoder"].get("predicted_masks")
            (
                dynamics_predictor_masks,
                dynamics_predictor_masks_hard,
                dynamics_predictor_masks_metrics_hard,
            ) = self.process_masks(
                dynamics_predictor_masks, inputs, self.mask_resizers.get("decoder")
            )
            if dynamics_predictor_masks is not None:
                aux_outputs["dynamics_predictor_masks"] = dynamics_predictor_masks
            if dynamics_predictor_masks_hard is not None:
                aux_outputs["dynamics_predictor_masks_vis_hard"] = dynamics_predictor_masks_hard
            if dynamics_predictor_masks_metrics_hard is not None:
                aux_outputs["dynamics_predictor_masks_hard"] = dynamics_predictor_masks_metrics_hard

        return aux_outputs

    def get_targets(
        self, inputs: Dict[str, Any], outputs: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        targets = {}
        for name, loss_fn in self.loss_fns.items():
            targets[name] = loss_fn.get_target(inputs, outputs)

        return targets

    def compute_loss(self, outputs: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        losses = {}
        for name, loss_fn in self.loss_fns.items():
            prediction = loss_fn.get_prediction(outputs)
            target = outputs["targets"][name]
            losses[name] = loss_fn(prediction, target, global_step=self.global_step)

        losses_weighted = [loss * self.loss_weights.get(name, 1.0) for name, loss in losses.items()]
        total_loss = torch.stack(losses_weighted).sum()

        return total_loss, losses

    @staticmethod
    def _forward_inputs(batch: Dict[str, Any]) -> Dict[str, Any]:
        """Batch without webdataset metadata (`__key__`, `__url__`, ...: strings the model does not
        use). Passing them to the torch.compile'd forward makes it guard on their values and
        recompile on every batch until it hits the recompile limit and falls back to eager mode."""
        return {k: v for k, v in batch.items() if not k.startswith("__")}

    def training_step(self, batch: Dict[str, Any], batch_idx: int):
        self._maybe_freeze_encoder()
        self._prepare_slot_curriculum(self.global_step)
        outputs = self.forward(self._forward_inputs(batch))
        self._record_slot_curriculum_errors(outputs, self.global_step)
        if self.train_metrics or (
            self.visualize and self.trainer.global_step % self.visualize_every_n_steps == 0
        ):
            aux_outputs = self.aux_forward(batch, outputs)

        total_loss, losses = self.compute_loss(outputs)
        if len(losses) == 1:
            to_log = {"train/loss": total_loss}  # Log only total loss if only one loss configured
        else:
            to_log = {f"train/{name}": loss for name, loss in losses.items()}
            to_log["train/loss"] = total_loss
        
        if self.train_metrics and self.dynamics_predictor:
            prediction_batch = deepcopy(batch)
            for k, v in prediction_batch.items():
                if isinstance(v, torch.Tensor) and v.dim() == 5:
                    prediction_batch[k] = v[:, self.dynamics_predictor.history_len :]

        if self.train_metrics:
            for key, metric in self.train_metrics.items():
                if "predicted" in key.lower():
                    values = metric(**prediction_batch, **outputs, **aux_outputs)
                else:
                    values = metric(**batch, **outputs, **aux_outputs)
                self._add_metric_to_log(to_log, f"train/{key}", values)
                metric.reset()
        to_log = self._filter_nonfinite_log_values(to_log)
        self.log_dict(to_log, on_step=True, on_epoch=False, batch_size=outputs["batch_size"])

        del outputs  # Explicitly delete to save memory

        return total_loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int):
        if "batch_padding_mask" in batch:
            batch = self._remove_padding(batch, batch["batch_padding_mask"])
            if batch is None:
                return

        outputs = self.forward(self._forward_inputs(batch))
        aux_outputs = self.aux_forward(batch, outputs)

        total_loss, losses = self.compute_loss(outputs)
        if len(losses) == 1:
            to_log = {"val/loss": total_loss}  # Log only total loss if only one loss configured
        else:
            to_log = {f"val/{name}": loss for name, loss in losses.items()}
            to_log["val/loss"] = total_loss

        if self.dynamics_predictor and "segmentations" in batch:
            history_len = self.dynamics_predictor.history_len
            predicted_masks = aux_outputs.get("dynamics_predictor_masks_hard")
            observed_masks = aux_outputs.get("decoder_masks_hard")
            if predicted_masks is not None and observed_masks is not None:
                copy_last_masks = observed_masks[:, history_len - 1]
                target_masks = batch["segmentations"][:, history_len:]
                target = target_masks[:, :, 1:].flatten(-2).transpose(-1, -2).flatten(0, 1)
                copied = copy_last_masks[:, None].expand_as(predicted_masks)
                copied = copied.flatten(-2).transpose(-1, -2).flatten(0, 1)
                to_log["val/copy_last_ari"] = adjusted_rand_index(target, copied).mean()

        if self.dynamics_predictor:
            prediction_batch = deepcopy(batch)
            for k, v in prediction_batch.items():
                if isinstance(v, torch.Tensor) and v.dim() == 5:
                    prediction_batch[k] = v[:, self.dynamics_predictor.history_len :]

        if self.val_metrics:
            for key, metric in self.val_metrics.items():
                if "predicted" in key.lower():
                    metric.update(**prediction_batch, **outputs, **aux_outputs)
                else:
                    metric.update(**batch, **outputs, **aux_outputs)

        to_log = self._filter_nonfinite_log_values(to_log)
        self.log_dict(
            to_log, on_step=False, on_epoch=True, batch_size=outputs["batch_size"], prog_bar=True
        )

        if self.visualize and batch_idx == 0 and self.global_rank == 0:
            masks_to_vis = {
                key: aux_outputs[f"{key}_vis_hard"] for key in self.mask_keys_to_visualize
            }
            if batch["segmentations"].shape[-2:] != batch[self.input_key].shape[-2:]:
                masks_to_vis["segmentations"] = self.mask_resizers["segmentation"](
                    batch["segmentations"], batch[self.input_key]
                )
            else:
                masks_to_vis["segmentations"] = batch["segmentations"]
            self._log_inputs(
                batch[self.input_key],
                masks_to_vis,
                mode="val",
            )
            self._log_masks(aux_outputs, self.mask_keys_to_visualize, mode="val")
            self._cleanup_device_cache()

    def on_validation_epoch_end(self):
        if self.val_metrics:
            to_log = {}
            for key, metric in self.val_metrics.items():
                self._add_metric_to_log(to_log, f"val/{key}", metric.compute())
                metric.reset()
            to_log = self._filter_nonfinite_log_values(to_log)
            self.log_dict(to_log, prog_bar=True)
        self._cleanup_device_cache()

    @staticmethod
    def _cleanup_device_cache() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    @staticmethod
    def _add_metric_to_log(
        log_dict: Dict[str, Any], name: str, values: Union[torch.Tensor, Dict[str, torch.Tensor]]
    ):
        if isinstance(values, dict):
            for k, v in values.items():
                log_dict[f"{name}/{k}"] = v
        else:
            log_dict[name] = values

    @staticmethod
    def _filter_nonfinite_log_values(log_dict: Dict[str, Any]) -> Dict[str, Any]:
        filtered = {}
        for name, value in log_dict.items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 1 and torch.isfinite(value.detach()).all():
                    filtered[name] = value
            else:
                filtered[name] = value
        return filtered

    @staticmethod
    def _is_finite_scalar(value: Any) -> bool:
        if value is None:
            return False
        elif isinstance(value, torch.Tensor):
            return bool(value.numel() == 1 and torch.isfinite(value.detach()).all())
        return True

    def _log_inputs(
        self,
        inputs: torch.Tensor,
        masks_by_name: Dict[str, torch.Tensor],
        mode: str,
        step: Optional[int] = None,
    ):
        denorm = Denormalize(input_type=self.input_key)
        if step is None:
            step = self.trainer.global_step

        if self.input_key == "video":
            video = torch.stack([denorm(video) for video in inputs])
            # The ground-truth video itself is not logged, to save W&B storage
            for mask_name, masks in masks_by_name.items():
                if "segmentations" in mask_name:
                    # Do not log ground truth segmentations to save W&B storage
                    continue
                elif "dynamics_predictor" in mask_name:
                    rollout_length = masks.shape[1]
                    trimmed_video = video[:, -rollout_length:]
                    video_with_masks = visualizations.mix_videos_with_masks(trimmed_video, masks)
                else:
                    video_with_masks = visualizations.mix_videos_with_masks(video, masks)
                self._log_video(
                    f"{mode}/video_with_{mask_name}",
                    video_with_masks,
                    global_step=step,
                )
        elif self.input_key == "image":
            image = denorm(inputs)
            # The ground-truth images themselves are not logged, to save W&B storage
            for mask_name, masks in masks_by_name.items():
                image_with_masks = visualizations.mix_images_with_masks(image, masks)
                if "segmentations" in mask_name:
                    # Do not log ground truth segmentations to save W&B storage
                    continue
                self._log_images(
                    f"{mode}/image_with_{mask_name}",
                    image_with_masks,
                    global_step=step,
                )
        else:
            raise ValueError(f"input_type should be 'image' or 'video', but got '{self.input_key}'")

    def _log_masks(
        self,
        aux_outputs,
        mask_keys=("decoder_masks",),
        mode="val",
        types: tuple = ("video",),
        step: Optional[int] = None,
    ):
        if step is None:
            step = self.trainer.global_step
        for mask_key in mask_keys:
            if mask_key in aux_outputs:
                masks = aux_outputs[mask_key]
                if self.input_key == "video":
                    batch, f, n_obj, H, W = masks.shape
                    # Invert the masks
                    video_array = 1 - masks.reshape(batch, f, n_obj * H, W)
                    video_array = video_array.unsqueeze(2).repeat(1, 1, 3, 1, 1)
                    self._log_video(
                        f"{mode}/{mask_key}",
                        (255 * video_array.clamp(0, 1)).byte()[:8],
                        global_step=step,
                        n_examples=n_obj,
                        types=types,
                    )
                elif self.input_key == "image":
                    _, n_obj, H, W = masks.shape
                    first_masks_inverted = 1 - masks[0].reshape(n_obj, 1, H, W)
                    self._log_images(
                        f"{mode}/{mask_key}",
                        first_masks_inverted,
                        global_step=step,
                        n_examples=n_obj,
                    )
                else:
                    raise ValueError(
                        f"input_type should be 'image' or 'video', but got '{self.input_key}'"
                    )

    def _log_video(
        self,
        name: str,
        data: torch.Tensor,
        global_step: int,
        n_examples: int = 8,
        max_frames: int = 8,
        types: tuple = ("video",),
    ):
        n_examples = min(n_examples, data.shape[0])
        data = data[:n_examples]
        tb_logger = self._get_tensorboard_logger()
        wandb_logger = self._get_wandb_logger()

        if "video" in types:
            if tb_logger is not None:
                tb_logger.experiment.add_video(f"{name}/video", data, global_step=global_step)
            if wandb_logger is not None:
                video_array = data.detach().cpu()
                B, F, C, H, W = video_array.shape
                video_array = video_array.permute(1, 2, 3, 0, 4).reshape(F, C, H, B * W)
                # Log video to W&B
                wandb_logger.log_video(f"{name}/video", [video_array.byte().numpy()], format=["mp4"], fps=[24], step=self.global_step)
        if "frames" in types:
            _, num_frames, _, _, _ = data.shape
            num_frames = min(max_frames, num_frames)
            data = data[:, :num_frames]
            data = data.flatten(0, 1).float()
            images_grid = make_grid(data, nrow=num_frames)
            if tb_logger is not None:
                tb_logger.experiment.add_image(f"{name}/frames", images_grid, global_step=global_step)
            if wandb_logger is not None:
                wandb_logger.log_image(f"{name}/frames", [images_grid], step=self.global_step)

    def _save_video(self, name: str, data: torch.Tensor, global_step: int):
        assert (
            data.shape[0] == 1
        ), f"Only single videos saving are supported, but shape is: {data.shape}"
        data = data.cpu().numpy()[0].transpose(0, 2, 3, 1)
        data_dir = self.save_data_dir / name
        data_dir.mkdir(parents=True, exist_ok=True)
        np.save(data_dir / f"{global_step}.npy", data)

    def _log_images(
        self,
        name: str,
        data: torch.Tensor,
        global_step: int,
        n_examples: int = 8,
    ):
        n_examples = min(n_examples, data.shape[0])
        data = data[:n_examples]
        logger = self._get_tensorboard_logger()

        if logger is not None:
            logger.experiment.add_image(
                f"{name}/images", make_grid(data, nrow=n_examples), global_step=global_step
            )

    @staticmethod
    def _remove_padding(
        batch: Dict[str, Any], padding_mask: torch.Tensor
    ) -> Optional[Dict[str, Any]]:
        if torch.all(padding_mask):
            return None

        mask = ~padding_mask
        mask_as_idxs = torch.nonzero(mask).squeeze(-1)

        output = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                output[key] = value[mask]
            elif isinstance(value, list):
                # If mask_as_idxs has a dynamic shape, will cause a minor graph break
                output[key] = [value[idx] for idx in mask_as_idxs]

        return output

    def _get_tensorboard_logger(self):
        if self.loggers is not None:
            for logger in self.loggers:
                if isinstance(logger, pl.loggers.tensorboard.TensorBoardLogger):
                    return logger
        else:
            if isinstance(self.logger, pl.loggers.tensorboard.TensorBoardLogger):
                return self.logger
    
    def _get_wandb_logger(self):
        if self.loggers is not None:
            for logger in self.loggers:
                if isinstance(logger, pl.loggers.WandbLogger):
                    return logger
        else:
            if isinstance(self.logger, pl.loggers.WandbLogger):
                return self.logger
    
    def on_before_optimizer_step(self, optimizer):
        # ----- Encoder grad norms -----
        enc_norms = grad_norm(self.encoder, norm_type=2)
        enc_total = enc_norms.get("grad_2.0_norm_total") if enc_norms else None
        if self._is_finite_scalar(enc_total):
            self.log("grad/encoder_total", enc_total, on_step=True, on_epoch=False)

        encoder_backbone = self.encoder.module.backbone if isinstance(self.encoder, MapOverTime) else self.encoder.backbone
        enc_backbone_norms = grad_norm(encoder_backbone, norm_type=2)
        enc_backbone_total = (
            enc_backbone_norms.get("grad_2.0_norm_total") if enc_backbone_norms else None
        )
        if self._is_finite_scalar(enc_backbone_total):
            self.log("grad/encoder_backbone_total", enc_backbone_total, on_step=True, on_epoch=False)

        encoder_output_transform = (
            self.encoder.module.output_transform if isinstance(self.encoder, MapOverTime) else self.encoder.output_transform
        )
        if encoder_output_transform is not None:
            enc_output_transform_norms = grad_norm(encoder_output_transform, norm_type=2)
            enc_output_transform_total = (
                enc_output_transform_norms.get("grad_2.0_norm_total")
                if enc_output_transform_norms
                else None
            )
            if self._is_finite_scalar(enc_output_transform_total):
                self.log(
                    "grad/encoder_output_transform_total",
                    enc_output_transform_total,
                    on_step=True,
                    on_epoch=False,
                )

        # ----- Decoder grad norms -----
        dec_norms = grad_norm(self.decoder, norm_type=2)
        dec_total = dec_norms.get("grad_2.0_norm_total") if dec_norms else None
        if self._is_finite_scalar(dec_total):
            self.log("grad/decoder_total", dec_total, on_step=True, on_epoch=False)

        # ----- Processor (Slot Attention) grad norms -----
        proc_norms = grad_norm(self.processor, norm_type=2)
        proc_total = proc_norms.get("grad_2.0_norm_total") if proc_norms else None
        if self._is_finite_scalar(proc_total):
            self.log("grad/processor_total", proc_total, on_step=True, on_epoch=False)

        # ----- Dynamics predictor grad norms -----
        if self.dynamics_predictor:
            dyn_norms = grad_norm(self.dynamics_predictor, norm_type=2)
            dyn_total = dyn_norms.get("grad_2.0_norm_total") if dyn_norms else None
            if self._is_finite_scalar(dyn_total):
                self.log("grad/dynamics_predictor_total", dyn_total, on_step=True, on_epoch=False)

        # ----- Full model -----
        full_norms = grad_norm(self, norm_type=2)
        full_total = full_norms.get("grad_2.0_norm_total") if full_norms else None
        if self._is_finite_scalar(full_total):
            self.log("grad/total", full_total, on_step=True, on_epoch=False)

    def on_load_checkpoint(self, checkpoint):
        # Reset timer during loading of the checkpoint
        # as timer is used to track time from the start
        # of the current run.
        if "callbacks" in checkpoint and "Timer" in checkpoint["callbacks"]:
            checkpoint["callbacks"]["Timer"]["time_elapsed"] = {
                "train": 0.0,
                "sanity_check": 0.0,
                "validate": 0.0,
                "test": 0.0,
                "predict": 0.0,
            }
    
    def on_save_checkpoint(self, checkpoint):
        # Remove pre-trained ViT weights to achieve smaller checkpoints
        if not isinstance(self.encoder.module.backbone, TimmExtractor):
            return
        keys_to_remove = []
        for k in checkpoint["state_dict"]:
            if k.startswith("encoder.module.backbone"):
                keys_to_remove.append(k)
        for k in keys_to_remove:
            del checkpoint["state_dict"][k]

    def load_weights_from_checkpoint(
        self, checkpoint_path: str, module_mapping: Optional[Dict[str, str]] = None
    ):
        """Load weights from a checkpoint into the specified modules."""
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=self.device)
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        if module_mapping is None:
            module_mapping = {
                key.split(".")[0]: key.split(".")[0]
                for key in checkpoint
                if hasattr(self, key.split(".")[0])
            }

        for dest_module, source_module in module_mapping.items():
            try:
                module = utils.read_path(self, dest_module)
            except ValueError:
                raise ValueError(f"Module {dest_module} could not be retrieved from model") from None

            state_dict = {}
            for key, weights in checkpoint.items():
                if key.startswith(source_module):
                    if key != source_module:
                        key = key[len(source_module + ".") :]  # Remove prefix
                    state_dict[key] = weights
            if len(state_dict) == 0:
                raise ValueError(
                    f"No weights for module {source_module} found in checkpoint {checkpoint_path}."
                )
            
            if dest_module == "encoder":
                module.load_state_dict(state_dict, strict=False)
            else:
                module.load_state_dict(state_dict)
