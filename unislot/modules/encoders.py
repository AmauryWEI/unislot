from typing import Any, Dict, List, Optional, Union

import einops
import timm
import torch
import torchvision
from torch import nn

from unislot.modules import utils
from unislot.utils import config_as_kwargs, make_build_fn


@make_build_fn(__name__, "encoder")
def build(config, name: str):
    if name == "FrameEncoder":
        pos_embed = None
        if config.get("pos_embed"):
            pos_embed = utils.build_module(config.pos_embed)

        output_transform = None
        if config.get("output_transform"):
            output_transform = utils.build_module(config.output_transform)

        return FrameEncoder(
            backbone=utils.build_module(config.backbone, default_group="encoders"),
            pos_embed=pos_embed,
            output_transform=output_transform,
            main_features_key=config.backbone.features[0],
            **config_as_kwargs(config, ("backbone", "pos_embed", "output_transform")),
        )
    else:
        return None


class FrameEncoder(nn.Module):
    """Module reducing image to set of features."""

    def __init__(
        self,
        backbone: nn.Module,
        pos_embed: Optional[nn.Module] = None,
        output_transform: Optional[nn.Module] = None,
        spatial_flatten: bool = False,
        main_features_key: str = "vit_block12",
    ):
        super().__init__()
        self.backbone = backbone
        self.pos_embed = pos_embed
        self.output_transform = output_transform
        self.spatial_flatten = spatial_flatten
        self.main_features_key = main_features_key

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        # images: batch x n_channels x height x width
        backbone_features = self.backbone(images)
        if isinstance(backbone_features, dict):
            features = backbone_features[self.main_features_key].clone()
        else:
            features = backbone_features.clone()

        if self.pos_embed:
            features = self.pos_embed(features)

        if self.spatial_flatten:
            features = einops.rearrange(features, "b c h w -> b (h w) c")
        if self.output_transform:
            features = self.output_transform(features)

        assert (
            features.ndim == 3
        ), f"Expect output shape (batch, tokens, dims), but got {features.shape}"
        if isinstance(backbone_features, dict):
            for k, backbone_feature in backbone_features.items():
                if self.spatial_flatten:
                    backbone_features[k] = einops.rearrange(backbone_feature, "b c h w -> b (h w) c")
                assert (
                    backbone_feature.ndim == 3
                ), f"Expect output shape (batch, tokens, dims), but got {backbone_feature.shape}"
            main_backbone_features = backbone_features[self.main_features_key]

            return {
                "features": features,
                "backbone_features": main_backbone_features,
                **backbone_features,
            }
        else:
            if self.spatial_flatten:
                backbone_features = einops.rearrange(backbone_features, "b c h w -> b (h w) c")
            assert (
                backbone_features.ndim == 3
            ), f"Expect output shape (batch, tokens, dims), but got {backbone_features.shape}"

            return {
                "features": features,
                "backbone_features": backbone_features,
            }


class TimmExtractor(nn.Module):
    """Feature extractor utilizing models from timm library."""

    # Convenience aliases for feature keys
    FEATURE_ALIASES = {
        # ResNet
        **{f"resnet_block{i}": f"layer{i}" for i in range(1, 5)},
        # ViT
        **{f"vit_block{i + 1}": f"blocks.{i}" for i in range(32)},
        **{f"vit_block_values{i + 1}": f"blocks.{i}.attn.qkv" for i in range(32)},
        **{f"vit_block_queries{i + 1}": f"blocks.{i}.attn.qkv" for i in range(32)},
        **{f"vit_block_keys{i + 1}": f"blocks.{i}.attn.qkv" for i in range(32)},
        "vit_output": "norm",
        # ConvNeXt
        **{f"convnext_stage{i}": f"stages.{i-1}" for i in range(1, 5)},
        "convnext_output": "head.norm",
    }
    FEATURE_MAPPING = {
        # ResNet
        **{f"layer{i}": f"resnet_block{i}" for i in range(1, 5)},
        # ViT
        **{f"blocks.{i}": f"vit_block{i + 1}" for i in range(32)},
        **{f"blocks.{i}.attn.qkv": f"vit_block_keys{i + 1}" for i in range(32)},
        "norm": "vit_output",
        # ConvNeXt
        **{f"stages.{i}": f"convnext_stage{i + 1}" for i in range(4)},
        "head.norm": "convnext_output",

    }

    def __init__(
        self,
        model: str,
        pretrained: bool = False,
        frozen: bool = False,
        features: Optional[Union[str, List[str]]] = None,
        checkpoint_path: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.model_name = model
        self.frozen = frozen
        self.features = [features] if isinstance(features, str) else features
        self.is_vit = self.model_name.startswith("vit")
        self.strip_registers = "dinov3" in model or "_reg4_dinov2" in model

        self.model = TimmExtractor._create_model(self.model_name, pretrained, checkpoint_path, model_kwargs)

        # Freeze the model
        if self.frozen:
            self.requires_grad_(False)
            self.model.requires_grad_(False)

        # Create the torch.fx graph only after moving the model on the proper device (to fix CUDA errors)
        self._fx_created = False

        # Figure-out the device manually (not ideal, but patches checkpoint loading issues)
        # The FX graph must be created before loading a checkpoint
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"Forcefully creating the torch.FX graph on device '{device}'")
        self._create_fx(device)
    
    def _create_fx(self, device: torch.device):
        # Move the model first to the right device before computing torch.fx graph
        self.model.to(device)

        # Save ref to final layernorm (for ViTs) which gets dropped by torch.fx
        if self.is_vit and hasattr(self.model, "norm") and self.features is not None:
            self.final_norm = self.model.norm
        else:
            self.final_norm = None

        if self.features is not None:
            nodes = torchvision.models.feature_extraction.get_graph_node_names(self.model)[0]

            features = []
            for name in self.features:
                if name in TimmExtractor.FEATURE_ALIASES:
                    name = TimmExtractor.FEATURE_ALIASES[name]

                if not any(node.startswith(name) for node in nodes):
                    raise ValueError(
                        f"Requested features under node {name}, but this node does "
                        f"not exist in model {self.model_name}. Available nodes: {nodes}"
                    )

                features.append(name)

            self.model = torchvision.models.feature_extraction.create_feature_extractor(self.model, features)

            # Re-attach final layernorm (pruned by torch FX)
            if not hasattr(self.model, "norm"):
                self.model.norm = self.final_norm
            if self.final_norm is not None:
                del self.final_norm

        # Re-freeze the model in case torch.fx unfroze some layers
        if self.frozen:
            self.requires_grad_(False)
            self.model.requires_grad_(False)

        self._fx_created = True

    @staticmethod
    def _create_model(
        model_name: str,
        pretrained: bool,
        checkpoint_path: Optional[str],
        model_kwargs: Optional[Dict[str, Any]],
        trials: int = 0,
    ) -> nn.Module:
        if model_kwargs is None:
            model_kwargs = {}

        try:
            model = timm.create_model(
                model_name, pretrained=pretrained, checkpoint_path=checkpoint_path, **model_kwargs
            )
        except (FileExistsError, FileNotFoundError):
            # Timm uses Hugginface hub for loading the files, which does some symlinking in the
            # background when loading the checkpoint. When multiple concurrent jobs attempt to
            # load the checkpoint, this can create conflicts, because the symlink is first removed,
            # then created again by each job. We attempt to catch the resulting errors here, and
            # retry creating the model, up to 3 times.
            if trials == 2:
                raise
            else:
                model = None

        if model is None:
            model = TimmExtractor._create_model(
                model_name, pretrained, checkpoint_path, model_kwargs, trials=trials + 1
            )

        return model

    def forward(self, inp):
        # Lazy creation of the torch FX feature extractor (fixes torch.device errors)
        if not self._fx_created:
            self._create_fx(inp.device)

        if self.frozen:
            with torch.no_grad():
                outputs = self.model(inp)
        else:
            outputs = self.model(inp)

        if self.features is not None:
            if self.is_vit:
                if self.strip_registers:
                    outputs = {k: v[:, 5:] for k, v in outputs.items()}  # Remove CLS token + registers
                else:
                    outputs = {k: v[:, 1:] for k, v in outputs.items()}  # Remove CLS token
            outputs = {self.FEATURE_MAPPING[key]: value for key, value in outputs.items()}
            for name in self.features:
                if ("keys" in name) or ("queries" in name) or ("values" in name):
                    feature_name = name.replace("queries", "keys").replace("values", "keys")
                    B, N, C = outputs[feature_name].shape
                    qkv = outputs[feature_name].reshape(
                        B, N, 3, C // 3
                    )  # outp has shape B, N, 3 * H * (C // H)
                    q, k, v = qkv.unbind(2)
                    if "keys" in name:
                        outputs[name] = k
                    elif "queries" in name:
                        outputs[name] = q
                    elif "values" in name:
                        outputs[name] = v
                    else:
                        raise ValueError(f"Unknown feature name {name}.")

            if len(outputs) == 1:
                # Return a single feature map directly instead of a dict
                return next(iter(outputs.values()))
            else:
                return outputs
        else:
            return outputs
