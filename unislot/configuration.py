from dataclasses import MISSING, dataclass, field
from functools import reduce
import pathlib
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf


VIT_PARAMS = {
    "vit_small_patch16_224_dino": {"FEAT_DIM": 384, "NUM_PATCHES": 196},
    "vit_small_patch8_224_dino": {"FEAT_DIM": 384, "NUM_PATCHES": 784},
    "vit_base_patch16_224_dino": {"FEAT_DIM": 768, "NUM_PATCHES": 196},
    "vit_base_patch16_448_dino": {"FEAT_DIM": 768, "NUM_PATCHES": 784},
    "vit_base_patch8_224.dino": {"FEAT_DIM": 768, "NUM_PATCHES": 784},
    "vit_base_patch16_224.dino": {"FEAT_DIM": 768, "NUM_PATCHES": 196},
    "vit_base_patch14_dinov2.lvd142m": {"FEAT_DIM": 768, "NUM_PATCHES": 256},
    "vit_small_patch14_dinov2": {"FEAT_DIM": 384, "NUM_PATCHES": 256},
    "vit_large_patch14_dinov2": {"FEAT_DIM": 1024, "NUM_PATCHES": 256},
    "vit_huge_plus_patch16_dinov3.lvd1689m": {"FEAT_DIM": 1280, "NUM_PATCHES": 196},
    "vit_base_patch16_dinov3.lvd1689m": {"FEAT_DIM": 768, "NUM_PATCHES": 196},
    "vit_small_patch16_dinov3.lvd1689m": {"FEAT_DIM": 384, "NUM_PATCHES": 196},
    "vit_base_patch14_reg4_dinov2.lvd142m": {"FEAT_DIM": 768, "NUM_PATCHES": 256},
    "vit_small_patch14_reg4_dinov2.lvd142m": {"FEAT_DIM": 384, "NUM_PATCHES": 256},
}


ModuleConfig = Dict[str, Any]


@dataclass
class ModelConfig:
    initializer: ModuleConfig
    encoder: ModuleConfig
    grouper: ModuleConfig
    decoder: ModuleConfig
    projector: Optional[ModuleConfig] = None
    projector2: Optional[ModuleConfig] = None
    stochastic: bool = False
    adaptive: bool = False
    gumbel_score_network: Optional[ModuleConfig] = None
    dynamics_predictor: Optional[ModuleConfig] = None
    slot_curriculum: Optional[ModuleConfig] = None
    cyclic_inference: bool = False
    predictor: Optional[ModuleConfig] = None
    latent_processor: Optional[ModuleConfig] = None
    mask_resizers: Optional[Dict[str, ModuleConfig]] = None
    losses: Optional[Dict[str, ModuleConfig]] = None
    loss_weights: Optional[Dict[str, float]] = None
    input_type: str = "image"
    target_type: str = "features"
    visualize: bool = False
    visualize_every_n_steps: Optional[int] = 1000
    freeze_encoder_after_step: Optional[int] = None
    masks_to_visualize: Optional[List[str]] = None
    load_weights: Optional[str] = None
    modules_to_load: Optional[Dict[str, str]] = None


@dataclass
class Config:
    optimizer: ModuleConfig = MISSING
    model: ModelConfig = MISSING
    dataset: ModuleConfig = MISSING
    trainer: Optional[ModuleConfig] = field(default_factory=lambda: {})
    train_metrics: Optional[Dict[str, ModuleConfig]] = None
    val_metrics: Optional[Dict[str, ModuleConfig]] = None

    globals: Optional[Dict[str, Any]] = None
    experiment_name: Optional[str] = None
    experiment_group: Optional[str] = None
    seed: Optional[int] = None
    checkpoint_every_n_steps: int = 1000


BASE_KEY = "base"
DELETE_VALUE = "_delete_"
REPLACE_KEY = "_replace_"


def _merge_containers(base: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `child` into `base` (plain containers, interpolations left unresolved).

    - `key: _delete_` removes `key` from the base.
    - A mapping with `_replace_: true` replaces the base mapping instead of being merged into it.
    - Other mappings are merged recursively; all other values override the base value.
    """
    merged = dict(base)
    for key, value in child.items():
        if value == DELETE_VALUE:
            merged.pop(key, None)
        elif isinstance(value, dict) and value.get(REPLACE_KEY):
            merged[key] = {k: v for k, v in value.items() if k != REPLACE_KEY}
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_containers(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_with_base(path: pathlib.Path) -> Dict[str, Any]:
    """Load a YAML config, resolving its optional `base:` (a path relative to the file)."""
    path = pathlib.Path(path).resolve()
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    base = data.pop(BASE_KEY, None)
    if base is None:
        return data
    return _merge_containers(_load_with_base(path.parent / base), data)


def load_config(path: pathlib.Path, overrides: Optional[List[str]] = None) -> OmegaConf:
    """Load a config file.

    A config may start from another one with `base: <relative path>` and only list what differs
    (see `_merge_containers` for the `_delete_` / `_replace_` markers). Ablation configs use this.
    """
    schema = OmegaConf.structured(Config)
    config = OmegaConf.create(_load_with_base(path))

    if overrides is not None:
        if isinstance(overrides, list):

            overrides = OmegaConf.from_dotlist(overrides)
        elif isinstance(overrides, dict):
            overrides = OmegaConf.create(overrides)
        else:
            ValueError("overrides should be dotlist or dict")
        config = OmegaConf.merge(schema, config, overrides)
    else:
        config = OmegaConf.merge(schema, config)

    return config


def resolver_eval(fn: str, *args):
    params, _, body = fn.partition(":")
    if body == "":
        body = params
        params = ""

    if len(params) == 0:
        arg_names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
        assert len(args) <= len(
            arg_names
        ), f"Only up to {len(arg_names)} arguments are supported"
        params = ",".join(arg_names[: len(args)])

    if not params.startswith("lambda "):
        params = "lambda " + params

    return eval(f"{params}: {body}")(*args)


def get_predefined_property(prop, keys):
    value = globals()[prop]
    for key in keys:
        if callable(value):
            value = value(key)
        elif isinstance(value, dict):
            value = value[key]
        else:
            raise ValueError(f"Can not handle type {type(value)}")
    return value


OmegaConf.register_new_resolver("eval", resolver_eval)
OmegaConf.register_new_resolver("add", lambda *args: sum(args))
OmegaConf.register_new_resolver("sub", lambda a, b: a - b)
OmegaConf.register_new_resolver(
    "mul", lambda *args: reduce(lambda prod, cur: prod * cur, args, 1)
)
OmegaConf.register_new_resolver("div", lambda a, b: a / b)
OmegaConf.register_new_resolver("min", lambda *args: min(*args))
OmegaConf.register_new_resolver("max", lambda *args: max(*args))
# should be useful in case of dependencies between config params
OmegaConf.register_new_resolver(
    "config_prop", lambda prop, *keys: get_predefined_property(prop, keys)
)


def input_normalization(vit_model: str) -> str:
    """Input normalization matching the backbone named by `globals.VIT_MODEL`."""
    if "dinov3.sat493m" in vit_model:
        return "SAT493M"
    if "MOVi" in vit_model:  # learnable CNN encoders trained from scratch
        return "MOVi"
    if any(x in vit_model for x in ["dino", "dinov2", "dinov3.lvd1689m"]):
        return "IMAGENET"
    raise ValueError(f"Unknown backbone {vit_model!r}: cannot infer the input normalization")


def set_input_normalization(config) -> None:
    """Write the backbone's input normalization into the train and validation transforms."""
    normalization = input_normalization(config.globals.VIT_MODEL)
    for split in ("train_pipeline", "val_pipeline"):
        if config.dataset.get(split) is not None:
            OmegaConf.update(config, f"dataset.{split}.transforms.normalization", normalization)
