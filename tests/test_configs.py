"""Every released config loads, resolves and builds a model (CPU, no data, no downloads)."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from unislot import configuration, data, metrics, models

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = sorted(CONFIG_ROOT.rglob("*.yml"))


def _disable_pretrained_weights(node):
    """Avoid downloading backbone weights: the architecture is all we need here."""
    if isinstance(node, dict):
        if node.get("name") == "TimmExtractor":
            node["pretrained"] = False
        for value in node.values():
            _disable_pretrained_weights(value)
    elif isinstance(node, list):
        for value in node:
            _disable_pretrained_weights(value)


def test_configs_found():
    assert len(CONFIGS) > 100


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(CONFIG_ROOT)))
def test_config_builds(path, monkeypatch):
    config = configuration.load_config(path)
    OmegaConf.resolve(config)
    assert "base" not in config, "base: must be consumed by load_config"

    model_config = OmegaConf.to_container(config.model, resolve=True)
    _disable_pretrained_weights(model_config)
    model_config = OmegaConf.merge(OmegaConf.structured(configuration.ModelConfig), model_config)

    # SlotFormer configs load a trained object-centric model; checkpoints are not needed here.
    monkeypatch.setattr(models.ObjectCentricModel, "load_weights_from_checkpoint", lambda *a, **k: None)

    val_metrics = {name: metrics.build(cfg) for name, cfg in (config.val_metrics or {}).items()}
    model = models.build(model_config, config.optimizer, val_metrics=val_metrics)
    assert sum(p.numel() for p in model.parameters()) > 0

    configuration.set_input_normalization(config)
    data.build(config.dataset)  # validates the dataset/pipeline/transform configuration
