"""Focused tests for the SRL baseline integration."""

from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch
from torch import nn

from unislot import configuration, losses, models, modules
from unislot.modules.groupers import SlotAttention
from unislot.modules.initializers import FixedLearnedInit


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 6)
        self.output = nn.Linear(6, 4)

    def forward(self, video):
        tokens = video.flatten(-2).transpose(-1, -2)
        backbone_features = self.backbone(tokens)
        return {
            "backbone_features": backbone_features,
            "features": self.output(backbone_features),
        }


class TinyProcessor(nn.Module):
    def forward(self, initial_state, features):
        batch, time, patches, _ = features.shape
        slots = initial_state[:, None].expand(-1, time, -1, -1)
        n_slots = slots.shape[2]
        masks = features.new_full((batch, time, n_slots, patches), 1 / n_slots)
        regularization_masks = features.new_full(
            (batch, time, n_slots, patches), 1 / patches
        )
        return {
            "state": slots,
            "corrector": {
                "masks": masks,
                "masks_for_regularization": regularization_masks,
            },
            "slots_keep_decision": None,
        }


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(4, 6)

    def forward(self, slots, _positions, _scales, _keep):
        batch, time, n_slots, _ = slots.shape
        patches = 4
        reconstruction = self.output(slots).mean(2, keepdim=True).expand(-1, -1, patches, -1)
        masks = slots.new_full((batch, time, n_slots, patches), 1 / n_slots)
        return {"reconstruction": reconstruction, "masks": masks}


class RecordingOptimizer:
    def __init__(self):
        self.module_names = None

    def __call__(self, configured_modules):
        self.module_names = set(configured_modules)
        return configured_modules


class SRLTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_configs_load_and_use_current_conventions(self):
        expected = {
            "clevrer.yml": (324, "clevrer/", "clevrer.yml"),
            "movic.yml": (324, "movi_c/", "movic.yml"),
            "movie.yml": (324, "movi_e/", "movie.yml"),
            "ytvis2019.yml": (324, "ytvis2019/", "ytvis2019.yml"),
            "ytvis2021.yml": (324, "ytvis2021/", "ytvis2021.yml"),
        }
        for filename, (n_patches, shard_prefix, metric_reference) in expected.items():
            with self.subTest(config=filename):
                config = configuration.load_config(CONFIG_DIR / "baselines" / "srl" / filename)
                OmegaConf.resolve(config)
                reference = configuration.load_config(
                    CONFIG_DIR / "unislot" / metric_reference
                )
                OmegaConf.resolve(reference)
                self.assertEqual(config.globals.NUM_PATCHES, n_patches)
                self.assertEqual(config.globals.ACCUMULATE_GRAD_BATCHES, 1)
                self.assertTrue(config.dataset.train_shards.startswith(shard_prefix))
                self.assertNotIsInstance(config.model.encoder.backbone.features, str)
                self.assertTrue(config.model.grouper.return_masks_for_regularization)
                self.assertIsInstance(modules.build_module(config.model.projector), nn.Linear)
                self.assertIsInstance(modules.build_module(config.model.projector2), nn.Linear)
                self.assertEqual(
                    OmegaConf.to_container(config.val_metrics, resolve=True),
                    OmegaConf.to_container(reference.val_metrics, resolve=True),
                )

                defaults = {
                    "pred_key": "decoder.reconstruction",
                    "target_key": "encoder.backbone_features",
                    "video_inputs": True,
                    "patch_inputs": True,
                }
                built = [
                    losses.build({**defaults, **loss_config})
                    for loss_config in config.model.losses.values()
                ]
                self.assertEqual(len(built), 5)

        configuration.load_config(CONFIG_DIR / "baselines" / "slotcontrast" / "movic.yml")

    def test_regularization_masks_are_opt_in_and_patch_normalized(self):
        slots = torch.randn(2, 3, 4)
        features = torch.randn(2, 8, 4)
        ordinary = SlotAttention(4, 4, n_iters=2)(slots, features)
        self.assertNotIn("masks_for_regularization", ordinary)

        output = SlotAttention(
            4, 4, n_iters=2, return_masks_for_regularization=True
        )(slots, features)
        self.assertEqual(output["masks_for_regularization"].shape, (2, 3, 8))
        torch.testing.assert_close(
            output["masks_for_regularization"].sum(-1), torch.ones(2, 3)
        )

    def test_srl_losses_are_finite_differentiable_and_scheduled(self):
        batch, time, patches, dims, n_slots = 2, 4, 8, 4, 3
        state = torch.randn(batch, time, n_slots, dims, requires_grad=True)
        outputs = {
            "encoder": {
                "feat_recon": torch.randn(batch, time, patches, dims, requires_grad=True),
                "feat_orig_dec": torch.randn(batch, time, patches, dims),
                "feat_trainable": torch.randn(batch, time, patches, dims, requires_grad=True),
                "feat_orig_enc": torch.randn(batch, time, patches, 6),
            },
            "processor": {
                "state": state,
                "corrector": {
                    "masks": torch.softmax(
                        torch.randn(batch, time, n_slots, patches), dim=2
                    ),
                    "masks_for_regularization": torch.softmax(
                        torch.randn(batch, time, n_slots, patches), dim=-1
                    ),
                },
            },
            "decoder": {
                "masks": torch.softmax(
                    torch.randn(batch, time, n_slots, patches), dim=2
                )
            },
        }
        specs = (
            dict(
                name="SRLSlotContrastiveLoss",
                pred_key="processor.state",
                target_key="processor.state",
            ),
            dict(
                name="SRLSlotRedundancyLoss",
                pred_key="processor.corrector.masks_for_regularization",
                target_key="processor.state",
                k=2,
                train_end=10,
            ),
            dict(
                name="SRLDecoderConsistencyLoss",
                pred_key="encoder.feat_recon",
                target_key="encoder.feat_orig_dec",
                mask_key="processor.corrector.masks",
                train_start=0,
                group_frame=2,
            ),
            dict(
                name="SRLEncoderConsistencyLoss",
                pred_key="encoder.feat_trainable",
                target_key="encoder.feat_orig_enc",
                mask_key="decoder.masks",
                train_start=0,
                group_frame=2,
                topk=2,
            ),
        )
        values = []
        for spec in specs:
            loss = losses.build(
                {**spec, "video_inputs": True, "patch_inputs": False, "keep_input_dim": True}
            )
            value = loss(
                loss.get_prediction(outputs), loss.get_target({}, outputs), global_step=1
            )
            self.assertTrue(torch.isfinite(value), spec["name"])
            values.append(value)
        sum(values).backward()
        self.assertIsNotNone(state.grad)
        self.assertIsNotNone(outputs["encoder"]["feat_recon"].grad)
        self.assertIsNotNone(outputs["encoder"]["feat_trainable"].grad)

        redundancy = losses.build(
            {
                "name": "SRLSlotRedundancyLoss",
                "pred_key": "processor.corrector.masks_for_regularization",
                "target_key": "processor.state",
                "video_inputs": True,
                "patch_inputs": False,
                "keep_input_dim": True,
                "train_end": 10,
            }
        )
        self.assertEqual(
            redundancy(
                redundancy.get_prediction(outputs),
                redundancy.get_target({}, outputs),
                global_step=11,
            ).item(),
            0.0,
        )

    def test_model_exposes_and_optimizes_projected_features(self):
        optimizer = RecordingOptimizer()
        projector = nn.Linear(6, 4, bias=False)
        projector2 = nn.Linear(4, 4, bias=False)
        model = models.ObjectCentricModel(
            optimizer,
            FixedLearnedInit(n_slots=3, dim=4),
            TinyEncoder(),
            TinyProcessor(),
            TinyDecoder(),
            {},
            projector=projector,
            projector2=projector2,
            input_type="video",
        )
        model.configure_optimizers()
        self.assertIn("projector", optimizer.module_names)
        self.assertIn("projector2", optimizer.module_names)

        output = model({"video": torch.randn(2, 4, 3, 2, 2)})
        encoder = output["encoder"]
        self.assertEqual(encoder["feat_recon"].shape, (2, 4, 4, 4))
        self.assertEqual(encoder["feat_trainable"].shape, (2, 4, 4, 4))
        self.assertFalse(encoder["feat_orig_dec"].requires_grad)
        self.assertFalse(encoder["feat_orig_enc"].requires_grad)
        objective = (
            encoder["feat_recon"].square().mean()
            + encoder["feat_trainable"].square().mean()
        )
        objective.backward()
        self.assertIsNotNone(projector.weight.grad)
        self.assertIsNotNone(projector2.weight.grad)


if __name__ == "__main__":
    unittest.main()
