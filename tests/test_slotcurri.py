"""Focused tests for the SlotCurri baseline integration."""

from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch
from torch import nn

from unislot import configuration, losses, models
from unislot.modules.initializers import FixedLearnedInit
from unislot.modules.video import ScanOverTime


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(3, 4)

    def forward(self, video):
        features = self.output(video.flatten(-2).transpose(-1, -2))
        return {"backbone_features": features, "features": features}


class TinyProcessor(nn.Module):
    def forward(self, initial_state, features):
        batch, time, patches, _ = features.shape
        slots = initial_state[:, None].expand(-1, time, -1, -1)
        masks = features.new_full(
            (batch, time, slots.shape[2], patches), 1 / slots.shape[2]
        )
        return {
            "state": slots,
            "corrector": {"masks": masks},
            "slots_keep_decision": None,
        }


class TinyDecoder(nn.Module):
    def forward(self, slots, _positions, _scales, _keep):
        patches = 4
        reconstruction = slots.mean(2, keepdim=True).expand(-1, -1, patches, -1)
        masks = slots.new_full(
            (*slots.shape[:2], slots.shape[2], patches), 1 / slots.shape[2]
        )
        return {"reconstruction": reconstruction, "masks": masks}


class AddStep(nn.Module):
    def forward(self, state, inputs, _step=None):
        return {"state": state + inputs}


def build_tiny_model():
    loss = losses.build(
        {
            "name": "MSELoss",
            "pred_key": "decoder.reconstruction",
            "target_key": "encoder.backbone_features",
            "video_inputs": True,
            "patch_inputs": True,
        }
    )
    return models.ObjectCentricModel(
        lambda configured_modules: configured_modules,
        FixedLearnedInit(n_slots=4, dim=4),
        TinyEncoder(),
        TinyProcessor(),
        TinyDecoder(),
        {"loss_featrec": loss},
        slot_curriculum={
            "slot_counts": [2, 3, 4],
            "expansion_steps": [2, 4],
            "reconstruction_loss": "loss_featrec",
            "clone_noise_scale": 0.2,
        },
        input_type="video",
    )


class SlotCurriTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_configs_load_with_current_metrics(self):
        expected = {
            "clevrer.yml": (324, "clevrer/", "clevrer.yml"),
            "movic.yml": (324, "movi_c/", "movic.yml"),
            "movie.yml": (324, "movi_e/", "movie.yml"),
            "ytvis2019.yml": (324, "ytvis2019/", "ytvis2019.yml"),
            "ytvis2021.yml": (324, "ytvis2021/", "ytvis2021.yml"),
        }
        for filename, (patches, shard_prefix, reference_name) in expected.items():
            with self.subTest(config=filename):
                config = configuration.load_config(CONFIG_DIR / "baselines" / "slotcurri" / filename)
                reference = configuration.load_config(
                    CONFIG_DIR / "unislot" / reference_name
                )
                OmegaConf.resolve(config)
                OmegaConf.resolve(reference)

                self.assertEqual(config.globals.NUM_PATCHES, patches)
                self.assertTrue(config.dataset.train_shards.startswith(shard_prefix))
                self.assertTrue(config.model.cyclic_inference)
                self.assertEqual(
                    config.model.slot_curriculum.slot_counts[-1],
                    config.globals.NUM_SLOTS,
                )
                self.assertEqual(
                    OmegaConf.to_container(config.val_metrics, resolve=True),
                    OmegaConf.to_container(reference.val_metrics, resolve=True),
                )
                built_losses = [
                    losses.build(
                        {
                            "pred_key": "decoder.reconstruction",
                            "target_key": "encoder.backbone_features",
                            "video_inputs": True,
                            "patch_inputs": True,
                            **loss_config,
                        }
                    )
                    for loss_config in config.model.losses.values()
                ]
                self.assertEqual(len(built_losses), 3)
                self.assertTrue(any(isinstance(loss, losses.SSIMLoss) for loss in built_losses))

    def test_ssim_loss_is_finite_and_differentiable(self):
        target = torch.randn(2, 4, 16, 6)
        prediction = (target + 0.1 * torch.randn_like(target)).requires_grad_()
        loss = losses.SSIMLoss(
            "prediction",
            "target",
            video_inputs=True,
            patch_inputs=True,
            keep_input_dim=True,
        )
        outputs = {"prediction": prediction, "target": target}
        prediction = loss.get_prediction(outputs)
        target = loss.get_target({}, outputs)
        self.assertEqual(prediction.shape, (2, 4, 16, 6))
        self.assertEqual(target.shape, (2, 4, 16, 6))
        value = loss(prediction, target)
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertIsNotNone(prediction.grad)

        with self.assertRaisesRegex(ValueError, "square patch grid"):
            loss(torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4))

    def test_curriculum_expands_and_restores_state(self):
        model = build_tiny_model()
        inputs = {"video": torch.randn(2, 3, 3, 2, 2)}

        model.train()
        output = model(inputs)
        self.assertEqual(output["processor"]["state"].shape[2], 2)
        model._record_slot_curriculum_errors(output, global_step=1)
        self.assertGreater(model.initializer._slot_curriculum_errors[:2].sum(), 0)

        source = model.initializer.slots[:, 0].detach().clone()
        model.initializer._slot_curriculum_errors[:2] = torch.tensor([9.0, 1.0])
        model._curriculum_noise_scale = 0.0
        model._prepare_slot_curriculum(global_step=2)
        self.assertEqual(model._active_slot_count, 3)
        self.assertEqual(model.initializer._slot_curriculum_stage.item(), 1)
        torch.testing.assert_close(model.initializer.slots[:, 2], source)

        model.initializer._slot_curriculum_errors.zero_()
        model._prepare_slot_curriculum(global_step=4)
        self.assertEqual(model._active_slot_count, 4)
        self.assertTrue(torch.isfinite(model.initializer.slots).all())

        restored = build_tiny_model()
        restored.load_state_dict(model.state_dict())
        restored._prepare_slot_curriculum(global_step=4)
        self.assertEqual(restored.initializer._slot_curriculum_stage.item(), 2)
        self.assertEqual(restored._active_slot_count, 4)

        model.eval()
        self.assertEqual(model(inputs)["processor"]["state"].shape[2], 4)

    def test_cyclic_scan_is_opt_in_and_eval_only(self):
        inputs = torch.tensor([[[1.0], [2.0], [3.0]]])
        initial = torch.zeros(1, 1)

        ordinary = ScanOverTime(AddStep())
        torch.testing.assert_close(
            ordinary(initial, inputs)["state"],
            torch.tensor([[[1.0], [3.0], [6.0]]]),
        )

        cyclic = ScanOverTime(AddStep(), cycle_on_eval=True)
        cyclic.eval()
        torch.testing.assert_close(
            cyclic(initial, inputs)["state"],
            torch.tensor([[[9.0], [8.0], [6.0]]]),
        )


if __name__ == "__main__":
    unittest.main()
