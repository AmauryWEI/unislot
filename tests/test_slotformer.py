"""Run with: python -m unittest discover -s tests -p 'test_slotformer.py'."""

from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch
from torch import nn

from unislot import configuration, losses, metrics, models, modules
from unislot.modules.decoders import SpatialBroadcastDecoder
from unislot.modules.dynamics import SlotFormer
from unislot.modules.groupers import InvariantSlotAttention
from unislot.modules.initializers import FixedLearnedInit
from unislot.modules.utils import Resizer, UniversalSoftPositionEmbed
from unislot.modules.video import LatentProcessor, MapOverTime, ScanOverTime


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
CONFIG_DIR = CONFIG_ROOT / "slotformer" / "unislot"


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 8)

    def forward(self, video):
        return {"features": self.projection(video.flatten(-2).transpose(-1, -2))}


class SlotFormerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def predictor(self, structured=True):
        return SlotFormer(
            num_slots=2, slot_size=8, history_len=3, d_model=8,
            num_layers=1, num_heads=2, ffn_dim=16, dropout=0.0,
            structured_state=structured,
        ).eval()

    def test_residual_appearance_scale_and_complete_feedback(self):
        predictor = self.predictor()
        state = torch.randn(1, 3, 2, 13)
        state[..., 10:12] = 0.4
        state[..., -1] = 0  # Inactive appearance and geometry must not be erased.
        with torch.no_grad():
            predictor.out_proj.weight.zero_()
            predictor.out_proj.bias.copy_(torch.tensor([0.7] * 8 + [0.2, -0.1, 0, 0, -1]))
        inputs = []
        handle = predictor.in_proj.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0].detach().clone())
        )
        result = predictor(state, rollout_len=2)
        handle.remove()
        expected_appearance_1 = state[:, -1, :, :8] + 0.7
        expected_appearance_2 = expected_appearance_1 + 0.7
        torch.testing.assert_close(result["next_slots"][:, 0], expected_appearance_1)
        torch.testing.assert_close(result["next_slots"][:, 1], expected_appearance_2)
        delta = torch.tensor([0.2, -0.1])
        torch.testing.assert_close(result["next_pos"][:, 0], state[:, -1, :, 8:10] + delta)
        torch.testing.assert_close(result["next_pos"][:, 1], state[:, -1, :, 8:10] + 2 * delta)
        torch.testing.assert_close(result["next_pos_delta"], delta.expand(1, 2, 2, 2))
        torch.testing.assert_close(result["next_scale"], torch.full((1, 2, 2, 2), 0.4))
        torch.testing.assert_close(
            result["next_activation"],
            state[:, -1:, :, -1:].expand_as(result["next_activation"]),
        )
        torch.testing.assert_close(inputs[0], state.flatten(1, 2))
        torch.testing.assert_close(inputs[1][:, -2:], result["next_state"][:, 0])

    def test_residual_heads_start_at_copy_last(self):
        predictor = self.predictor()
        state = torch.randn(1, 3, 2, 13)
        state[..., 10:12] = 0.4
        result = predictor(state, rollout_len=1)
        torch.testing.assert_close(result["next_slots"][:, 0], state[:, -1, :, :8])
        torch.testing.assert_close(result["next_scale"][:, 0], state[:, -1, :, 10:12])

    def test_dynamics_loss_masks_inactive_slots_and_decays_over_time(self):
        loss = losses.DynamicsLoss(
            pred_key="prediction",
            target_key="target",
            mask_key="activation",
            time_decay=0.5,
            video_inputs=True,
            patch_inputs=False,
            keep_input_dim=True,
        )
        outputs = {
            "prediction": torch.tensor([[[[2.0], [100.0]], [[2.0], [0.0]]]]),
            "target": torch.zeros(1, 2, 2, 1),
            "activation": torch.tensor([[[[1.0], [0.0]], [[1.0], [1.0]]]]),
        }
        target = loss.get_target({}, outputs)
        value = loss(loss.get_prediction(outputs), target)
        torch.testing.assert_close(value, torch.tensor(10.0 / 3.0))

    def test_unstructured_dynamics_loss_is_flattened_mse(self):
        loss = losses.DynamicsLoss(
            pred_key="prediction",
            target_key="target",
            video_inputs=True,
            patch_inputs=True,
        )
        outputs = {
            "prediction": torch.zeros(1, 2, 3, 1),
            "target": torch.arange(12.0).reshape(1, 4, 3, 1),
        }
        prediction = loss.get_prediction(outputs)
        target = loss.get_target({}, outputs)
        expected = (prediction - target[:, -prediction.shape[1] :]).square().mean()
        torch.testing.assert_close(loss(prediction, target), expected)

    def test_all_structured_configs_use_masked_decayed_loss(self):
        config_dirs = sorted((CONFIG_ROOT / "slotformer").iterdir())
        for config_dir in config_dirs:
            for config_path in config_dir.glob("*.yml"):
                config = configuration.load_config(config_path)
                OmegaConf.resolve(config)
                if not config.model.dynamics_predictor.get("structured_state", False):
                    continue
                for loss_config in config.model.losses.values():
                    self.assertEqual(loss_config.name, "DynamicsLoss", config_path)
                    self.assertEqual(
                        loss_config.mask_key, "dynamics_targets.activation", config_path
                    )
                    self.assertEqual(loss_config.time_decay, 0.9, config_path)

    def test_videosaur_movie_slotformer_uses_movie_model(self):
        config = configuration.load_config(CONFIG_ROOT / "slotformer/videosaur/movie.yml")
        base = configuration.load_config(CONFIG_ROOT / "baselines/videosaur/movie.yml")
        OmegaConf.resolve(config)
        OmegaConf.resolve(base)

        for component in (
            "initializer",
            "encoder",
            "grouper",
            "latent_processor",
            "decoder",
            "predictor",
        ):
            self.assertEqual(config.model[component], base.model[component], component)
        self.assertEqual(config.globals.NUM_SLOTS, 15)
        self.assertEqual(config.globals.NUM_PATCHES, 256)
        self.assertEqual(config.globals.VIT_MODEL, "vit_base_patch16_224.dino")
        self.assertEqual(config.model.dynamics_predictor.history_len, 6)
        self.assertEqual(config.dataset.train_pipeline.chunk_size, 16)
        self.assertEqual(config.dataset.val_pipeline.chunk_size, 16)
        self.assertEqual(config.dataset.train_shards, base.dataset.train_shards)
        self.assertEqual(config.dataset.val_shards, base.dataset.val_shards)

    def test_geometry_history_and_future_independence(self):
        predictor = self.predictor()
        sequence = torch.randn(1, 5, 2, 13)
        expected = predictor(sequence)["next_state"]
        changed_future = sequence.clone()
        changed_future[:, 3:] += 100
        torch.testing.assert_close(predictor(changed_future)["next_state"], expected)
        torch.testing.assert_close(predictor(sequence[:, :3], rollout_len=2)["next_state"], expected)
        for component in (slice(8, 10), slice(10, 12), slice(12, 13)):
            changed_history = sequence.clone()
            changed_history[:, :2, :, component] += 1
            self.assertFalse(torch.allclose(predictor(changed_history)["next_state"], expected))

    def test_unstructured_absolute_prediction_and_validation(self):
        predictor = self.predictor(structured=False)
        clone = self.predictor(structured=False)
        clone.load_state_dict(predictor.state_dict(), strict=True)
        sequence = torch.randn(1, 5, 2, 8)
        torch.testing.assert_close(clone(sequence)["next_state"], predictor(sequence)["next_state"])
        self.assertEqual(set(predictor(sequence)), {"next_state"})
        with torch.no_grad():
            predictor.out_proj.weight.zero_()
            predictor.out_proj.bias.fill_(0.4)
        torch.testing.assert_close(predictor(sequence)["next_state"], torch.full((1, 2, 2, 8), 0.4))
        with self.assertRaises(ValueError):
            predictor(sequence[:, :3])
        with self.assertRaises(ValueError):
            predictor(sequence, rollout_len=2)
        with self.assertRaises(ValueError):
            predictor(torch.zeros(1, 3, 2, 13), rollout_len=2)

    def test_configs_and_model_integration(self):
        for filename, history, rollout, patch_inputs, num_slots in (
            ("clevrer.yml", 6, 10, False, 7),
            ("ytvis2021.yml", 10, 5, True, 7),
            ("movic.yml", 6, 10, True, 11),
            ("movie.yml", 6, 10, True, 15),
        ):
            with self.subTest(config=filename):
                config = configuration.load_config(CONFIG_DIR / filename)
                OmegaConf.resolve(config)
                configured_predictor = modules.build_dynamics_predictor(config.model.dynamics_predictor)
                self.assertEqual(configured_predictor.in_proj.in_features, 133)
                self.assertEqual(configured_predictor.history_len, history)
                self.assertEqual(configured_predictor.num_slots, num_slots)
                self.assertEqual(config.dataset.val_pipeline.chunk_size, history + rollout)
                self.assertFalse(config.model.stochastic)
                self.assertFalse(config.model.latent_processor.sample_gates)
                self.assertEqual(config.model.target_type == "features", patch_inputs)
                if True:
                    original = configuration.load_config(CONFIG_ROOT / "unislot" / filename)
                    for component in ("initializer", "encoder", "grouper", "decoder", "predictor", "gumbel_score_network"):
                        expected = original.model[component]
                        self.assertEqual(
                            OmegaConf.to_container(config.model[component], resolve=True),
                            OmegaConf.to_container(expected, resolve=True),
                        )
                    for field in ("train_shards", "val_shards", "val_size"):
                        self.assertEqual(config.dataset[field], original.dataset[field])
                    for split in ("train_pipeline", "val_pipeline"):
                        self.assertEqual(config.dataset[split].transforms, original.dataset[split].transforms)
                loss_fns = {name: losses.build(spec) for name, spec in config.model.losses.items()}
                gate = nn.Linear(8, 2)
                with torch.no_grad():
                    gate.weight.zero_()
                    gate.bias.copy_(torch.tensor([1.0, -1.0]))
                processor = LatentProcessor(
                    InvariantSlotAttention(8, 8, 2, (2, 2), n_iters=2),
                    slot_dim=8, stochastic=False, gumbel_score_network=gate, sample_gates=False,
                )
                decoder = SpatialBroadcastDecoder(
                    inp_dim=8, outp_dim=8 if patch_inputs else 3,
                    backbone=nn.Identity(), initial_size=2, backbone_dim=8,
                    patch_inputs=patch_inputs,
                    pos_embed=UniversalSoftPositionEmbed(8, (2, 2), flatten=False),
                )
                model = models.ObjectCentricModel(
                    None, FixedLearnedInit(n_slots=2, dim=8), TinyEncoder(),
                    ScanOverTime(processor), MapOverTime(decoder), loss_fns,
                    loss_weights=dict(config.model.loss_weights), input_type="video",
                    dynamics_predictor=self.predictor(),
                    mask_resizers={"decoder": Resizer(video_inputs=True, patch_inputs=patch_inputs)},
                ).eval()
                batch = {"video": torch.randn(1, 5, 3, 2, 2)}
                first = model(batch)
                repeated = model(batch)
                torch.testing.assert_close(first["decoder"]["predicted_masks"], repeated["decoder"]["predicted_masks"])
                torch.testing.assert_close(first["processor"]["slots_keep_decision"], torch.zeros(1, 5, 2, 1))
                teacher_pos = first["processor"]["corrector"]["s_pos"].squeeze(-2)
                torch.testing.assert_close(first["dynamics_targets"]["pos_delta"], teacher_pos[:, 3:] - teacher_pos[:, 2:-1])
                self.assertTrue(all(not target.requires_grad for target in first["targets"].values()))
                self.assertEqual(first["decoder"]["predicted_reconstruction"].shape[:2], (1, 2))
                future_changed = {"video": batch["video"].clone()}
                future_changed["video"][:, 3:] += 10
                torch.testing.assert_close(model(future_changed)["dynamics_predictor"]["next_state"], first["dynamics_predictor"]["next_state"])

                aux = model.aux_forward(batch, first)
                ground_truth = torch.tensor([[0, 1], [1, 0]])
                ground_truth = nn.functional.one_hot(ground_truth, 2).permute(2, 0, 1)
                ground_truth = ground_truth.expand(1, 2, 2, 2, 2)
                for spec in config.val_metrics.values():
                    metric = metrics.build(spec)
                    metric.update(segmentations=ground_truth, **aux)
                    self.assertTrue(torch.isfinite(metric.compute()).all())

                model.train()
                self.assertTrue(model.dynamics_predictor.training)
                for frozen in (model.encoder, model.initializer, model.processor, model.decoder):
                    self.assertFalse(frozen.training)
                output = model(batch)
                total, components = model.compute_loss(output)
                self.assertTrue(torch.isfinite(total))
                self.assertEqual(len(components), 3)
                total.backward()
                for name, parameter in model.named_parameters():
                    if name.startswith("dynamics_predictor.") and parameter.requires_grad:
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    else:
                        self.assertFalse(parameter.requires_grad, name)
                        self.assertIsNone(parameter.grad, name)


if __name__ == "__main__":
    unittest.main()
