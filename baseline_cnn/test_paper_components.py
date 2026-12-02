"""CPU checks for the CNN paper components. Run with unittest discovery."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from cnn_lib import (
    TARGETS, BaselineCNN, DualKernelAdapter, MHCNeck, ResidualNeck, RunConfig,
    SplitData, StandardAdapter, build_model, load_base_weights, parameter_groups, sinkhorn_knopp, train_run,
)


class PaperComponentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_identity_and_capacity_at_cnn_and_resnet_dimensions(self):
        for channels in (32, 256, 1024):
            features = torch.randn(2, channels, 14, 14)
            for adapter in (StandardAdapter(channels, 98), DualKernelAdapter(channels)):
                torch.testing.assert_close(adapter(features), features, atol=1e-6, rtol=0)
        vector = torch.randn(3, 256)
        for neck in (ResidualNeck(256), MHCNeck(256)):
            torch.testing.assert_close(neck(vector), vector, atol=1e-6, rtol=0)
        count = lambda model: sum(p.numel() for p in model.parameters())
        self.assertEqual(count(DualKernelAdapter(256)), 50_512)
        self.assertEqual(count(StandardAdapter(256, 98)), 50_530)
        self.assertLess(abs(count(StandardAdapter(256, 98)) / count(DualKernelAdapter(256)) - 1), .001)
        self.assertEqual(count(ResidualNeck(256)), 134_400)
        self.assertEqual(count(MHCNeck(256)), 232_812)

    def test_sinkhorn_float32_sums_and_gradients_under_autocast(self):
        logits = torch.randn(7, 4, 4, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            matrix = sinkhorn_knopp(logits)
            router = MHCNeck(32).blocks[0]
            maps = router.maps(torch.randn(2, 4, 32))
        self.assertEqual(matrix.dtype, torch.float32)
        self.assertTrue(all(mapping.dtype == torch.float32 for mapping in maps))
        torch.testing.assert_close(matrix.sum(-1), torch.ones(7, 4), atol=1e-5, rtol=0)
        torch.testing.assert_close(matrix.sum(-2), torch.ones(7, 4), atol=1e-5, rtol=0)
        (matrix * torch.randn_like(matrix)).sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum(), 0)

    def test_all_variants_preserve_initial_baseline_and_component_initialization(self):
        config = RunConfig(widths=(8, 16, 24, 32, 32))
        image = torch.randn(2, 3, 32, 32)
        torch.manual_seed(42)
        baseline = build_model(config).eval()
        with torch.no_grad():
            expected = baseline(image)
        for adapter, neck in [(None, None), ('standard', None), ('dka', None),
                              (None, 'residual'), (None, 'mhc'), ('dka', 'residual'), ('dka', 'mhc')]:
            torch.manual_seed(42)
            model = build_model(replace(config, adapter=adapter, neck=neck)).eval()
            with torch.no_grad():
                torch.testing.assert_close(model(image), expected, atol=1e-6, rtol=0)
            components = {key: value.clone() for key, value in model.state_dict().items()
                          if key.startswith(('adapter.', 'neck.'))}
            model.reset_parameters()
            self.assertTrue(all(torch.equal(model.state_dict()[key], value) for key, value in components.items()))

    def test_backward_reaches_depthwise_and_router_after_zero_outputs_update(self):
        model = build_model(RunConfig(widths=(8, 16, 24, 32, 32), adapter='dka', neck='mhc',
                                      large_kernel=7, neck_width=8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        images = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 2, (4, 5)).float()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(images), labels)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            optimizer.step()
        self.assertGreater(model.adapter.large.weight.grad.abs().sum(), 0)
        self.assertGreater(model.neck.blocks[0].router_projection.weight.grad.abs().sum(), 0)

    def test_train_run_builds_variant_and_saves_reloadable_configuration(self):
        config = RunConfig(name='cpu_check', widths=(4, 8), adapter='dka', neck='mhc',
                           large_kernel=3, small_kernel=1, neck_width=4,
                           batch_size=4, max_epochs=1, patience=1, augmentation='none', track_train_auc=True)
        frame = pd.DataFrame({target: [0, 1, 0, 1] for target in TARGETS})
        frame['image_id'] = ['a', 'b', 'c', 'd']
        frame['analysis_group_id'] = frame.image_id
        frame['source_dataset'] = 'synthetic'
        split = SplitData(frame, torch.randint(0, 256, (4, 3, 16, 16), dtype=torch.uint8))
        with tempfile.TemporaryDirectory() as directory:
            metrics = train_run(config, 42, {name: split for name in ('train', 'validation', 'test')},
                                torch.device('cpu'), Path(directory), log=lambda _: None)
            self.assertEqual(metrics['run_config']['adapter'], 'dka')
            self.assertEqual(metrics['run_config']['neck'], 'mhc')
            self.assertEqual(metrics['parameters'], sum(p.numel() for p in build_model(config).parameters()))
            self.assertEqual(metrics['epochs_trained'], 1)
            self.assertTrue(all((Path(directory) / name).is_file()
                                for name in ('metrics.json', 'history.csv', 'test_predictions.csv')))

    def test_loaded_base_weights_give_identical_outputs_with_every_addon(self):
        config = RunConfig(widths=(8, 16, 24, 32, 32))
        image = torch.randn(2, 3, 32, 32)
        base = build_model(config).eval()
        with torch.no_grad():
            expected = base(image)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best_model.pt'
            torch.save(base.state_dict(), path)
            for adapter, neck in [(None, None), ('dka', None), (None, 'mhc'), ('dka', 'mhc')]:
                model = build_model(replace(config, adapter=adapter, neck=neck))
                load_base_weights(model, path)
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(image), expected, atol=1e-6, rtol=0)
            # Weights from a model with an add-on cannot pass as a plain tuned CNN.
            with_addon = Path(directory) / 'with_addon.pt'
            torch.save(build_model(replace(config, adapter='dka')).state_dict(), with_addon)
            with self.assertRaises(ValueError):
                load_base_weights(build_model(config), with_addon)

    def test_addon_parameters_keep_full_rate_and_cnn_is_scaled(self):
        model = build_model(RunConfig(widths=(8, 16, 24, 32, 32), adapter='dka', neck='mhc'))
        groups = parameter_groups(model, 1e-4, 1e-3, backbone_lr_scale=0.1)
        addon = {id(p) for name, p in model.named_parameters() if name.startswith(('adapter.', 'neck.'))}
        for group in groups:
            is_addon = {id(p) in addon for p in group['params']}
            self.assertEqual(len(is_addon), 1)
            self.assertAlmostEqual(group['lr'], 1e-3 if is_addon.pop() else 1e-4)
        self.assertEqual(sum(len(group['params']) for group in groups), len(list(model.parameters())))

    def test_finetune_scores_loaded_model_as_epoch_zero_and_can_keep_it(self):
        frame = pd.DataFrame({target: [0, 1, 0, 1] for target in TARGETS})
        frame['image_id'] = ['a', 'b', 'c', 'd']
        frame['analysis_group_id'] = frame.image_id
        frame['source_dataset'] = 'synthetic'
        split = SplitData(frame, torch.randint(0, 256, (4, 3, 16, 16), dtype=torch.uint8))
        data = {name: split for name in ('train', 'validation', 'test')}
        # No BatchNorm: its running statistics would still change at a zero learning rate.
        base = RunConfig(name='base', widths=(4, 8), batch_norm=False, batch_size=4, max_epochs=1,
                         augmentation='none', track_train_auc=True, save_weights=True)
        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory) / 'base'
            base_metrics = train_run(base, 42, data, torch.device('cpu'), base_dir, log=lambda _: None)
            self.assertTrue((base_dir / 'best_model.pt').is_file())
            finetune = replace(base, name='finetune', adapter='dka', large_kernel=3, small_kernel=1,
                               save_weights=False, init_weights=str(base_dir / 'best_model.pt'),
                               backbone_lr_scale=0.1, learning_rate=0.0)
            metrics = train_run(finetune, 42, data, torch.device('cpu'), Path(directory) / 'ft', log=lambda _: None)
            history = pd.read_csv(Path(directory) / 'ft' / 'history.csv')
            self.assertEqual(history['epoch'].tolist(), [0, 1])
            # With a zero learning rate nothing can beat the loaded model, so epoch 0 is kept.
            self.assertEqual(metrics['best_epoch'], 0)
            self.assertAlmostEqual(metrics['test_macro_auc'], base_metrics['test_macro_auc'], places=6)

    def test_mismatched_base_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best_model.pt'
            torch.save(build_model(RunConfig(widths=(8, 16, 24, 32, 32))).state_dict(), path)
            with self.assertRaises(RuntimeError):
                load_base_weights(build_model(RunConfig(widths=(8, 16, 24, 32, 64))), path)

    def test_invalid_components_fail_before_training(self):
        for fields in ({'adapter': 'unknown'}, {'neck': 'unknown'}, {'adapter': 'dka', 'widths': (32,)},
                       {'adapter': 'dka', 'large_kernel': 4}, {'neck': 'mhc', 'neck_width': 0}):
            with self.assertRaises(ValueError):
                build_model(RunConfig(**fields))


if __name__ == '__main__':
    unittest.main()
