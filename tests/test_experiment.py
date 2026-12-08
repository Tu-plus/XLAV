"""CPU integration checks; no dataset or pretrained-weight downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import experiment as ex
import models_cnn
import models_vit
from reporting import export_report, summarize
from visualize_cam import export_gradcam, gradcam


torch.set_num_threads(2)


class ModelTests(unittest.TestCase):
    def test_resnet_cbam_forward_backward(self):
        for cbam, classes in ((False, 10), (True, 100)):
            with self.subTest(cbam=cbam):
                model = models_cnn.build_model(classes, cbam)
                modules = [m for m in model.modules() if isinstance(m, models_cnn.CBAM)]
                self.assertEqual(len(modules), 8 if cbam else 0)
                logits = model(torch.randn(2, 3, 32, 32))
                self.assertEqual(logits.shape, (2, classes))
                logits.square().mean().backward()
                for block in modules:
                    for parameter in block.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertEqual(model.conv1.stride, (1, 1))
                self.assertIsInstance(model.maxpool, nn.Identity)

    def test_vit_shapes_and_backward(self):
        for classes in (10, 100):
            model = models_vit.build_model(classes)
            self.assertEqual(model.patch_embed.num_patches, 64)
            logits = model(torch.randn(2, 3, 32, 32))
            self.assertEqual(logits.shape, (2, classes))
            logits.square().mean().backward()
            self.assertTrue(torch.isfinite(model.patch_embed.proj.weight.grad).all())

    def test_vit_attention_rollout_and_cleanup(self):
        from visualize_rollout import attention_rollout
        model = models_vit.build_model(10)
        original = [block.attn.fused_attn for block in model.blocks]
        heat, logits = attention_rollout(model, torch.randn(2, 3, 32, 32))
        self.assertEqual(heat.shape, (2, 32, 32))
        self.assertEqual(logits.shape, (2, 10))
        self.assertTrue(torch.isfinite(heat).all())
        self.assertTrue(((heat >= 0) & (heat <= 1)).all())
        self.assertEqual(original, [block.attn.fused_attn for block in model.blocks])
        self.assertTrue(model.training)
        self.assertTrue(all(not block.attn.attn_drop._forward_hooks for block in model.blocks))

    def test_pretrained_architecture_and_provenance(self):
        model = models_vit.build_pretrained_architecture(100).eval()
        with torch.no_grad():
            self.assertEqual(model(torch.randn(1, 3, 224, 224)).shape, (1, 100))
        with patch.object(models_vit.timm, "create_model") as create:
            models_vit.build_model(10, pretrained=True)
            create.assert_called_once_with(models_vit.PRETRAINED_MODEL, pretrained=True, num_classes=10)

    def test_gradcam_is_finite_and_removes_hook(self):
        model = models_cnn.build_model(10, cbam=True)
        x = torch.randn(2, 3, 32, 32)
        cam, logits, targets = gradcam(model, x)
        self.assertEqual(cam.shape, (2, 32, 32))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertTrue(((cam >= 0) & (cam <= 1)).all())
        self.assertEqual(targets.shape, (2,))
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(len(model.layer4[-1]._forward_hooks), 0)
        self.assertTrue(model.training)


class ProtocolTests(unittest.TestCase):
    def test_split_has_no_overlap_and_is_fixed(self):
        labels = np.repeat(np.arange(10), 20)
        train, val = ex.split_indices(labels, 0.1, 0)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(range(200)))
        self.assertEqual(np.bincount(labels[val]).tolist(), [2] * 10)
        sub, val2 = ex.split_indices(labels, 0.1, 0, subset=50)
        self.assertEqual(val, val2)
        self.assertEqual(sub, train[:50])
        with self.assertRaises(ValueError):
            ex.split_indices(labels, 0.1, 0, subset=181)

    def test_loaders_keep_validation_clean_and_resize_pretrained(self):
        from PIL import Image
        class FakeCIFAR:
            def __init__(self, root, train, download, transform):
                self.targets = list(range(10)) * (10 if train else 2)
                self.transform = transform
            def __len__(self):
                return len(self.targets)
            def __getitem__(self, index):
                image = np.full((32, 32, 3), index % 255, dtype=np.uint8)
                return self.transform(Image.fromarray(image)), self.targets[index]
        cfg = dict(ex.CFG, subset=30, batch=4, num_workers=0)
        with patch.object(ex.torchvision.datasets, "CIFAR10", FakeCIFAR):
            train, val, test, k = ex.get_loaders(cfg)
            self.assertEqual((len(train.dataset), len(val.dataset), len(test.dataset), k), (30, 10, 20, 10))
            self.assertFalse(set(train.dataset.indices) & set(val.dataset.indices))
            self.assertTrue(torch.equal(val.dataset[0][0], val.dataset[0][0]))
            self.assertEqual(next(iter(train))[0].shape, (4, 3, 32, 32))
            large, large_val, _, _ = ex.get_loaders(cfg, 224, [0.5] * 3, [0.5] * 3)
            self.assertEqual(train.dataset.indices, large.dataset.indices)
            self.assertEqual(next(iter(large))[0].shape, (4, 3, 224, 224))
            self.assertTrue(torch.equal(large_val.dataset[0][0], large_val.dataset[0][0]))

    def test_topk_and_empty_loader(self):
        logits = torch.tensor([[10., 9, 8, 7, 6, 5], [10., 9, 8, 7, 6, 5]])
        loader = DataLoader(TensorDataset(logits, torch.tensor([0, 5])), batch_size=2)
        with patch.object(ex, "device", "cpu"):
            self.assertEqual(ex.evaluate(nn.Identity(), loader), (50, 50))
            with self.assertRaises(ValueError):
                ex.evaluate(nn.Identity(), [])

    def test_train_checkpoint_csv_and_test_once(self):
        x = torch.randn(12, 3, 32, 32)
        loader = DataLoader(TensorDataset(x, torch.arange(12) % 10), batch_size=4)
        val_loader = DataLoader(TensorDataset(x[:4], torch.arange(4)), batch_size=4)
        test_loader = DataLoader(TensorDataset(x[:6], torch.arange(6)), batch_size=3)
        real_evaluate = ex.evaluate
        calls = []
        def controlled_eval(model, data, amp=False):
            result = real_evaluate(model, data, amp)
            calls.append(data)
            if data is val_loader:
                return (75.0 if calls.count(val_loader) == 1 else 25.0), result[1]
            return result
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(ex.CFG, epochs=2, subset=12, batch=4, num_workers=0, out_dir=directory)
            with patch.object(ex, "device", "cpu"), \
                 patch.object(ex, "get_loaders", return_value=(loader, val_loader, test_loader, 10)), \
                 patch.object(ex, "evaluate", side_effect=controlled_eval):
                result = ex.run_experiment(cfg, "tiny_cnn")
                restored, payload = ex.load_checkpoint(result["checkpoint"])
            self.assertEqual(calls, [val_loader, val_loader, test_loader])
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(payload["epoch"], 1)
            self.assertEqual(len(pd.read_csv(Path(directory) / "history.csv")), 2)
            self.assertEqual(len(pd.read_csv(Path(directory) / "runs.csv")), 1)
            self.assertTrue(torch.isfinite(restored(x)).all())
            self.assertGreater(result["gflops"], 0)
            self.assertGreater(result["latency_ms"], 0)
            table = export_report(directory)
            self.assertEqual(table.n_seeds.tolist(), [1])
            self.assertTrue((Path(directory) / "curve_top1_scratch.pdf").exists())
            self.assertTrue((Path(directory) / "acc_vs_flops_scratch.png").exists())
            import chapter4_artifacts as artifacts
            with patch.object(artifacts, "ROOT", Path(directory)), \
                 patch.object(artifacts, "OUT", Path(directory)), \
                 patch.object(artifacts, "FIGURES", Path(directory) / "chapter4" / "figures"), \
                 patch.object(artifacts, "confusion_figure"), \
                 patch.object(artifacts, "dataset_examples"):
                artifacts.main()
            state = json.loads((Path(directory) / "chapter4" / "result_state.json").read_text())
            self.assertFalse(state["complete"])
            self.assertIsNone(state["rows"][0]["top1_std"])
            latex = (Path(directory) / "chapter4" / "ket_qua_chinh.tex").read_text(encoding="utf-8")
            self.assertIn("tiny\\_cnn", latex)
            self.assertIn("\\begin{table}", latex)


    def test_checkpoint_gradcam_export(self):
        with tempfile.TemporaryDirectory() as directory:
            model = models_cnn.build_model(10, cbam=True)
            x = torch.randn(2, 3, 32, 32)
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            model(x).sum().backward()
            opt.step()
            cfg = dict(ex.CFG, num_workers=0)
            path = Path(directory) / "trained.pth"
            torch.save(dict(state_dict=model.state_dict(), model="resnet18_cbam", cfg=cfg, epoch=1), path)
            loader = DataLoader(TensorDataset(x, torch.tensor([0, 1])), batch_size=2)
            with patch.object(ex, "device", "cpu"), \
                 patch("visualize_cam.device", "cpu"), \
                 patch("visualize_cam.get_loaders", return_value=(loader, loader, loader, 10)):
                output = export_gradcam(path, Path(directory) / "cam.png", count=2)
            self.assertGreater(output.stat().st_size, 1000)

    def test_invalid_configs_and_csv_schema(self):
        for changed in (dict(dataset="bad"), dict(optimizer="bad"), dict(epochs=0),
                        dict(subset=-1), dict(val_fraction=1), dict(batch=0)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                ex.validate_cfg(dict(ex.CFG, **changed))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            ex.append_csv(path, [dict(a=1)])
            with self.assertRaises(ValueError):
                ex.append_csv(path, [dict(b=2)])

    def test_report_separates_protocols(self):
        base = dict(model="tiny_cnn", dataset="cifar10", pretrained=False, top5=90,
                    params_M=1, gflops=1, flops_unsupported="{}", sec_per_epoch=1,
                    latency_ms=1, epochs=1, subset=100, optimizer="sgd", lr=0.1,
                    batch=2, img_size=32, pretrain_source="none", gpu="cpu")
        frame = pd.DataFrame([dict(base, protocol_id="a", seed=0, top1=10),
                              dict(base, protocol_id="a", seed=1, top1=20),
                              dict(base, protocol_id="b", seed=0, top1=80)])
        table = summarize(frame).set_index("protocol_id")
        self.assertEqual(table.loc["a", "top1_mean"], 15)
        self.assertEqual(table.loc["a", "n_seeds"], 2)
        self.assertEqual(table.loc["b", "top1_mean"], 80)
        self.assertTrue(np.isnan(table.loc["b", "top1_std"]))

    def test_notebook_clean_and_valid(self):
        notebook = nbformat.read("khung_chung_thi_nghiem.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                self.assertEqual(cell.outputs, [])
                self.assertIsNone(cell.execution_count)
                source = "\n".join(line for line in cell.source.splitlines()
                                   if not line.startswith(("%", "!")))
                compile(source, "notebook_cell", "exec")


if __name__ == "__main__":
    unittest.main()
