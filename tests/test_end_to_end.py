"""No weights or datasets needed. Run with python -m unittest discover -s tests."""
import contextlib
import io
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn

from benchmarks import benchmark_end_to_end as e2e
from benchmarks.model_variants import build_network, make_workload, sites, substitute
from benchmarks.native_dense import _decode
from models import create_model
from models.dense import RAGCTinyDenseBackbone
from models.ragc import RAGCOperator


class NativeModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(117)

    def test_plan_and_detection_labels(self):
        args = e2e.parse_args(["--task", "all", "--methods", "fused", "--dw-kernels", "13", "5", "55"])
        self.assertEqual(args.methods, ["fused", "dw13", "dw5", "dw55"])
        self.assertEqual([(t, h, w) for t, p, b, h, w, scopes in e2e.cases(args)],
                         [("classification", 224, 224), ("segmentation", 512, 512), ("detection", 800, 1344)])
        for scope, mode, expected, covered in [
            ("full", "eager", "eager", "none"), ("full", "graph", "hybrid", "backbone_fpn_rpn"),
            ("fixed-roi", "graph", "graph", "whole_forward")
        ]:
            r = e2e.make_row(args, "detection", "fp16", 1, 64, 96, scope, "dw5", mode)
            self.assertEqual((r["execution"], r["graph_coverage"]), (expected, covered))
            self.assertEqual((r["ragc_sites"], r["unchanged_3x3"]), (15, 12))
            self.assertFalse(r["input_copy"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            e2e.parse_args(["--dw-kernels", "4"])

    @torch.no_grad()
    def test_only_global_sites_change_and_restore_after_failure(self):
        bb = RAGCTinyDenseBackbone().eval()
        original = list(bb.modules())
        params = [(p.data_ptr(), p._version) for p in bb.parameters()]
        target = sites(bb)
        self.assertEqual([sum(i == s for i, _, _ in target) for s in range(4)], [2, 2, 9, 2])
        self.assertEqual(target[-1][2].dwconv.relative_position_bias_table_h2.shape[0], 3)
        local = [b for stage in bb.stages for b in stage if not b.use_global]
        self.assertEqual(len(local), 12)
        old = [b.dwconv for b in local]
        x = torch.randn(2, 3, 64, 96)
        for k in [5, 13, 55]:
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                with substitute(bb, f"dw{k}", x, "fp32", "eager"):
                    self.assertEqual([b.dwconv for b in local], old)
                    for _, _, block in target:
                        dw = block.dwconv
                        self.assertFalse(block.use_global)
                        self.assertIsInstance(dw, nn.Conv2d)
                        self.assertEqual(dw.groups, dw.in_channels)
                        self.assertEqual(dw.kernel_size, (k, k))
                        self.assertEqual(dw.padding, (k//2, k//2))
                        self.assertIsNone(dw.bias)
                    raise RuntimeError("simulated")
            self.assertEqual(list(bb.modules()), original)
            self.assertEqual([(p.data_ptr(), p._version) for p in bb.parameters()], params)
            self.assertTrue(all(isinstance(b.dwconv, RAGCOperator) for _, _, b in target))

    @torch.no_grad()
    def test_fixed_c3_and_seeded_dw(self):
        model = create_model("ragc_t").eval().set_inference_method("C3")
        x = torch.randn(2, 3, 65, 99)
        ref = model(x)
        for method in ("c3", "c1", "c2"):
            with substitute(model, method, x, "fp32", "eager"):
                torch.testing.assert_close(model(x), ref, atol=1e-5, rtol=1e-4)
        def weights(k):
            with substitute(model, k, x, "fp32", "eager", seed=7) as desc:
                return desc[0][-1].weight.clone()
        expected = weights("dw13")
        weights("dw5")
        torch.testing.assert_close(weights("dw13"), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_native_heads_and_postprocessing(self):
        x = torch.randn(2, 3, 64, 96)
        for task in ("segmentation", "detection"):
            args = e2e.parse_args(["--device", "cpu", "--task", task, "--bbox-rois", "8",
                                    "--mask-rois", "3", "--image-size", "64", "96"])
            with patch("models.download_checkpoint", side_effect=AssertionError("unexpected download")):
                m = build_network(args, task)
            e2e.replace_sync_batch_norm_for_cpu(m)
            m.eval()
            scopes = ["labels"] if task == "segmentation" else ["fixed-roi", "full"]
            shared = m.classifier if task == "segmentation" else m.roi_head
            ids = [p.data_ptr() for p in shared.parameters()]
            for method in ["c3", "dw5", "dw13"]:
                with substitute(m.backbone, method, x, "fp32", "eager"):
                    for scope in scopes:
                        prefix, end, _ = make_workload(m, x, task, scope, args)
                        y = prefix(x)
                        if end:
                            y = end(y)
                        r = e2e.make_row(args, task, "fp32", 2, 64, 96, scope, method, "eager")
                        e2e._validate_output(r, y)
                        if scope == "full":
                            self.assertEqual(r["detections_per_image"], "3|3")
                            self.assertEqual(y[1][3].dtype, torch.bool)
                    self.assertEqual([p.data_ptr() for p in shared.parameters()], ids)
            if task == "detection":
                m.score_thr = 1.
                self.assertEqual(m(x)[0][-1].shape, (0, 64, 96))
            del m, shared

    def test_cpu_fp32_cli_check(self):
        args = e2e.parse_args(["--check-only", "--device", "cpu", "--task", "classification",
                              "--model", "ragc_p", "--methods", "c3", "--image-size", "32", "32"])
        rows = []

        def accept(row, exc=None):
            if exc:
                raise exc
            rows.append((row["status"], row["precision"]))

        e2e._case(args, next(e2e.cases(args)), torch.device("cpu"), accept)
        self.assertEqual(rows, [("checked", "fp32")])

    def test_box_decode(self):
        b = torch.tensor([[5., 10., 45., 70.]])
        torch.testing.assert_close(_decode(b, torch.zeros_like(b), (80, 80)), b)
        torch.testing.assert_close(_decode(b, torch.tensor([[1., 0., 0., 0.]]), (80, 80), .1),
                                   torch.tensor([[9., 10., 49., 70.]]))

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                         "requires NVIDIA GPU")
    def test_complete_fused_runs_on_cuda(self):
        # Exercise model captures and dynamic detector completion, with fresh inputs.
        args = e2e.parse_args(["--check-only", "--task", "detection", "--methods", "fused",
                                "--image-size", "64", "96", "--bbox-rois", "12", "--mask-rois", "4"])
        rows = []
        def accept(row, exc=None):
            if exc:
                raise exc
            rows.append(row)
        e2e._case(args, next(e2e.cases(args)), torch.device("cuda:0"), accept)
        self.assertEqual([row["execution"] for row in rows], ["eager", "graph", "eager", "hybrid"])


if __name__ == "__main__":
    unittest.main()
