"""TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_fused.py -v"""
import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch

from benchmarks._cuda.toeplitz_reference import dense_reference
from benchmarks.execution import graph_warmup


@unittest.skipUnless(find_spec("triton") is not None, "requires Triton")
class ScheduleChecks(unittest.TestCase):
    def test_grouped_and_tiled_candidates(self):
        from benchmarks._cuda.fused_triton import _plans

        for batch, prefix in [(1, "grouped-"), (128, "planes-")]:
            plans = _plans((batch, 256, 56, 56), 2, False, False, "auto", False)
            self.assertTrue(plans[0].name.startswith(prefix))
        plans = _plans((32, 256, 56, 56), 4, False, False, "auto", True)
        names = [plan.name for plan in plans]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(any(name.startswith("tiled-") for name in names))
        self.assertIn("axial-32x64x32-64x64x32", names)

    def test_modes_tune_once_and_reuse_independent_choices(self):
        from benchmarks._cuda import fused_triton as fused

        def pick(plans, args, graph, tf32):
            return lambda *inputs: "graph" if graph else "eager"

        fused._select.cache_clear()
        self.addCleanup(fused._select.cache_clear)
        x = torch.empty((1, 8, 14, 14), dtype=torch.float16)
        taps = torch.empty((16, 27), dtype=x.dtype)

        def run():
            return fused._launch(x, taps, taps, 2, None, False, tune=True)

        with patch.object(fused, "choose", side_effect=pick) as choose, patch.object(fused, "PATH", "auto"):
            self.assertEqual(run(), "eager")
            with graph_warmup():
                self.assertEqual(run(), "graph")
                self.assertEqual(run(), "graph")
            self.assertEqual(run(), "eager")
            self.assertEqual(choose.call_count, 2)


@unittest.skipUnless(find_spec("triton") is not None, "requires Triton")
class FusedChecks(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("TRITON_INTERPRET") == "1", "requires Triton interpreter")
    @torch.no_grad()
    def test_default_plans_with_and_without_bias(self):
        from benchmarks._cuda.fused_triton import _launch
        gen = torch.Generator().manual_seed(2026)
        for h, w, k in [(1, 1, 1), (7, 7, 1), (14, 16, 1), (28, 28, 1),
                        (56, 56, 1), (32, 55, 1), (7, 33, 1), (65, 70, 1),
                        (28, 28, 2), (56, 56, 2), (14, 14, 4), (7, 7, 8), (15, 23, 4), (56, 56, 4), (28, 28, 8)]:
            c = 2*k
            for dtype in [torch.float32, torch.float16]:
                x = torch.randn(2, c, h, w, generator=gen).to(dtype)
                th, tw = [(torch.randn(c*k, 2*n-1, generator=gen)*0.05).to(dtype)
                          for n in (h, w)]
                expected = dense_reference(x, th.T, tw.T, k, residual=False)
                for bias in (None, torch.randn(c, generator=gen).to(dtype)):
                    ref = expected if bias is None else expected + bias.view(1, -1, 1, 1)
                    with self.subTest(h=h, w=w, k=k, dtype=dtype, bias=bias is not None):
                        y = _launch(x, th, tw, k, bias, False, tune=False)
                        self.assertTrue(y.is_contiguous())
                        tol = 0.003 if dtype == torch.float16 else 2e-5
                        torch.testing.assert_close(y, ref, atol=tol, rtol=tol)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "requires Triton interpreter")
    @torch.no_grad()
    def test_grouped_strips_and_odd_batches(self):
        from benchmarks._cuda.fused_triton import _plans
        gen = torch.Generator().manual_seed(123)
        for b, h, w, k in [(3, 7, 7, 8), (1, 7, 8, 4), (1, 55, 46, 2),
                           (2, 14, 14, 4), (1, 28, 28, 2), (1, 28, 26, 4)]:
            c = 2*k
            for dtype in [torch.float32, torch.float16]:
                x = torch.randn(b, c, h, w, generator=gen).to(dtype)
                th, tw = [(torch.randn(c*k, 2*n-1, generator=gen)*0.03).to(dtype)
                          for n in (h, w)]
                expected = dense_reference(x, th.T, tw.T, k, residual=False)
                for plan in _plans(tuple(x.shape), k, False, False, 'single', True):
                    y = plan(x, th, tw, th)
                    tol = 0.003 if dtype == torch.float16 else 2e-5
                    torch.testing.assert_close(y, expected, atol=tol, rtol=tol)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "requires Triton interpreter")
    @torch.no_grad()
    def test_tiled_nchw_axis(self):
        from benchmarks._cuda.fused_triton import _plans
        gen = torch.Generator().manual_seed(34)
        for k, h, w in [(4, 56, 56), (8, 56, 56), (8, 25, 42), (1, 128, 128)]:
            for dtype in [torch.float16, torch.float32]:
                x = torch.randn(1, k, h, w, generator=gen).to(dtype)
                th, tw = [(torch.randn(k*k, 2*n-1, generator=gen)*.015).to(dtype) for n in (h, w)]
                bias = torch.randn(k, generator=gen).to(dtype)
                expected = dense_reference(x, th.T, tw.T, k, residual=False) + bias.view(1, -1, 1, 1)
                for p in _plans(x.shape, k, False, True, "tiled", True):
                    tol = .003 if dtype == torch.float16 else .00003
                    torch.testing.assert_close(p(x, th, tw, bias), expected, atol=tol, rtol=tol)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                         "requires real CUDA")
    @torch.inference_mode()
    def test_graph_and_changed_weights(self):
        from benchmarks._cuda.fused_triton import forward
        from benchmarks.execution import prepare_execution
        for b, h, w, k in [(1, 56, 56, 2), (3, 7, 7, 8), (1, 14, 14, 4)]:
            c = 2*k
            x = torch.randn((b,c,h,w), device="cuda", dtype=torch.float16)
            th, tw = [torch.randn((c*k, 2*n-1), device=x.device, dtype=x.dtype)*0.03
                      for n in (h, w)]
            bias = torch.randn(c, device=x.device, dtype=x.dtype)
            def op(value):
                return forward(value, th, tw, k, bias)
            for refresh in ("none", "graph", "both"):
                for mode in ("eager", "graph"):
                    run = prepare_execution(op, x, mode, refresh)
                    for _ in range(2):
                        x.normal_()
                        tw.neg_()
                        ref = dense_reference(x, th.T, tw.T, k, residual=False) + bias.view(1,-1,1,1)
                        torch.testing.assert_close(run(x), ref, rtol=0.01, atol=0.004)
