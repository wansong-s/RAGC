import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmarks import benchmark_cascaded_1d, benchmark_ragc, igemm
from benchmarks.check_cuda_operators import cases
from benchmarks.execution import MeasuredOp, execution_modes
from benchmarks._cuda.compact_taps import compact_tables
from benchmarks._cuda.toeplitz_reference import dense_reference
from models import create_model
from models.checkpoints import load_checkpoint_file, load_state_file
from models.dense import RAGCTinyDenseBackbone
from models.ragc import RAGCOperator, axis_geometry
from tools.eval_imagenet import ORIGINAL_GRID, PAPER_SIZES, batch_for_size


def conv1d_width(x, taps, k):
    b, c, h, w = x.shape
    kernel = taps.reshape(c // k, k, k, 2 * w - 1)
    # Sec. 3.3, Eq. (5). PyTorch conv1d computes cross-correlation and
    # expects output channels first. Swap channel axes and reverse the taps
    # to match the j-i offset of the row-vector product.
    kernel = kernel.transpose(1, 2).reshape(c, k, 2 * w - 1).flip(-1)
    lines = x.permute(0, 2, 1, 3).reshape(b * h, c, w)
    convolved = lines + F.conv1d(lines, kernel, padding=w - 1, groups=c // k)
    return convolved.reshape(b, h, c, w).permute(0, 2, 1, 3)


class RAGCReleaseChecks(unittest.TestCase):
    def test_release_manifest_and_corrupt_download(self):
        from models.checkpoints import RELEASE_SHA256, download_checkpoint
        from tools.prepare_weights import FILENAMES

        self.assertEqual(len(FILENAMES), 7)
        self.assertEqual(set(FILENAMES.values()), set(RELEASE_SHA256))
        for digest in RELEASE_SHA256.values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / FILENAMES["ragc_t"]
            partial.write_bytes(b"partial download")
            with patch("huggingface_hub.hf_hub_download", return_value=str(partial)):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    download_checkpoint(partial.name)

    def test_step_warmup_overrides_zero_epochs(self):
        from utils import cosine_scheduler

        schedule = cosine_scheduler(0.1, 0.001, epochs=1, niter_per_ep=5,
                                    warmup_epochs=0, warmup_steps=2)
        self.assertEqual(len(schedule), 5)
        self.assertEqual(list(schedule[:2]), [0., 0.1])

    def test_cpu_half_reference_rounds_the_intermediate(self):
        x = torch.tensor([[[[0.7]]]], dtype=torch.float16)
        th = torch.tensor([[1.3]], dtype=x.dtype)
        tw = torch.tensor([[1.1]], dtype=x.dtype)
        for residual in (False, True):
            ref = x
            for table in (tw, th):
                ref = (ref.float() * table.float() + (ref if residual else 0)).half()
            actual = dense_reference(x, th, tw, 1, residual=residual)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_both_execution_modes_run_in_order(self):
        self.assertEqual(execution_modes("both"), ("eager", "graph"))
        self.assertEqual(execution_modes("eager"), ("eager",))
        self.assertEqual(execution_modes("graph"), ("graph",))

    def test_all_operator_families_share_the_same_paired_grid(self):
        bench = benchmark_ragc
        cfg = bench.BenchmarkConfig(channels=256, feature_sizes=[(56, 56)], precisions=["fp16"],
                                    ragc_k_values=[1], serial1d_k_values=[1], execution="both",
                                    methods=bench.OPERATOR_METHODS)
        names = {task[0] for task in bench.generate_tasks(cfg, batch_size=1)}
        self.assertEqual(names, {"RAGC-C1", "RAGC-C2", "RAGC-C3", "RAGC-Fused",
                                 "RAGC-FFT-Native", "RAGC-FFT-FP32", "DWConv2D-Std",
                                 "DWConv2D-Acc", "Serial1D-k1"})
        self.assertEqual(len(names) * len(execution_modes(cfg.execution)), 18)
        checks = list(cases(256, [(56, 56)], ["fp16"], [1], bench.OPERATOR_METHODS, [13, 31, 51, 101]))
        self.assertEqual({task[0] for task in checks}, names)
        self.assertEqual({task[1] for task in checks if task[0] == "Serial1D-k1"}, {13, 31, 51, 101})

    def test_cascaded_sweep_uses_only_requested_lengths_and_groups(self):
        for lengths in ([13, 31, 51, 101], [5, 17]):
            cfg = benchmark_cascaded_1d.BenchmarkConfig(
                channels=16, feature_sizes=[(7, 14)], precisions=["fp16"], serial1d_k_values=[1, 4],
                serial1d_kernel_sizes=lengths)
            self.assertEqual(benchmark_cascaded_1d.generate_tasks(cfg, batch_size=8), [
                (f"Serial1D-k{k}", length, 7, 14, 8, "fp16") for length in lengths for k in (1, 4)
            ])

    def test_igemm_requires_the_stream_patch_for_graph(self):
        extension = SimpleNamespace(__file__="/tmp/old_igemm.so")
        with patch.object(igemm, "igemm_available", return_value=True), \
                patch.dict("sys.modules", {"_depthwise_conv2d_implicit_gemm_C": extension}):
            igemm.require_igemm("fp16", "eager")
            with self.assertRaisesRegex(igemm.IGEMMUnavailableError, "igemm_forward_graph.patch"):
                igemm.require_igemm("fp16", "graph")
            extension.ragc_stream_correct_forward = True
            igemm.require_igemm("fp16", "graph")
            with self.assertRaisesRegex(igemm.IGEMMUnavailableError, "FP32 and FP16"):
                igemm.require_igemm("bf16", "graph")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph needs an NVIDIA GPU")
    def test_cuda_graph_reads_each_new_input(self):
        x = torch.arange(12, device="cuda", dtype=torch.float32).reshape(1, 3, 2, 2)

        def forward(value):
            return value * 3 + 1

        captured = MeasuredOp(forward, x)
        torch.testing.assert_close(captured(x), forward(x))
        torch.testing.assert_close(captured(x + 2), forward(x + 2))

    def test_fused_model_taps_expand_to_the_same_c3_matrices(self):
        op = RAGCOperator(8, 4, 14, 5).double()
        with self.assertRaises(RuntimeError):
            op.set_inference_method("Fused")
        op.eval()
        geometry = tuple(axis_geometry(size, op.cpb_mlp_h[0].weight.device, torch.float64)
                         for size in (5, 8))
        with torch.inference_mode():
            op.set_cache_level("C3")
            x = torch.randn(1, 8, 5, 8, dtype=torch.float64)
            expected = op._get_matrices(x, geometry)
            op.set_inference_method("Fused")
            self.assertFalse(op._cache)
            taps = op._inference_cache(x, lambda: op._fused_tables(geometry, 5, 8, x.dtype))
            self.assertEqual([tuple(table.shape) for table in taps], [(32, 9), (32, 15)])
            self.assertTrue(all(table.is_contiguous() for table in taps))
            # Appendix A.5. Expanding the folded taps must give exactly the C3
            # matrices, including the unit diagonal from Eq. (4).
            torch.testing.assert_close(op._matrices(taps, geometry, 5, 8), expected, rtol=0, atol=0)
        op.train()
        self.assertEqual(op.cache_level, "C1")
        self.assertFalse(op._cache)

    def test_grouped_rectangular_convolution_matches_all_cache_levels(self):
        op = RAGCOperator(8, 2, 7, 13).double().eval()
        x = torch.randn(2, 8, 5, 8, dtype=torch.float64)
        h = axis_geometry(5, x.device, x.dtype)
        w = axis_geometry(8, x.device, x.dtype)
        with torch.no_grad():
            for weight in (op.relative_position_bias_table_h2, op.relative_position_bias_table_w2):
                weight.normal_(std=.03)
            th, tw = op.tap_tables(5, 8, (h, w))
            # Proposition 1 and Appendix A.3. Apply the grouped 1D reference to
            # rows, then to columns, independently of the Toeplitz gather.
            expected = conv1d_width(x, tw, 2)
            expected = conv1d_width(expected.transpose(2, 3), th, 2).transpose(2, 3)
            for level in ("C1", "C2", "C3"):
                op.set_cache_level(level)
                torch.testing.assert_close(op(x), expected, atol=1e-11, rtol=1e-11)

            op.relative_position_bias_table_h2.add_(.05)
            updated = op(x)
            self.assertFalse(torch.allclose(updated, expected))
            for size in (6, 7, 8, 9, 10):
                op(torch.randn(1, 8, 5, size, dtype=x.dtype))
            self.assertEqual(len(op._cache), 4)

        op.train()
        with self.assertRaises(RuntimeError):
            op.set_cache_level("C3")
        op(x).square().mean().backward()
        self.assertTrue(torch.isfinite(op.cpb_mlp_h[0].weight.grad).all())

    def test_cached_taps_follow_autocast_precision(self):
        op = RAGCOperator(8, 2, 7, 13).eval()
        x = torch.randn(2, 8, 7, 11)
        for level in ("C2", "C3"):
            with self.subTest(level=level), torch.no_grad():
                op.set_cache_level(level)
                op(x)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    mixed = op(x)
                    self.assertEqual(len(op._cache), 2)
                    op.clear_cache()
                    torch.testing.assert_close(op(x), mixed, rtol=0, atol=0)

    def test_cache_with_parameters_created_in_inference_mode(self):
        with torch.inference_mode():
            op = RAGCOperator(8, 2, 7, 13).eval()
            x = torch.randn(2, 8, 7, 11)
            expected = op(x)
            for level in ("C2", "C3"):
                op.set_cache_level(level)
                torch.testing.assert_close(op(x), expected)

    def test_benchmark_local_taps_keep_center_on_short_axes(self):
        x = torch.randn(2, 8, 5, 11, dtype=torch.float64)
        for k, ref_size in benchmark_ragc.RAGC_K_TO_STAGE_R.items():
            with self.subTest(k=k), torch.no_grad():
                op = benchmark_ragc.RAGCDecompC3(8, k).double().eval()
                op.build_cache(5, 11, x.device, x.dtype)
                taps_h, taps_w = compact_tables(op, 5, 11, x.dtype)
                release_op = RAGCOperator(8, k, ref_size, 13).double().eval()
                state = op.state_dict()
                state["relative_position_bias_table_h2"] = state.pop("bias_h2")
                state["relative_position_bias_table_w2"] = state.pop("bias_w2")
                release_op.load_state_dict(state)
                expected = dense_reference(x, taps_h.T, taps_w.T, k, residual=False)
                torch.testing.assert_close(op(x), expected, rtol=1e-11, atol=1e-11)
                torch.testing.assert_close(release_op(x), expected, rtol=1e-11, atol=1e-11)

    def test_tiny_checkpoint_layouts(self):
        classification = create_model("ragc_t")
        dense_init = create_model("ragc_t", dense_init=True)
        key = "stages.3.0.dwconv.relative_position_bias_table_h2"
        self.assertEqual(tuple(classification.state_dict()[key].shape), (5, 5120))
        self.assertEqual(tuple(dense_init.state_dict()[key].shape), (3, 5120))
        self.assertEqual(tuple(RAGCTinyDenseBackbone().state_dict()[key].shape), (3, 5120))
        with self.assertRaises(RuntimeError):
            classification.load_state_dict(dense_init.state_dict(), strict=True)

    def test_checkpoint_entry_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "checkpoint.pth"
            torch.save({"model": {"module.weight": torch.ones(2)},
                        "model_ema": {"module.weight": torch.zeros(2)}}, file)
            with self.assertRaises(ValueError):
                load_state_file(file)
            torch.testing.assert_close(load_state_file(file, "model_ema")["weight"], torch.zeros(2))

    def test_downstream_metadata_and_state(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "checkpoint.pth"
            torch.save({"state_dict": {"module.weight": torch.ones(2)},
                        "meta": {"CLASSES": ("example",), "PALETTE": [(0, 0, 0)], "epoch": 36}}, file)
            state, meta = load_checkpoint_file(file)
        self.assertEqual(meta, {"CLASSES": ("example",), "PALETTE": [(0, 0, 0)]})
        torch.testing.assert_close(state["weight"], torch.ones(2))

    def test_paper_eval_grid_and_per_device_batch(self):
        self.assertEqual(PAPER_SIZES, [(s, s) for s in (224, 256, 320, 384, 448, 512, 560)])
        self.assertEqual(len(ORIGINAL_GRID), 18)
        self.assertEqual([batch_for_size(64, h, w) for h, w in PAPER_SIZES],
                         [64, 64, 64, 64, 32, 32, 16])


if __name__ == "__main__":
    unittest.main()
