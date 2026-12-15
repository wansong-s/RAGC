"""Check the shared RAGC installation without training data or a benchmark run."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import sys


def check_versions():
    from packaging.requirements import Requirement

    errors = []
    if sys.version_info[:2] != (3, 10) or (sys.platform, platform.machine()) != ("linux", "x86_64"):
        errors.append("The published wheels target Linux x86-64 and Python 3.10.")
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        req = Requirement(line)
        try:
            installed = version(req.name)
        except PackageNotFoundError:
            errors.append(f"Missing {req}")
            continue
        if installed not in req.specifier:
            errors.append(f"Expected {req}, found {installed}")
    for conflict in ("mmcv", "mmcv-lite"):
        try:
            version(conflict)
        except PackageNotFoundError:
            continue
        errors.append(f"{conflict} shares the mmcv namespace with mmcv-full. Use a clean environment.")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Python {platform.python_version()} | All pinned packages match requirements.txt")


def check_operators(cuda):
    import torch
    import torchvision
    import triton
    from mmcv.ops import get_compiling_cuda_version, nms, roi_align

    from benchmarks._cuda.cufft_xt import library
    from detection.workflow import load_config as detection_config
    from segmentation.workflow import load_config as segmentation_config

    compiled = get_compiling_cuda_version()
    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | Triton {triton.__version__}")
    print(f"CUDA builds: torch {torch.version.cuda}, MMCV {compiled} | cuFFT {library().version}")
    if compiled != torch.version.cuda:
        raise RuntimeError("MMCV and PyTorch CUDA builds differ. Reinstall from the root requirements.txt.")
    for cfg in (segmentation_config(), detection_config()):
        print(f"Loaded {cfg.model.type} with {cfg.model.backbone.type}")
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but no NVIDIA GPU is visible to PyTorch. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    device = torch.device("cuda:0" if cuda else "cpu")
    boxes = torch.tensor([[0., 0., 3., 3.], [0., 0., 3., 3.]], device=device)
    scores = torch.tensor([0.9, 0.5], device=device)
    if nms(boxes, scores, 0.5)[1].tolist() != [0] or torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("NMS check failed")
    features = torch.ones(1, 1, 4, 4, device=device)
    rois = torch.tensor([[0., 0., 0., 3., 3.]], device=device)
    pooled = roi_align(features, rois, (2, 2), 1.0, 2, "avg", True)
    torch.testing.assert_close(pooled, torch.ones(1, 1, 2, 2, device=device))
    print(f"NMS and RoIAlign passed on {device}")
    if cuda:
        from benchmarks.check_cuda_operators import check_case

        if os.getenv("TRITON_INTERPRET") == "1":
            raise SystemExit("Unset TRITON_INTERPRET for the CUDA check.")
        print(torch.cuda.get_device_name(device))
        for k, side in ((1, 56), (2, 28), (4, 14), (8, 7)):
            task = ("RAGC-Fused", k, side, side, 1, "fp16")
            check_case(task, 80 * k, device, f"Fused FP16 k={k} {side}x{side}")
    else:
        print("CPU checks only. Run with --cuda on an NVIDIA GPU for Fused and CUDA Graph.")


def check_weights():
    import torch
    from models.checkpoints import download_checkpoint, load_state_file
    from tools.prepare_weights import FILENAMES, build_target

    torch.set_num_threads(min(4, torch.get_num_threads()))
    for name, filename in FILENAMES.items():
        state = load_state_file(download_checkpoint(filename))
        model = build_target(name)
        model.load_state_dict(state, strict=True)
        print(f"PASS {filename} | SHA-256 verified | {len(state)} tensors", flush=True)
        del state, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="check CUDA operators, Fused and graph replay")
    parser.add_argument("--weights", action="store_true", help="download and validate all seven checkpoints (~1.2 GB)")
    args = parser.parse_args()
    check_versions()
    check_operators(args.cuda)
    if args.weights:
        check_weights()


if __name__ == "__main__":
    main()
