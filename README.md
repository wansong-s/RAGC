# RAGC

**Resolution-Adaptive Global Convolution via Coordinate-Generated Kernels**  
Wan Song, Yanbin Hao, Wei Zhou, Rui Wang, Jun Yu, Toru Kurihara, Jiajia Xu, Huaijuan Zang, Shu Zhan, and Chengtao Peng. AAAI 2027 (Poster). [arXiv (extended version)](https://arxiv.org/abs/2612.19907) · [OpenReview](https://openreview.net/forum?id=HmjYewi25z)

RAGC generates full-axis convolution weights from normalized relative coordinates and adds a learned local table. Width and height are mixed sequentially using grouped, residual batched matrix multiplication. The same classification checkpoint can be evaluated across input sizes.

The backbone scaffold and training recipes follow the official UniRepLKNet implementation by Ding et al. (CVPR 2024). [UniRepLKNet source](https://github.com/AILab-CVC/UniRepLKNet)

[Installation](#installation) · [Checkpoints](#model-zoo) · [Classification](#classification) · [ADE20K](segmentation/README.md) · [COCO](detection/README.md) · [Benchmarks](benchmarks/README.md)

## Installation

Use **one environment** for ImageNet classification, ADE20K segmentation, COCO detection and instance segmentation, and the Eager and CUDA Graph benchmarks. The [root requirements file](requirements.txt) includes Triton and both OpenMMLab frameworks.

Start on Linux x86-64 with an NVIDIA Ampere GPU (such as A800 or A10G), a compatible NVIDIA driver and a C compiler on `PATH`. Run the following commands from the repository root.

```bash
conda create -n ragc python=3.10 pip -y
conda activate ragc
python -m pip install -r requirements.txt
python -m pip check
python -m tools.check_env --cuda
```

The last command checks the installed versions, loads both downstream configs, runs NMS and RoIAlign, and compares Fused with C3 on the four Tiny stages in FP16. It tests Eager execution and CUDA Graph replay without downloading weights or datasets. On a machine without a GPU, omit `--cuda` to run the CPU checks only.

| Component | Version |
| --- | --- |
| PyTorch / torchvision | 1.13.1+cu117 / 0.14.1+cu117 |
| Triton / timm | 3.2.0 / 0.6.11 |
| MMCV-full / MMClassification | 1.7.1 / 0.25.0 |
| MMSegmentation / MMDetection | 0.30.0 / 2.28.2 |

This setup follows the [UniRepLKNet segmentation](https://github.com/AILab-CVC/UniRepLKNet/blob/main/segmentation/README.md#install) and [detection](https://github.com/AILab-CVC/UniRepLKNet/blob/main/detection/README.md#install) workflows. The [PyTorch CUDA 11.7 wheels](https://pytorch.org/get-started/previous-versions/#v1131) and [MMCV-full wheels](https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html) are selected together. PyTorch 1.13.1 uses the MMCV wheel from the `torch1.13.0` directory. Keep `mmcv-full` as the only MMCV package in this environment.

- Triton compiles Fused on first use. The optional [iGEMM DW13 baseline](benchmarks/README.md#igemm-dw13-installation) is the only comparison here that needs a separate extension build with `nvcc`.
- The pinned CUDA stack targets Ampere. It does not support Blackwell GPUs such as the RTX 5090. The environment in the paper describes the original experiments.
- If OpenCV reports a missing `libGL.so.1` or `libgthread-2.0.so.0`, install the corresponding system libraries (on Ubuntu 22.04, `libgl1` and `libglib2.0-0`).

## Model zoo

[Hugging Face](https://huggingface.co/wansong-s/RAGC/tree/main) hosts **seven public checkpoints**. ImageNet weights cover P, N, T and S. Both downstream releases use **RAGC-T (Tiny)** and include the task heads. The Tiny ImageNet initializer is a separate file.

`--pretrained` downloads the selected file from a pinned [revision](models/checkpoints.py) and verifies its SHA-256 before loading. To check all seven downloads and load each state dict strictly, run `python -m tools.check_env --weights` (about 1.2 GB on first use). For local files, use checkpoints from a trusted source.

### ImageNet-1K classification

These checkpoints were trained at 224 × 224. The Top-1 values come from Table 1 of the paper.

| Model | Parameters | Top-1 (%) | Checkpoint |
| --- | ---: | ---: | --- |
| RAGC-P | 10.7M | 80.4 | [ragc_p_in1k_224.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_p_in1k_224.pth) |
| RAGC-N | 18.3M | 81.8 | [ragc_n_in1k_224.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_n_in1k_224.pth) |
| RAGC-T | 31.6M | 83.4 | [ragc_t_in1k_224.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_t_in1k_224.pth) |
| RAGC-S | 56.4M | 84.0 | [ragc_s_in1k_224.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_s_in1k_224.pth) |

### Dense prediction (Tiny only)

| Task | Model or role | Paper metric | Config | Checkpoint |
| --- | --- | --- | --- | --- |
| ImageNet-1K pretraining | Tiny initializer for dense prediction | 83.2% Top-1 at 224 × 224 | `--model ragc_t --dense-init` | [ragc_t_in1k_224_dense.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_t_in1k_224_dense.pth) |
| ADE20K semantic segmentation | UPerNet, 512 × 512 crops, 160k iterations | 49.3 / 49.9 mIoU (SS / MS) | [UPerNet config](segmentation/configs/upernet_ragc_t_512_160k_ade20k.py) | [upernet_ragc_t_ade20k.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/upernet_ragc_t_ade20k.pth) |
| COCO detection and instance segmentation | Cascade Mask R-CNN + FPN, 3× schedule | 51.9 / 45.1 AP (box / mask) | [Cascade config](detection/configs/coco/casc_mask_rcnn_ragc_t_in1k_fpn_3x_coco.py) | [casc_mask_rcnn_ragc_t_coco.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/casc_mask_rcnn_ragc_t_coco.pth) |

Local parameters use the trained layout `[local_size, channels × group_size]`. Stages 1–3 use 13 taps. Stage 4 uses 5 taps for the classification models and 3 for the dense initializer and the two dense prediction models. For Tiny these Stage 4 tables have shapes `[5, 5120]` and `[3, 5120]`, respectively.
The dense initializer's classification score is from the Stage 4 three-tap row of Appendix Table S6.

To validate a local checkpoint before evaluation, run `python -m tools.prepare_weights --model ragc_t --source weights/ragc_t_in1k_224.pth --check-only`. If the training file contains several state dictionaries, specify the one to check with `--state-key`.

## Classification

### Evaluation

Place the validation images in ImageFolder format under `/path/to/imagenet/val/<class>/`. Pass a local checkpoint, or use `--pretrained` to download the corresponding classification weights.

```bash
python -m tools.eval_imagenet --model ragc_t --pretrained \
  --val-dir /path/to/imagenet/val --sizes 224
```

To check the Tiny initializer's ImageNet score, add `--dense-init` to this command. With `--pretrained`, it selects `ragc_t_in1k_224_dense.pth`.

### Cross-resolution evaluation

Reproduce Table 2 using the Tiny classification checkpoint trained at 224 × 224. The same evaluator runs on a single GPU or on eight GPUs.

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python -m tools.eval_imagenet --model ragc_t \
  --checkpoint weights/ragc_t_in1k_224.pth --val-dir /path/to/imagenet/val \
  --preset paper --batch-size 64

# Eight GPUs on one node
torchrun --nproc_per_node=8 -m tools.eval_imagenet --model ragc_t \
  --checkpoint weights/ragc_t_in1k_224.pth --val-dir /path/to/imagenet/val \
  --preset paper --batch-size 64
```

| Input side | 224 | 256 | 320 | 384 | 448 | 512 | 560 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAGC-T Top-1 (%) | 83.4 | 83.7 | 84.0 | 83.8 | 83.4 | 82.7 | 81.8 |

For square inputs up to 224, the evaluator resizes the short side to `int(side / 0.875)` with PIL bicubic and then center-crops. Larger squares are directly resized to the target. Rectangles apply the 224 threshold separately to height and width. All runs use ImageNet normalization and evaluation mode, with the same weights at every size.

`--preset original` selects the full grid of ten square and eight rectangular sizes. For the extra rectangles in Appendix H.2, use `--sizes 384x560 560x384`. The base batch of 64 becomes 32 when the longest side exceeds 384 and 16 when it exceeds 512. Each validation image contributes once. Distributed evaluation sums the numbers of correct predictions and samples across ranks. Floating-point differences across devices or kernels may affect predictions near ties.

### Training

Put ImageNet-1K in `train/<class>/` and `val/<class>/`. The example uses eight CUDA GPUs and an optimizer batch size of 4,096.

```bash
torchrun --nproc_per_node=8 main.py --model ragc_t --data_path /path/to/imagenet \
  --output_dir outputs/ragc_t --input_size 224 --batch_size 128 --update_freq 4 \
  --epochs 300 --warmup_epochs 5 --lr 0.004 --weight_decay 0.05 \
  --drop_path 0.2 --mixup 0.8 --cutmix 1.0 --model_ema true --model_ema_eval true \
  --dist_eval true --use_amp false
```

| Model | Drop path | Mixup | CutMix |
| --- | ---: | ---: | ---: |
| RAGC-P | 0.1 | 0.3 | 0.3 |
| RAGC-N | 0.1 | 0.5 | 0.5 |
| RAGC-T | 0.2 | 0.8 | 1.0 |
| RAGC-S | 0.4 | 0.8 | 1.0 |

### PyTorch API

```python
import torch
from models import create_model

model = create_model("ragc_t", pretrained=True).eval()
with torch.inference_mode():
    logits = model(torch.randn(1, 3, 224, 224))
```

C1 reuses geometry and supports training. With the model created before entering `torch.inference_mode()`, call `model.set_cache_level("C2")` to reuse taps or `model.set_cache_level("C3")` to reuse the dense Toeplitz matrices, including each axial residual.

On CUDA, call `model.eval().set_inference_method("Fused")` and run the forward pass under `torch.inference_mode()` to use the compact-tap Triton kernels. For UPerNet and Cascade Mask R-CNN, select the method on `model.backbone`. The ImageNet, ADE20K and COCO evaluation commands also accept `--method C1`, `C2`, `C3` or `Fused`.

## Downstream tasks

- [ADE20K semantic segmentation](segmentation/README.md) uses MMSegmentation and Tiny UPerNet.
- [COCO detection and instance segmentation](detection/README.md) uses MMDetection and Tiny Cascade Mask R-CNN.

For both tasks, `--pretrained` on the evaluation command loads the full trained model. On the training command it initializes the backbone with `ragc_t_in1k_224_dense.pth`. See the [checkpoint table](#dense-prediction-tiny-only) for the matching files.

## Inference benchmarks

In the [same environment](#installation), compare C3, Fused, DW13 and DW5 on one NVIDIA GPU. The commands below use synthetic inputs and random weights. They require no datasets or checkpoints.

```bash
bash run.sh plan
CUDA_VISIBLE_DEVICES=0 bash run.sh classification --batch-sizes 1 8 32 128
CUDA_VISIBLE_DEVICES=0 bash run.sh operators
```

- [End-to-end benchmarks](benchmarks/README.md#random-init-model-comparisons) support `classification`, `segmentation`, `detection` and `all`. The depthwise baselines replace only the 15 RAGC operators in RAGC-T and keep the 12 existing 3×3 blocks. Full detection uses a hybrid of graph replay and dynamic postprocessing.
- [Operator benchmarks](benchmarks/README.md#operator-timing) cover C1, C2, C3, Fused, native and accelerated depthwise convolution, cascaded 1D convolution and two cuFFT backends.
- [Pretrained model benchmarks](benchmarks/README.md#pretrained-model-benchmark) compare inference methods on the same checkpoint and input.

Both execution modes use the same Fused implementation. With tuning enabled, Eager and CUDA Graph select and cache schedules independently. The [launcher](run.sh) enables tuning and uses `--execution both --input-refresh none` on CUDA. Use `--execution eager` or `--execution graph` to run just one mode. See [input refresh](benchmarks/README.md#quick-start) to include device-to-device copies.

## Tests

```bash
python -m unittest discover -s tests -v
```

The [benchmark guide](benchmarks/README.md#correctness-checks) also covers the Triton interpreter and CUDA Graph checks.

## Citation

RAGC

```bibtex
@inproceedings{song2027ragc,
  title = {RAGC: Resolution-Adaptive Global Convolution via Coordinate-Generated Kernels},
  author = {Song, Wan and Hao, Yanbin and Zhou, Wei and Wang, Rui and Yu, Jun
            and Kurihara, Toru and Xu, Jiajia and Zang, Huaijuan and Zhan, Shu
            and Peng, Chengtao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  url = {https://openreview.net/forum?id=HmjYewi25z}
}
```

UniRepLKNet

```bibtex
@inproceedings{ding2024unireplknet,
  title = {UniRepLKNet: A Universal Perception Large-Kernel ConvNet for Audio Video Point Cloud Time-Series and Image Recognition},
  author = {Ding, Xiaohan and Zhang, Yiyuan and Ge, Yixiao and Zhao, Sijie
            and Song, Lin and Yue, Xiangyu and Shan, Ying},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages = {5513--5524},
  year = {2024}
}
```

The source includes the [Apache-2.0 license](LICENSE) and [upstream notices](NOTICE).
