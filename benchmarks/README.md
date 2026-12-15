# Inference benchmarks

Run from the repository root after the [shared installation](../README.md#installation). It includes Fused Triton, the native and FP32 cuFFT backends, and the classification, segmentation and detection dependencies. Only the optional [iGEMM DW13 baseline](#igemm-dw13-installation) needs an extra build.

## Quick start

```bash
bash run.sh plan
bash run.sh operators --dry-run
CUDA_VISIBLE_DEVICES=0 bash run.sh check --task classification
CUDA_VISIBLE_DEVICES=0 bash run.sh all
```

The launcher uses one visible GPU by default. Use `--execution eager`, `graph` or `both` to choose the execution mode. For graph replay, keep the input shape, layout, dtype and storage fixed. Each new shape needs a separate warm-up and capture. The capture and replay check run outside timing.

| Input refresh | Eager | CUDA Graph |
| --- | --- | --- |
| `none` | Use the resident input | Read the same fixed buffer |
| `graph` | Use the resident input | Copy the input once per replay |
| `both` | Copy the input once per call | Copy the input once per replay |

The copies are device-to-device. The shell launcher and random-weight model benchmark default to `none`. The Python operator and pretrained model benchmarks default to `graph`. Compare rows with the same `input_copy` and scope to isolate replay overhead. Graph memory measurements include the resident capture buffers.

| Entry point | Operator coverage |
| --- | --- |
| `benchmark_ragc.py` | RAGC C1/C2/C3, Fused Triton, native DW13, iGEMM DW13, cascaded grouped 1D, and both cuFFT variants |
| `benchmark_cascaded_1d.py` | Cascaded grouped 1D, with default kernel lengths of 13, 31, 51, and 101 |
| `optional_ops.py` | Dense C3 compared with Fused Triton and exact zero-padded cuFFT on individual operators |
| `check_cuda_operators.py` | Full-tensor Eager and Graph checks on two inputs per operator, with a nonzero exit code on failure |
| `benchmark_end_to_end.py` | Random initialization, complete classifiers and dense prediction models with controlled DW substitutions |
| `benchmark_model_inference.py` | C1, C2, C3 and Fused on a loaded ImageNet, ADE20K or COCO checkpoint |

## Random-init model comparisons

For a single GPU with PyTorch, torchvision, timm and Triton installed, the following command runs the same grid as `bash run.sh all`. Omit `--run` for a preview or replace it with `--check-only` to verify the outputs.

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m benchmarks.benchmark_end_to_end --run --task all \
  --methods c3 fused dw13 dw5 --batch-sizes 1 --precisions fp16 \
  --execution both --input-refresh none --tune
```

For each case, all methods share a single randomly initialized network and synthetic input. Only RAGC operators change. Original 3×3 blocks, task heads and block shortcuts retain their weights. Specify `--methods c3 fused --dw-kernels 5 13 55` to include a 55×55 depthwise baseline. C3 and Fused prepare their fixed-shape weight caches before timing. Use `--task classification --model ragc_p` to change the classifier. The dense tasks use the released Tiny backbone with three local taps in the last stage.

| Task | Default measured output | Execution |
| --- | --- | --- |
| classification | 224×224 input to 1,000 class logits | Eager or CUDA Graph |
| segmentation | 512×512 input to full-size UPerNet labels, optionally `--seg-output logits` | Eager or CUDA Graph |
| detection, full | 800×1,344 input to final boxes and pasted instance masks, including dynamic proposals, box refinement and NMS | Eager or hybrid |
| detection, fixed-roi | Same detector, fixed coordinates, RPN outputs and three stages of box and mask tensors, without proposal selection, refinement, NMS or pasting | Eager or CUDA Graph |

In full detection a Graph request captures the backbone, FPN and RPN tensors. Dynamic processing runs eagerly and remains timed. These rows are labeled `hybrid`. Use `--detector-scope fixed-roi` to compare two modes with identical proposal counts. The full detector defaults to `--score-thr 0` to exercise the mask head even with random weights. Use `0.05` for the original COCO threshold and inspect `detections_per_image`.

The default native inference heads mirror the configuration with PyTorch and torchvision. Use `--backend openmmlab` in the same environment for the original model builders. Keep the backend and measured scope fixed when comparing results. Neither variant measures accuracy.

Results appear in `output/end_to_end/<timestamp>/fps.csv` and `config.json`. The measured interval covers the synchronized forward on resident tensors, excluding setup, preprocessing, warm-up, compilation and capture. The default excludes extra input copies in both modes. Compare rows with identical `input_copy`. FPS is batch size divided by median batch latency in seconds. Set `--reverse` to check order effects. For a CPU check use `bash run.sh check --device cpu --task detection --image-size 64 96 --bbox-rois 12 --mask-rois 4`.

## Operator timing

The shortcut `bash run.sh operators` times Fused with 256 channels at 56×56, batches 1 and 128, and 1, 2, 4 or 8 channels per group. It writes per-batch CSVs and `benchmark_all.csv` under `output/operators/<run>/`. The `schedule` column identifies the selected kernel configuration. To sweep four resolutions and four batches in Eager, use the following command.

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh operators --execution eager \
  --feature-sizes 7x7 14x14 28x28 56x56 --batch-sizes 1 8 32 128
```

`benchmark_ragc` defaults to C1/C2/C3, DW13, iGEMM, and cascaded 1D. Use `--methods all` for the full suite or select methods from `c1 c2 c3 dw13 igemm serial1d fused fft_native fft_fp32`. The `--ragc-k` values select channels per group for C1/C2/C3, Fused and both FFT operators. `--serial1d-k` sets the grouping for cascaded 1D. Both CSV sweeps accept `--batch-sizes`, `--feature-sizes`, `--channels` and `--precisions`. The `--methods all` examples include the optional iGEMM extension. To run the other eight methods without it, use `--methods c1 c2 c3 dw13 serial1d fused fft_native fft_fp32`.

```bash
python -m benchmarks.benchmark_ragc --dry-run --methods all --execution both \
  --num-gpus 1 --batch-sizes 1 --feature-sizes 56x56 --channels 256 \
  --precisions fp16 --ragc-k 1 --dwconv-large 13 --serial1d-k 1

CUDA_VISIBLE_DEVICES=0 python -u -m benchmarks.benchmark_ragc \
  --run --methods all --execution both --num-gpus 1 \
  --batch-sizes 1 --feature-sizes 56x56 --channels 256 --precisions fp16 \
  --ragc-k 1 --dwconv-large 13 --serial1d-k 1 \
  --warmup 3 --benchmark-iters 5 --num-runs 1 --mem-profile-iters 5 \
  --output-dir benchmark_results_all

CUDA_VISIBLE_DEVICES=0 python -m benchmarks.benchmark_cascaded_1d \
  --run --execution both --num-gpus 1 --batch-sizes 1 --feature-sizes 56x56 \
  --channels 256 --precisions fp16 --serial1d-k 1 --serial1d-kernels 13 31 51 101 \
  --warmup 3 --benchmark-iters 5 --num-runs 1 --mem-profile-iters 5
```

The first sweep plans 18 rows, one Eager and one Graph row for each of the nine methods. Each measured CSV row includes latency, throughput, peak memory, execution mode and status. The sweeps use CUDA-event timing. To collect separate CSVs, run once with `--execution eager` and once with `--execution graph`, using a distinct `--output-dir` for each. `--num-gpus 1` keeps the comparison on the same GPU. Check `status` and `error` in the CSV for missing dependencies, unsupported shapes or precisions, memory limits and replay failures. `--warmup 3 --benchmark-iters 5 --num-runs 1` is a quick check. The defaults collect longer samples. A worker failure, a missing result, an error row or a run with no successful measurements produces a nonzero exit code. Optional unavailable methods and memory skips remain labeled in the CSV.

## Correctness checks

For a Fused-only check, use the first command on an NVIDIA GPU. The second command runs on CPU with a compatible Triton interpreter.

```bash
CUDA_VISIBLE_DEVICES=0 RAGC_FUSED_TUNE=1 python -m benchmarks.check_cuda_operators \
  --methods fused --feature-sizes 7x7 14x14 28x28 56x56 --groups 1 2 4 8 --precisions fp16
TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_fused.py -v
```

For the full CUDA suite including iGEMM, build [the patched extension](#igemm-dw13-installation) first. The default set covers FP32 and FP16, a 56 × 56 feature map and all four cascaded 1D kernel lengths. Every check verifies Eager and Graph on the full output for two inputs. RAGC alternatives use matched C3 parameters. iGEMM uses the same weights and bias as the native depthwise reference.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.check_cuda_operators
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.check_cuda_operators \
  --feature-sizes 56x56 14x28 --groups 1 4 --precisions fp16
```

Use `--methods` on the check to select a subset, or `--dry-run` to list the planned checks without a GPU.

## iGEMM DW13 installation

The optional iGEMM baseline uses the CUTLASS extension linked from UniRepLKNet. Graph timing requires the forward patch below. Both precision variants launch on PyTorch's current CUDA stream and acquire their scratch space from PyTorch. The binding reports whether the installed extension contains the patch. iGEMM accepts FP32 and FP16 inputs. A TF32 sweep still passes float32 inputs to its FP32 kernel. [UniRepLKNet iGEMM installation](https://github.com/AILab-CVC/UniRepLKNet#use-an-efficient-large-kernel-convolution-with-pytorch)

Use the same PyTorch environment for the build and the benchmark. The example uses an A800, a local CUDA 11.7 toolkit with `nvcc`, and a compatible GCC. Set `CUDA_HOME` to your toolkit directory and `TORCH_CUDA_ARCH_LIST` to your GPU architecture (8.0 for A800, 8.6 for A10G).

```bash
python -m pip install ninja
(
  set -e
  RAGC_ROOT="$(pwd)"
  RAGC_CUTLASS_DIR="$(mktemp -d)"
  curl -fL https://raw.githubusercontent.com/DingXiaoH/RepLKNet-pytorch/b76808ac2c763eaed6af9d286c6163c9345b4d5f/cutlass.zip \
    -o "$RAGC_CUTLASS_DIR/cutlass.zip"
  cd "$RAGC_CUTLASS_DIR"
  echo '6a90092230bb5f986612ba6952f38eba4d314ea3ceebfe3cdd0304dd43480c99  cutlass.zip' | sha256sum -c -
  unzip -q cutlass.zip
  cd cutlass/examples/19_large_depthwise_conv2d_torch_extension
  patch -p1 < "$RAGC_ROOT/benchmarks/igemm_forward_graph.patch"
  CUDA_HOME=/usr/local/cuda-11.7 TORCH_CUDA_ARCH_LIST=8.0 \
    python -m pip install --no-build-isolation --no-deps --force-reinstall .
)
python -c 'import torch; import _depthwise_conv2d_implicit_gemm_C as e; print(e.__file__); assert e.ragc_stream_correct_forward'
```

## Fused Triton quick check

The [Fused Triton backend](_cuda/fused_triton.py) builds Toeplitz tiles from compact taps. Eligible maps with k=1, 2, 4 or 8 can run both axial products in one kernel. Other shapes use two kernels with either an NCHW intermediate or a packed intermediate. Triton is included in the [shared installation](../README.md#installation) and JIT-compiles the kernels on first use.

First check the grid, then use a small case to compile and validate Fused against C3. Eager executes the operator directly. With `--execution graph`, each timed replay includes one device-to-device input copy by default. The commands time one operator on a synthetic feature map. The classifier, UPerNet, and Cascade Mask R-CNN measurements in Appendix H.4–H.5 use full-network timing drivers.

```bash
python -m benchmarks.optional_ops --dry-run --methods fused \
  --sizes 56 --group-sizes 1 --batches 1 --precisions fp16

CUDA_VISIBLE_DEVICES=0 python -m benchmarks.optional_ops --methods fused \
  --sizes 56 --group-sizes 1 --batches 1 --precisions fp16 --execution both \
  --warmup 3 --iterations 5 --repeats 1
```

## Fused kernel selection

Both modes use [one dispatcher](_cuda/fused_triton.py). The shell launcher enables `--tune`. To use the static selection rules, call `benchmark_ragc` or `benchmark_end_to_end` directly without `--tune` and leave `RAGC_FUSED_TUNE` unset. For the model API or the optional operator runner, set `RAGC_FUSED_TUNE=1` before starting Python to enable tuning.

| Schedule prefix | Operation |
| --- | --- |
| `both` | One program handles both axes of a single-channel plane. |
| `grouped` | One program handles both axes of an output strip for a group. The paired variant handles two samples together. |
| `axial` | Two kernels use a packed intermediate. Width and height can use different tile shapes. |
| `planes` | Two kernels each operate on complete NCHW channel planes. |
| `tiled` | Two kernels split NCHW output planes into tiles and reduce over the group and axis. |

Tuning checks each candidate against the first valid plan, then times the complete operation. Eager measures direct calls. Graph measures replays. When the two fastest candidates are within 12%, the tuner remeasures them in reverse order. Decisions are cached in the process by device, shape, dtype, group size, precision settings, bias, path and execution mode. The tuning cost is excluded from reported FPS.

Leave `RAGC_FUSED_PATH=auto` for regular use. To isolate a kernel family, choose `single`, `two` (packed axial), `planes` or `tiled`. An unsupported forced shape raises an error. Set `RAGC_FAST_LAUNCH=0` to use the regular Triton launcher. For custom graph capture with tuning, wrap both warm-up and capture in `benchmarks.execution.graph_warmup()` or use `benchmarks.execution.MeasuredOp`.

## Optional cuFFT comparison

Appendix H.3 and Table S40 compare cached dense C3 with exact zero-padded grouped cuFFT. The default optional grid uses Eager dispatch and the feature sizes, group sizes, batches, and precisions of Table S40. The group size `k` is the number of channels per group. [`fft_native`](_cuda/fft_native.py) uses cuFFT Xt in the input precision. [`fft_fp32`](_cuda/fft_fp32.py) performs the transform in FP32 and stores each axis's output in the original dtype. Both backends use Triton kernels for layout and spectral operations. The runner checks a sample against dense C3 before timing each backend.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.optional_ops --methods fft_native fft_fp32
```

Add `--execution both` for separately labeled Eager and Graph timings of dense C3 and each requested cuFFT backend. Capture and replay require the installed cuFFT and its plans to support Graph at the chosen shape and precision.

## Pretrained model benchmark

Run from the repository root. The benchmark loads one checkpoint for all methods and reuses the same NCHW batch. The default batch is seeded synthetic data. `--image PATH` resizes and normalizes a local RGB image, then repeats it for the selected batch size. Model loading, image preparation, numerical checks, warm-up, Graph capture and host-to-device input transfer are outside the timed forward. Each sample measures batch wall time and synchronizes CUDA before stopping the timer. The median is reported in ms/batch and images/s. The weight-cache column counts tap and dense weight payloads. C1's reusable coordinates and indices are geometry, so its weight-cache column is zero.

| Task | Default input | Timed output | Output check against C1 |
| --- | --- | --- | --- |
| ImageNet-1K | 224 × 224 | Classifier logits | Classifier logits |
| ADE20K | 512 × 512 | UPerNet segmentation logits at input size | Segmentation logits |
| COCO, fixed RoIs | 800 × 1,344 | RPN tensors and the three Cascade box and mask stages | RPN, box and mask tensors |
| COCO, full Eager | 800 × 1,344 | Cascade Mask R-CNN boxes and masks, including RPN, NMS and mask pasting | FPN features before proposal selection |

The CUDA runs select all four methods by default. FP32 is the default with TF32 disabled. `--precision fp16` uses CUDA autocast and MMDetection's FP32 decoding and NMS where those steps run. For detection, `--execution both` or `graph` selects `--detector-scope fixed-roi`. Both modes use the same fixed proposal coordinates and precomputed FPN routing. The default workload uses 1,000 box RoIs and 100 mask RoIs per image, adjustable with `--bbox-rois` and `--mask-rois`. `--execution eager --detector-scope full` measures the complete inference pipeline, including proposal selection, NMS and mask pasting, and records the final detection count.

The model CSV identifies the execution mode, detector scope and RoI counts. `--dry-run` lists all method and execution pairs without loading weights. Appendix H.4 reports its own fixed-proposal experiment and deployment-time fusions.

All three commands use the [same environment](../README.md#installation). The segmentation and detection benchmarks download the public Tiny checkpoints including their trained task heads.

```bash
python -m benchmarks.benchmark_model_inference --task classification --model ragc_t \
  --pretrained --device cuda:0 --precision fp16 --execution both --output results/ragc_t_imagenet.csv

python -m benchmarks.benchmark_model_inference --task segmentation \
  --pretrained --device cuda:0 --precision fp16 --execution both --output results/ragc_t_ade20k.csv

python -m benchmarks.benchmark_model_inference --task detection \
  --pretrained --device cuda:0 --precision fp16 --execution both --output results/ragc_t_coco.csv
```

Use `--checkpoint PATH` to load a local file. Select `ragc_p`, `ragc_n`, `ragc_t` or `ragc_s` with `--model` for classification. `--image-size H W` and `--batch-size B` control the input. `--methods C1 C2 C3 Fused` gives the requested method order. `--device cpu` benchmarks C1–C3 in FP32 and uses ordinary evaluation BatchNorm for CPU when a dense model uses SyncBatchNorm.
