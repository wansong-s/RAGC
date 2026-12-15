# RAGC-T for ADE20K

The release uses RAGC-T with the MMSegmentation UPerNet and FCN auxiliary head. The config implements training with 512 × 512 crops and an ADE20K validation resize with a 512-pixel short side and 2,048-pixel long-side limit.

The public [upernet_ragc_t_ade20k.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/upernet_ragc_t_ade20k.pth) checkpoint includes the **Tiny** backbone and the UPerNet and FCN heads. Only the Tiny checkpoint is released for this task.

Use the [shared installation](../README.md#installation) and run all commands from the repository root. For evaluation, `--pretrained` loads the full model. For fine-tuning, it selects the three-tap Tiny ImageNet initializer.

## Evaluation

Place ADE20K in `ADEChallengeData2016/` with `images/validation` and `annotations/validation`. The training split uses the corresponding `training` directories.

```bash
python -m segmentation.eval --data-root /path/to/ADEChallengeData2016 --pretrained
python -m segmentation.eval --data-root /path/to/ADEChallengeData2016 --pretrained --multi-scale
```

For local evaluation, pass `--checkpoint weights/upernet_ragc_t_ade20k.pth`. The multi-scale setting uses six resize ratios with horizontal flips.

## Fine-tuning

The training configuration uses the three-tap Tiny ImageNet initialization from the dense prediction recipe. Stage 4 local tensors in the original dense checkpoint have shape `[3, 5120]`. The command downloads the initializer automatically.

```bash
torchrun --nproc_per_node=8 -m segmentation.train \
  --data-root /path/to/ADEChallengeData2016 --work-dir work_dirs/ragc_t_ade20k \
  --pretrained
```

For a local initializer, replace `--pretrained` with `--backbone-checkpoint /path/to/ragc_t_in1k_224_dense.pth`. The training command also accepts `--resume /path/to/iter_XXXXXX.pth` for an MMSegmentation runner checkpoint. To train a three-tap ImageNet initialization from scratch, add `--dense_init` to the Tiny classification training command.
