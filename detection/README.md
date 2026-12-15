# RAGC-T for COCO

This configuration uses MMDetection 2.28.2 with Cascade Mask R-CNN, an FPN, and three cascade stages. Training follows the UniRepLKNet COCO 3× configuration with the three-tap RAGC-T backbone. Table 3 of the paper reports 51.9 box AP and 45.1 mask AP.

The public [casc_mask_rcnn_ragc_t_coco.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/casc_mask_rcnn_ragc_t_coco.pth) checkpoint includes the **Tiny** backbone and the FPN, RPN, box and mask heads. Only the Tiny checkpoint is released for this task.

Use the [shared installation](../README.md#installation) and run all commands from the repository root. For evaluation, `--pretrained` loads the full model. For fine-tuning, it selects the three-tap Tiny ImageNet initializer.

## COCO data and evaluation

The COCO root contains `val2017/` and `annotations/instances_val2017.json`. Training also uses `train2017/` and `annotations/instances_train2017.json`.

```bash
python -m detection.eval --data-root /path/to/coco --pretrained
```

The command evaluates both `bbox` and `segm`. To use a local file, replace `--pretrained` with `--checkpoint weights/casc_mask_rcnn_ragc_t_coco.pth`.

## Fine-tuning

The original recipe uses eight GPUs with two images per GPU for 36 epochs. Start from [ragc_t_in1k_224_dense.pth](https://huggingface.co/wansong-s/RAGC/resolve/main/ragc_t_in1k_224_dense.pth), the ImageNet classifier with a three-tap Stage 4 local table.

```bash
torchrun --nproc_per_node=8 -m detection.train \
  --data-root /path/to/coco --work-dir work_dirs/ragc_t_coco \
  --pretrained
```

Use `--backbone-checkpoint /path/to/ragc_t_in1k_224_dense.pth` for a local initialization. To continue an MMDetection training run with its optimizer state, use `--resume /path/to/epoch_N.pth`.
