# SPDX-License-Identifier: Apache-2.0
# UPerNet and ADE20K settings follow the authors' UniRepLKNet-based configuration.

custom_imports = dict(imports=["segmentation.backbone", "segmentation.workflow"], allow_failed_imports=False)
dims = [80, 160, 320, 640]
norm_cfg = dict(type="SyncBN", requires_grad=True)
model = dict(
    type="EncoderDecoder",
    backbone=dict(type="RAGCTinyBackbone", drop_path_rate=.2, pretrained=None),
    decode_head=dict(
        type="UPerHead", in_channels=dims, in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6), channels=512, dropout_ratio=.1, num_classes=150,
        norm_cfg=norm_cfg, align_corners=False,
        loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
    ),
    auxiliary_head=dict(
        type="FCNHead", in_channels=dims[2], in_index=2, channels=256, num_convs=1,
        concat_input=False, dropout_ratio=.1, num_classes=150, norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=.4),
    ),
    train_cfg=dict(),
    test_cfg=dict(mode="whole"),
)

dataset_type = "ADE20KDataset"
data_root = "data/ADEChallengeData2016"
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=True),
    dict(type="Resize", img_scale=(2048, 512), ratio_range=(.5, 2.)),
    dict(type="RandomCrop", crop_size=crop_size, cat_max_ratio=.75),
    dict(type="RandomFlip", prob=.5),
    dict(type="PhotoMetricDistortion"),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="Pad", size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type="DefaultFormatBundle"),
    dict(type="Collect", keys=["img", "gt_semantic_seg"]),
]
test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="MultiScaleFlipAug", img_scale=(2048, 512), flip=False,
        transforms=[
            dict(type="Resize", keep_ratio=True),
            dict(type="ResizeToMultiple", size_divisor=32),
            dict(type="RandomFlip"),
            dict(type="Normalize", **img_norm_cfg),
            dict(type="ImageToTensor", keys=["img"]),
            dict(type="Collect", keys=["img"]),
        ],
    ),
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(type=dataset_type, data_root=data_root, img_dir="images/training",
               ann_dir="annotations/training", pipeline=train_pipeline),
    val=dict(type=dataset_type, data_root=data_root, img_dir="images/validation",
             ann_dir="annotations/validation", pipeline=test_pipeline),
    test=dict(type=dataset_type, data_root=data_root, img_dir="images/validation",
              ann_dir="annotations/validation", pipeline=test_pipeline, test_mode=True),
)

optimizer = dict(type="AdamW", lr=.0001, betas=(.9, .999), weight_decay=.05,
                 constructor="RAGCAdamWConstructor", paramwise_cfg=dict(decay_rate=1.0))
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy="poly", warmup="linear", warmup_iters=1500, warmup_ratio=1e-6,
                 power=1.0, min_lr=0., by_epoch=False)
runner = dict(type="IterBasedRunner", max_iters=160000)
checkpoint_config = dict(by_epoch=False, interval=4000, max_keep_ckpts=20)
evaluation = dict(interval=4000, metric="mIoU", save_best="mIoU", pre_eval=True)
log_config = dict(interval=50, hooks=[dict(type="TextLoggerHook", by_epoch=False)])
dist_params = dict(backend="nccl")
log_level = "INFO"
load_from = None
resume_from = None
workflow = [("train", 1)]
cudnn_benchmark = True
