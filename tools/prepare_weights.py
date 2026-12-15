"""Validate an original checkpoint and export its weights and dataset metadata."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from models import create_model
from models.checkpoints import (
    CLASSIFICATION_FILES, DENSE_INIT_FILE, DETECTION_FILE, SEGMENTATION_FILE, load_checkpoint_file, sha256,
)


DENSE_KEY = "ragc_t_dense"
SEGMENTATION_KEY = "upernet_ragc_t"
DETECTION_KEY = "casc_mask_rcnn_ragc_t"
FILENAMES = {
    **CLASSIFICATION_FILES,
    DENSE_KEY: DENSE_INIT_FILE,
    SEGMENTATION_KEY: SEGMENTATION_FILE,
    DETECTION_KEY: DETECTION_FILE,
}


def build_target(name):
    if name == DETECTION_KEY:
        from detection.workflow import make_detector

        return make_detector()
    if name == SEGMENTATION_KEY:
        from segmentation.workflow import make_segmentor

        return make_segmentor()
    if name == DENSE_KEY:
        return create_model("ragc_t", dense_init=True)
    return create_model(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FILENAMES, required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--state-key", help="entry used in the paper's evaluation (e.g. model_ema or state_dict)")
    parser.add_argument("--trust-source", action="store_true",
                        help="allow legacy pickled metadata in a training file you control")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", type=Path)
    action.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    model = build_target(args.model)
    state, meta = load_checkpoint_file(args.source, args.state_key, trust_source=args.trust_source)
    # A strict shape/key check also rejects a rep3 checkpoint submitted as rep5 or vice versa.
    model.load_state_dict(state, strict=True)
    print(f"{args.model}: validated {len(state)} tensors")
    if args.check_only:
        print(f"{sha256(args.source)}  {args.source}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / FILENAMES[args.model]
    if output.exists():
        parser.error(f"{output} already exists")
    # Link the complete file to its final name atomically, without overwriting.
    payload = state
    if args.model in (SEGMENTATION_KEY, DETECTION_KEY):
        payload = {"state_dict": state, "meta": meta}
    with TemporaryDirectory(dir=args.output_dir) as staging:
        temp = Path(staging) / output.name
        torch.save(payload, temp)
        os.link(temp, output)
    print(f"{sha256(output)}  {output}")


if __name__ == "__main__":
    main()
