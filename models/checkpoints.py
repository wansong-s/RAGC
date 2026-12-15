from collections.abc import Mapping
import hashlib
import inspect
from pathlib import Path

import torch


HF_REPO = "wansong-s/RAGC"
CLASSIFICATION_FILES = {
    "ragc_p": "ragc_p_in1k_224.pth",
    "ragc_n": "ragc_n_in1k_224.pth",
    "ragc_t": "ragc_t_in1k_224.pth",
    "ragc_s": "ragc_s_in1k_224.pth",
}
SEGMENTATION_FILE = "upernet_ragc_t_ade20k.pth"
DETECTION_FILE = "casc_mask_rcnn_ragc_t_coco.pth"
DENSE_INIT_FILE = "ragc_t_in1k_224_dense.pth"
HF_REVISION = "f64c51cdeea37a2795910a586e1c2f827fbcdb77"
# SHA-256 of the published LFS objects. Verify the bytes before torch.load.
RELEASE_SHA256 = {
    "casc_mask_rcnn_ragc_t_coco.pth": "b8cb03c5e2d855f25f2da58666db7921a7223c65408124653cb663f48f31ba8c",
    "ragc_n_in1k_224.pth": "c60b9f3cb63491086b1c08388e12fb37d12c6e17b2e2d42142c19c0f28bd941a",
    "ragc_p_in1k_224.pth": "0e56eee4d5086aa5a4f981d33e508be97d897aff03dd127892117eb98238dbae",
    "ragc_s_in1k_224.pth": "88b1c21712789be2e9e8c192465d9839c45addd2101eb79296be0bf45b94b25e",
    "ragc_t_in1k_224.pth": "0d8f1853ca7bb3cd6d6b25e63aa61092823466c51a3f9934759b63e6a2b7f1e1",
    "ragc_t_in1k_224_dense.pth": "34db9973fe32f260f5457501feb1af91398e4eef4c7ed138f40abc261c1216eb",
    "upernet_ragc_t_ade20k.pth": "1f3a3c2f462a94fc149fb3040eea7c6c362ad27e1e8fce44b6ddfcbd51a95afc",
}
DATASET_META_KEYS = {"CLASSES", "PALETTE", "classes", "palette", "dataset_meta", "metainfo",
                     "class_names", "num_classes"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_checkpoint(filename):
    from huggingface_hub import hf_hub_download

    expected = RELEASE_SHA256[filename]
    path = hf_hub_download(repo_id=HF_REPO, filename=filename, revision=HF_REVISION)
    if sha256(path) != expected:
        raise RuntimeError(f"SHA-256 mismatch for {filename}. Check the cached download before retrying.")
    return path


def _is_tensor_state(value):
    return (
        isinstance(value, Mapping) and bool(value)
        and all(isinstance(key, str) and torch.is_tensor(tensor) for key, tensor in value.items())
    )


def read_torch_checkpoint(path, trust_source=False):
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = not trust_source
    return torch.load(path, **options)


def load_checkpoint_file(path, state_key=None, trust_source=False):
    checkpoint = read_torch_checkpoint(path, trust_source=trust_source)

    if state_key is not None:
        if not isinstance(checkpoint, Mapping) or state_key not in checkpoint:
            raise ValueError(f"checkpoint has no {state_key!r} entry")
        state = checkpoint[state_key]
    elif _is_tensor_state(checkpoint):
        state = checkpoint
    else:
        candidates = [key for key in ("model", "model_ema", "state_dict")
                      if isinstance(checkpoint, Mapping) and _is_tensor_state(checkpoint.get(key))]
        if len(candidates) != 1:
            raise ValueError(f"found state entries {candidates}; supply the entry used for evaluation")
        state = checkpoint[candidates[0]]

    if not _is_tensor_state(state):
        raise ValueError("the selected checkpoint entry must be a state dict of tensors")
    result = dict(state)
    while all(key.startswith("module.") for key in result):
        result = {key[len("module."):]: tensor for key, tensor in result.items()}
    meta = {}
    if isinstance(checkpoint, Mapping) and not _is_tensor_state(checkpoint):
        source_meta = checkpoint.get("meta")
        meta = {key: checkpoint[key] for key in DATASET_META_KEYS if key in checkpoint}
        if isinstance(source_meta, Mapping):
            meta.update({key: source_meta[key] for key in DATASET_META_KEYS if key in source_meta})
    return result, meta


def load_state_file(path, state_key=None, trust_source=False):
    state, _ = load_checkpoint_file(path, state_key, trust_source)
    return state
