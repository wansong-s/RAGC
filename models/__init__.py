from .checkpoints import CLASSIFICATION_FILES, DENSE_INIT_FILE, download_checkpoint, load_state_file
from .ragc import MODEL_SPECS, RAGC, RAGCOperator


MODEL_VARIANTS = tuple(MODEL_SPECS)


def create_model(name, pretrained=False, checkpoint=None, **kwargs):
    """Build a classifier; load a release or local state dict on request."""
    if name not in MODEL_SPECS:
        raise ValueError(f"select a model from {MODEL_VARIANTS}")
    if pretrained and checkpoint is not None:
        raise ValueError("specify pretrained=True or a local checkpoint")
    model = RAGC(name, **kwargs)
    if pretrained:
        filename = DENSE_INIT_FILE if kwargs.get("dense_init") else CLASSIFICATION_FILES[name]
        checkpoint = download_checkpoint(filename)
    if checkpoint is not None:
        model.load_state_dict(load_state_file(checkpoint), strict=True)
    return model
