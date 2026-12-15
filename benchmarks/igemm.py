"""Check the optional RepLKNet iGEMM extension before timing."""

from functools import lru_cache


class IGEMMUnavailableError(RuntimeError):
    """The accelerated depthwise conv cannot run the requested configuration."""


@lru_cache(maxsize=None)
def igemm_available():
    try:
        from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def require_igemm(precision, execution):
    if not igemm_available():
        raise IGEMMUnavailableError(
            "depthwise_conv2d_implicit_gemm is missing or cannot be imported. "
            "See the iGEMM build in benchmarks/README.md."
        )
    if precision not in ("fp32", "tf32", "fp16"):
        raise IGEMMUnavailableError(f"iGEMM supports FP32 and FP16 inputs. Requested {precision}.")
    if execution == "graph":
        import _depthwise_conv2d_implicit_gemm_C as extension

        if not getattr(extension, "ragc_stream_correct_forward", False):
            raise IGEMMUnavailableError(
                "CUDA Graph needs the iGEMM forward patch in benchmarks/igemm_forward_graph.patch. "
                f"The loaded extension is {extension.__file__}."
            )
