"""Sweep grouped 1xK and Kx1 convolution pairs using the shared operator runner."""

from dataclasses import dataclass, field
from typing import List, Tuple

if __package__:
    from . import benchmark_ragc as bench
else:
    import benchmark_ragc as bench


S1D_KERNELS = list(bench.S1D_KERNELS)
Serial1DDWConv = bench.Serial1DDWConv
RAGCDecompC3 = bench.RAGCDecompC3
generate_tasks = bench.generate_tasks
generate_tasks_for_feature_size = bench.generate_tasks_for_feature_size
_init_module_on_device = bench._init_module_on_device
run_benchmark = bench.run_benchmark
run_dry_run = bench.run_dry_run


@dataclass
class BenchmarkConfig(bench.BenchmarkConfig):
    methods: Tuple[str, ...] = ("serial1d",)
    batch_sizes: List[int] = field(default_factory=lambda: [1, 128])
    serial1d_kernel_sizes: List[int] = field(default_factory=lambda: list(S1D_KERNELS))
    output_dir: str = "benchmark_results_cascaded_1d"


def main(argv=None):
    bench.main(argv, serial_only=True)


if __name__ == "__main__":
    main()
