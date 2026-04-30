# High-Performance CUDA Programming Portfolio

A collection of CUDA-accelerated applications demonstrating advanced GPU memory hierarchy optimizations, thread-level parallelism, and performance profiling.

## Overview

This repository contains implementations of parallel algorithms optimized for NVIDIA GPUs. The primary engineering focus is on maximizing computational throughput and minimizing memory latency by strategically utilizing the CUDA memory hierarchy and execution model.

Key optimizations implemented across these projects include:
- **Shared memory tiling** to mitigate global memory bandwidth bottlenecks.
- **Thread coarsening** to increase compute-to-memory-access ratios.
- **Constant memory caching** for read-only kernel parameters.
- **Cooperative thread arrays** to handle boundary conditions (halo regions) in multidimensional convolutions.
- **Bank conflict resolution** and memory coalescing.

## Projects

### 1. Matrix Operations: Tiling and Thread Coarsening
Developed a series of General Matrix Multiplication (GEMM) kernels to iteratively resolve memory bottlenecks.
- **Naive Implementation**: Served as the baseline, strictly bound by global memory throughput.
- **Tiled Implementation**: Implemented 2D shared memory tiles. By cooperatively loading blocks of data into fast on-chip memory, global memory transactions were significantly reduced.
- **Thread Coarsening**: Further optimized by assigning multiple output elements to a single thread, reducing the number of instructions and increasing data reuse in registers.

### 2. Image Convolutions: Halo Caching and Constant Memory
Implemented 2D convolution filters to process large image grids.
- **Filter Broadcasting**: Moved the convolution mask into Constant Memory, exploiting the constant cache broadcast mechanism for simultaneous thread access.
- **Shared Memory Halo Caching**: Minimized shared memory overhead by keeping halo (boundary) cells in the L2 cache, allowing for larger block sizes and higher Streaming Multiprocessor (SM) occupancy.

### 3. Tree-Based Reductions
Implemented highly parallel reduction algorithms.
- **Sum Reduction Kernel**: Replaced $O(N)$ sequential CPU addition with an $O(N/P + \log N)$ parallel tree reduction using shared memory. Addressed thread divergence and synchronized memory accesses across block boundaries.

## Performance Analysis: Matrix Multiplication (1024x1024)

Continuous profiling using **NVIDIA Nsight Compute** drove the optimization process. The following data illustrates the latency reduction achieved by moving from a purely global memory-bound state to an optimized shared memory architecture.

| Kernel Architecture | Execution Time | Speedup | Primary Bottleneck Mitigated |
| :--- | :---: | :---: | :--- |
| **Naive Global Memory** | 7.54 ms | 1.00x | None (Baseline) |
| **Shared Memory Tiling** | 6.00 ms | 1.25x | Redundant global memory loads |
| **Thread Coarsened Tiling**| 5.80 ms | 1.30x | Memory I/O instruction queue stalls |

```text
Execution Latency (Lower is Better)
Naive            ██████████████████████████████████████████ 7.54 ms
Tiled            █████████████████████████████████ 6.00 ms
Coarsened        ████████████████████████████████ 5.80 ms
```

## Technical Environment

- **Languages:** C, C++, CUDA C++
- **Build System:** CMake, Make
- **Profiling Tools:** NVIDIA Nsight Compute (ncu), Visual Profiler

## Build Instructions

Each directory operates as an independent CMake project.

```bash
mkdir build && cd build
cmake ..
make
```

To run correctness tests against golden CPU implementations:
```bash
bash run_tests.sh
```
