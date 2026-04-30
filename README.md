<div align="center">
  <img src="assets/banner.png" alt="High-Performance CUDA GPU Programming" width="100%" />
</div>

<br>

# High-Performance CUDA Programming Portfolio

**A comprehensive collection of GPU-accelerated algorithms, demonstrating advanced memory hierarchy optimizations and parallel computing techniques.**

## Overview

This repository showcases a structured progression in mastering CUDA and GPU parallel programming. It contains multiple hands-on implementations covering various domains—from basic vector operations and image processing algorithms to highly optimized matrix multiplications and custom reduction kernels.

The core focus of these projects is computational performance and memory efficiency. Through extensive profiling and iterative refinement, I have implemented critical techniques such as shared memory tiling, constant memory caching, thread coarsening, and loop unrolling to push hardware limits and mitigate global memory latency.

---

## Technical Skills Demonstrated

- **Languages & Frameworks:** C, C++, CUDA C/C++
- **Memory Optimization:** Shared Memory utilization, Constant Memory caching, L2 Cache spatial locality, Coalesced Global Memory Accesses.
- **Compute Optimization:** Thread Coarsening, Tiled computations, Halo region caching, Warp divergence minimization.
- **Profiling & Tooling:** NVIDIA Nsight Compute, Visual Profiler, Custom Performance Benchmarking.
- **Algorithm Design:** Multi-dimensional Grid Computations, Image Convolutions, High-throughput Matrix Operations, Tree-based Sum Reductions.

---

## Project Breakdown

### Lab 1: Multidimensional Grids & Data Processing
Focused on establishing multi-dimensional threading logic to process grid-like structures and images.
*   **Color to Grayscale Conversion:** Efficient processing of multi-channel pixels mapping 2D image coordinates to flattened 1D arrays.
*   **Image Blurring:** Handled neighboring pixel averages without shared memory to establish a baseline for memory-bound execution.
*   **Naive Matrix Multiplication:** Developed an initial benchmark for global memory-bound algorithms, establishing a baseline for future memory hierarchy optimizations.

### Lab 2: Tiling & Shared Memory Architecture
Implemented advanced Matrix Multiplication architectures utilizing on-chip memory to heavily alleviate the Global Memory bottlenecks observed in Lab 1.
*   **Tiled Matrix Multiplication:** Reduced redundant global memory reads by cooperatively loading data tiles into fast Shared Memory, significantly lowering the Global Memory throughput requirements.
*   **Coarsened Matrix Multiplication:** Reused Shared Memory tiles across multiple thread outputs using Thread Coarsening, decreasing instruction count and boosting overall cache efficiency.

### Lab 3: Convolutions & Image Processing
Explored 2D Convolutions with heavy emphasis on data reuse and cache optimizations.
*   **Constant Memory Filter:** Placed the read-only convolution filter inside Constant Memory to exploit hardware broadcasting capabilities.
*   **Tiled 2D Convolution:** Addressed input data redundancy by loading input tiles and boundary regions (halos) into shared memory cooperatively across the block.
*   **Halo Caching Convolution:** Optimized the shared memory footprint by explicitly relying on L2 cache spatial locality for halo regions, allowing higher multiprocessor occupancy by only loading the core tile into Shared Memory.

### Lab 4: Parallel GPU Reductions
Explored hierarchical and tree-based parallel algorithms.
*   **Sum Reduction Kernel:** Designed an optimized sum reduction of an arbitrary 1D list using shared memory tree reductions, effectively lowering $O(N)$ sequential operations down to $O(N/P + \log N)$ parallel steps.

---

## Performance Optimization Metrics

One of the highlights of this repository is the iterative optimization of Matrix Operations. By carefully managing the memory hierarchy (Global Memory vs. Shared Memory vs. Registers) and analyzing execution traces, significant latency reductions were achieved alongside higher Streaming Multiprocessor (SM) utilization.

### Matrix Multiplication Benchmark (1024x1024 Matrices)

| Implementation Strategy | Execution Time | Relative Speedup | Memory / Compute Bottleneck Addressed |
| :--- | :---: | :---: | :--- |
| **Naive Matrix Multiplication** | **7.54 ms** | 1.00x | Purely Global Memory Bound (~95% Throughput) |
| **Tiled Matrix Multiplication** | **6.00 ms** | 1.25x | Resolved redundant global memory loads via Shared Memory. |
| **Coarsened Matrix Multiplication** | **5.80 ms** | 1.30x | Lowered Memory I/O instruction traffic by computing multiple outputs per thread. |

```text
Execution Time Profiling (Lower is Better)

Naive MM        ██████████████████████████████████████████ 7.54ms
Tiled MM        █████████████████████████████████ 6.00ms
Coarsened MM    ████████████████████████████████ 5.80ms
```
*(Data captured utilizing NVIDIA Nsight Compute)*

---

## Build Instructions

Each sub-project uses `CMake` for build generation. Inside any of the lab directories, use the following commands to build the executable targets:

```bash
mkdir build
cd build
cmake ..
make
```

### Executing Test Suites

Automated testing scripts (`run_tests.sh`) are provided for each sub-project to easily verify algorithm correctness against golden CPU implementations.

```bash
bash run_tests.sh
```

---

<div align="center">
  <i>"Fast code requires a deep understanding of not just the algorithm, but the hardware it executes on."</i>
</div>
