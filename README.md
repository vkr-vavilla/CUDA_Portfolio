<div align="center">
  <h1>🚀 High-Performance CUDA Programming Portfolio</h1>
  <p><strong>A comprehensive collection of GPU-accelerated algorithms, demonstrating advanced memory hierarchy optimizations and parallel computing techniques.</strong></p>
</div>

<br>

## 📌 Overview

This repository showcases my journey in mastering CUDA and GPU parallel programming. It contains multiple hands-on implementations covering various domains—from basic vector operations and image processing algorithms to highly optimized matrix multiplications and custom reduction kernels.

The core focus of these projects is **performance optimization**. Through profiling and iterative improvement, I have implemented critical techniques such as shared memory tiling, constant memory caching, thread coarsening, and loop unrolling to push hardware limits and bypass global memory bottlenecks.

---

## 🛠️ Technical Skills Demonstrated

- **Languages & APIs:** C, C++, CUDA C/C++
- **Memory Optimization:** Shared Memory, Constant Memory, L2 Cache utilization, Coalesced Global Memory Accesses.
- **Compute Optimization:** Thread Coarsening, Tiling, Halo Caching, Warp divergence minimization.
- **Profiling & Tooling:** NVIDIA Nsight Compute, Visual Profiler.
- **Algorithms:** Multi-dimensional Grid Computations, Image Convolutions, Matrix Operations, Sum Reductions.

---

## 📂 Project Breakdown

### [Lab 1: Multidimensional Grids & Data](lab-1-multidimensional-grids/)
Focused on learning multi-dimensional threading logic to process grid-like structures.
*   **Color to Grayscale Converter:** Processed multi-channel pixels effectively.
*   **Image Blurring:** Handled neighboring pixel averages without shared memory to establish a baseline.
*   **Naive Matrix Multiplication:** Established an initial benchmark for global memory-bound algorithms.

### [Lab 2: Tiling & Shared Memory](lab-2-tiling-and-shared-memory/)
Implemented advanced Matrix Multiplication using on-chip memory to heavily alleviate the Global Memory bottlenecks observed in Lab 1.
*   **Tiled Matrix Multiplication:** Cut down redundant global memory reads by loading tiles into fast Shared Memory.
*   **Coarsened Matrix Multiplication:** Reused Shared Memory tiles across multiple thread outputs using Thread Coarsening, decreasing instructions and boosting cache efficiency.

### [Lab 3: Convolutions & Image Processing](lab-3-convolutions/)
Explored 2D Convolutions with heavy data reuse optimizations.
*   **Constant Memory Filter:** Placed the convolution filter inside Constant Memory to exploit hardware broadcasting and its read-only cache.
*   **Tiled 2D Convolution:** Addressed input data redundancy by cooperatively loading input tiles + boundary regions (halos) into shared memory.
*   **Halo Caching Convolution:** Optimized shared memory footprint by explicitly relying on L2 cache spatial locality for halo regions while only loading the core tile into Shared Memory.

### [Lab 4: GPU Reductions](lab-4-reductions/)
Explored hierarchical and tree-based parallel algorithms.
*   **Sum Reduction Kernel:** Implemented an optimized sum reduction of an arbitrary 1D list using shared memory tree reductions, effectively lowering $O(N)$ sequential operations down to $O(N/P + \log N)$ parallel steps.

---

## 📊 Performance Optimization Metrics

One of the highlights of this repository is the iterative optimization of Matrix Multiplication. By carefully managing the memory hierarchy (Global vs. Shared vs. Registers), significant execution speedups were achieved, accompanied by higher SM utilization.

### Matrix Multiplication Benchmark (`1024x1024` Matrices)

| Implementation Strategy | Execution Time | Relative Speedup | Memory / Compute Bottleneck Addressed |
| :--- | :---: | :---: | :--- |
| **Naive Matrix Multiplication** | **7.54 ms** | 1.00x | Purely Global Memory Bound (~95% Throughput) |
| **Tiled Matrix Multiplication** | **6.00 ms** | 1.25x | Resolved redundant global memory loads via Shared Memory. |
| **Coarsened Matrix Multiplication** | **5.80 ms** | 1.30x | Lowered MIO queue traffic by computing multiple outputs per thread. |

```text
Execution Time Profiling (Lower is Better)

Naive MM        ██████████████████████████████████████████ 7.54ms
Tiled MM        █████████████████████████████████ 6.00ms
Coarsened MM    ████████████████████████████████ 5.80ms
```
*(Data captured utilizing NVIDIA Nsight Compute)*

---

## ⚙️ Build Instructions

Each individual lab uses `CMake` for build generation. Inside any of the lab directories, use the following commands to build the executable targets:

```bash
mkdir build
cd build
cmake ..
make
```

### Running Tests

Automated testing scripts (`run_tests.sh`) are provided for nearly every sub-project to easily verify algorithm correctness against golden CPU outputs.

```bash
bash run_tests.sh
```

---

<div align="center">
  <i>"Fast code requires a deep understanding of not just the algorithm, but the hardware it runs on."</i>
</div>
