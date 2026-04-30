# Matrix Multiplication

The following questions are based on profiling the provided matrix multiplication code using NSight.

1. Is this code compute bound or memory bound? How do you know?

It's memory bound. The SM Busy is only around 32% even though memory throughput is at 95%. The warps are spending most of their time just waiting on global memory accesses.

2. Using Nsight Compute, identify the biggest performance bottleneck in the code. What is the cause of this bottleneck?

The main bottleneck is redundant global memory access. Every thread loads from global memory on every loop iteration with no reuse, so the memory pipeline is constantly stalled. About 65% of warp stall time is from waiting on the LG queue.

# Tiled Matrix Multiplication

1. What is different about the bounds of this kernel compared to the naive matrix multiplication kernel?

The tiled kernel loops over tile phases with ceil(numACols / TILE_WIDTH) as the bound instead of looping through every column one by one. It also has boundary checks that load 0 when a thread goes out of bounds, which the naive kernel doesn't need since it just checks row/col once at the top.

2. Using Nsight Compute, identify the biggest performance bottleneck in the tiled matrix multiplication kernel. What is the cause of this bottleneck?

The bottleneck shifted to the MIO instruction queue being full, caused by all the shared memory loads and stores each tile phase. It's still faster than naive though (6.00ms vs 7.54ms) since shared memory is way faster than global.

# Coarsened Matrix Multiplication

1. How does this kernel compare to the tiled matrix multiplication kernel in terms of performance? What is the cause of this difference?

It's slightly faster at 5.80ms vs 6.00ms. The speedup comes from reusing the M tile across multiple output columns, which cuts down on redundant loads. Fewer thread blocks also means less scheduling overhead.

2. Using Nsight Compute, what line of code is the biggest performance bottleneck in the coarsened matrix multiplication kernel? What is the cause of this bottleneck?

The N tile load into shared memory (`Nds[ty][tx] = B[...]`) is the biggest bottleneck. NSight shows about a 1.2-way bank conflict on shared stores with ~19% of wavefronts causing conflicts, since the N tile gets reloaded every iteration of the coarsening loop.