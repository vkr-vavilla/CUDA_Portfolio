# Part 1: Basic 2D Convolution

1. Based on your analysis using the Visual Profiler, what are the performance characteristics of the baseline 2D convolutional kernel?

The baseline kernel has each thread computing one output element. The kernel shows high global memory traffic because every thread reads the input and the filter from global memory each time. The computation to memory access ratio is not great since for each multiply-add we are doing at least two global memory reads. The occupancy should be reasonable since we use 16x16 blocks. Overall the kernel runs but it is not very efficient because of repeated global memory accesses to the same data.

2. What are the performance bottlenecks?

The main bottleneck is global memory bandwidth. Since every thread has to read the filter values from global memory and also read overlapping input values from global memory, there is a lot of redundent memory traffic. Neighboring threads read many of the same input elements but each thread fetches them independently. The filter is also read repeatedly by every single thread even though its the same data every time.

3. What are the potential optimizations that can be made to the kernel?

There are few things we can do. First, we can put the filter into constant memory since it is small and read by all threads - this will take advantage of the constant memory cache and broadcasting. Second, we can use shared memory to load input tiles so that neighboring threads share the data they loaded instead of each loading from global. Third, we can tile the computation to increase data reuse and improve cache performance.

# Part 2: Optimizing the Filter Access

1. Compared to the baseline kernel, what measureable performance improvements did you achieve with the optimized kernel? Give as much detail as possible (execution time, memory usage, etc.).

After moving the filter to constant memory, the kernel should show reduction in global memory reads because the filter values are no longer coming from global memory. The constant cache handles the broadcast to all the threads in a warp reading the same filter element at same time, so it is basically free. This should give maybe a small speedup in execution time, since the filter access was not the biggest bottleneck (it was small data). The device memory usage goes down slightly too because we dont need to allocate a device buffer for the filter anymore.

2. What are the performance bottlenecks of the optimized kernel? Are any of them the same as the baseline kernel?

The bottleneck is still global memory bandwidth for reading the input data. Every thread still reads input values from global memory with lots of overlap between threads. So the input memory traffic issue is same as the baseline. Only difference is the filter accesses are now handled by constant memory cache.

3. Which bottlenecks, if any, were improved by this kernel?

The filter access bottleneck was improved. Instead of threads going to global memory for the filter each time, they now use the constant memory cache. But since the filter is small (max 5x5 = 25 elements), this optimization alone may not give huge improvement. The input memory access pattern is still the same.

# Part 3: Tiled 2D Convolution

1. Compared to the baseline and optimized kernels, what measureable performance improvements did you achieve with the tiled kernel? Give as much detail as possible (execution time, memory usage, etc.).

The tiled kernel should show significant reduction in global memory traffic. By loading input tiles into shared memory, threads within a block share the loaded data instead of each thread going to global memory. For a 16x16 output tile with a 5x5 filter, each input element might be read by up to 25 threads but we only load it once from global memory. This should result in noticeble speedup especially for larger input sizes. The shared memory usage is higher now but that is expected trade-off.

2. What are the performance bottlenecks of the optimized kernel? Are any of them the same as the baseline kernel?

The bottleneck shifts from pure global memory bandwidth to shared memory bank conflicts and the overhead of loading the extended tile (with halo regions) into shared memory. There is also some wasted work for threads at the edge of the grid that still need to participate in the cooperative loading but dont produce output. The computation pattern inside the kernel is still similar to baseline.

3. Which bottlenecks, if any, were improved by this kernel?

The global memory bandwidth bottleneck is significantly improved. Input data is now loaded cooperatively into shared memory, greatly reducing redundent global memory accesses. Combined with constant memory for the filter, most memory accesses are now serviced by on-chip memory (shared + constant cache) rather than global memory.

# Part 4: Caching Halo Cells

1. Compared to the baseline and optimized kernels, what measureable performance improvements did you achieve with the tiled kernel? Give as much detail as possible (execution time, memory usage, etc.).

The halo caching approach uses a shared memory tile that is same size as output tile (16x16), without extra space for halo cells. The center pixels are loaded into shared memory and halo cells are read from global memory directly. The key insight is that neighboring blocks already loaded these halo cells, so they are probably sitting in L2 cache already. This means less shared memory usage per block which could allow higher occupancy. The execution time should be competitive with the full tiled approach.

2. What are the performance bottlenecks of the optimized kernel? Are any of them the same as the baseline kernel?

The halo cells are still being fetched from global memory, but they should hit L2 cache most of the time. If L2 cache pressure is high (very large inputs), this could degrade. The shared memory usage is lower which is good for occupancy. The logic is more complex with the branching to check if a value is in shared memory or needs global fetch, which could cause some warp divergence.

3. Which bottlenecks, if any, were improved by this kernel?

The shared memory usage bottleneck from Part 3 is improved - we use less shared memory per block. This allows potentially more blocks to run concurrently on a single SM. The tradeoff is relying on L2 cache for halo cells, which works well in practice because of spatial locality between neighboring blocks.