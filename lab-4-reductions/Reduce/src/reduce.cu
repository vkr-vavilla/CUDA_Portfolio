// Given a list (lst) of length n
// Output its sum = lst[0] + lst[1] + ... + lst[n-1];
#include "reduce.h"

__global__ void reduceKernel(float *input, float *output, int len) {
  // We'll use shared memory to store partial sums for this block
  __shared__ float partialSum[BLOCK_SIZE];

  unsigned int t = threadIdx.x;
  // Each block handles 2 * blockDim.x elements
  unsigned int start = 2 * blockIdx.x * blockDim.x;

  // Let's load the elements into shared memory. 
  // We're loading two elements per thread and adding them immediately 
  // to save on some shared memory and reduce the number of steps in the tree.
  if (start + t < len) {
    partialSum[t] = input[start + t];
  } else {
    partialSum[t] = 0.0f; // Identity value for sum
  }

  if (start + blockDim.x + t < len) {
    partialSum[t] += input[start + blockDim.x + t];
  }

  // Now we do the tree reduction in shared memory.
  // This version avoids bank conflicts and thread divergence by having 
  // threads work on contiguous blocks.
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (t < stride) {
      partialSum[t] += partialSum[t + stride];
    }
  }

  // Only the first thread of the block writes the final result to global memory.
  if (t == 0) {
    output[blockIdx.x] = partialSum[0];
  }
}

void reduce(float *input, float *output, int len) {
  float *deviceInput;
  float *deviceOutput;
  // Calculate how many blocks we need. Each block reduces 2 * BLOCK_SIZE elements.
  int numOutputElements = (len + (BLOCK_SIZE << 1) - 1) / (BLOCK_SIZE << 1);

  // Allocate and copy data to the GPU.
  gpuErrchk(cudaMalloc((void **)&deviceInput, len * sizeof(float)));
  gpuErrchk(cudaMalloc((void **)&deviceOutput, numOutputElements * sizeof(float)));

  gpuErrchk(cudaMemcpy(deviceInput, input, len * sizeof(float), cudaMemcpyHostToDevice));

  // Set up our grid and block dimensions.
  dim3 dimBlock(BLOCK_SIZE, 1, 1);
  dim3 dimGrid(numOutputElements, 1, 1);

  // Kick off the kernel!
  reduceKernel<<<dimGrid, dimBlock>>>(deviceInput, deviceOutput, len);
  gpuErrchk(cudaDeviceSynchronize());

  // Copy those partial sums back so we can finish the job on the CPU.
  gpuErrchk(cudaMemcpy(output, deviceOutput, numOutputElements * sizeof(float), cudaMemcpyDeviceToHost));

  // Clean up!
  gpuErrchk(cudaFree(deviceInput));
  gpuErrchk(cudaFree(deviceOutput));
}

