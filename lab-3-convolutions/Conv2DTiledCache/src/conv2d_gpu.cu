#include "conv2d_gpu.h"

#define TILE_SIZE 16
#define MAX_KERNEL_SIZE 5
#define MAX_KERNEL_ELEMS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

// filter in constant memory
__constant__ float d_constKernel[MAX_KERNEL_ELEMS];

// tiled convolution with halo cell caching
// the idea is that output tile = input tile size, so no extra shared mem overhead
// halo cells (the border pixels needed for convolution) are read directly
// from global memory but they are probably already in L2 cache from 
// neighboring blocks so its not that expensive
__global__ void convolve2D_tiled_cache_kernel(
    const float* input,
    float* output,
    int inputWidth, int inputHeight,
    int kernelSize, int outputWidth, int outputHeight,
    int stride, int dilation) {

    int kernelRadius = kernelSize / 2;

    // shared memory for the tile - just TILE_SIZE x TILE_SIZE
    // no extra space for halos, thats the point of this optimization
    __shared__ float sharedInput[TILE_SIZE][TILE_SIZE];

    int outCol = blockIdx.x * TILE_SIZE + threadIdx.x;
    int outRow = blockIdx.y * TILE_SIZE + threadIdx.y;

    // corresponding input position for this output
    int inCol = outCol * stride;
    int inRow = outRow * stride;

    // load the center portion of input into shared memory
    if (inRow < inputHeight && inCol < inputWidth) {
        sharedInput[threadIdx.y][threadIdx.x] = input[inRow * inputWidth + inCol];
    } else {
        sharedInput[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    if (outRow < outputHeight && outCol < outputWidth) {
        float sum = 0.0f;

        for (int m = -kernelRadius; m <= kernelRadius; m++) {
            for (int n = -kernelRadius; n <= kernelRadius; n++) {
                int curInRow = outRow * stride + m * dilation;
                int curInCol = outCol * stride + n * dilation;

                float inputVal = 0.0f;

                if (curInRow >= 0 && curInRow < inputHeight && curInCol >= 0 && curInCol < inputWidth) {
                    // check if this element is inside our shared memory tile
                    // if yes use shared mem, otherwise read from global (L2 cache hopefully)
                    int shRow = curInRow - (int)(blockIdx.y * TILE_SIZE * stride);
                    int shCol = curInCol - (int)(blockIdx.x * TILE_SIZE * stride);

                    // check if position maps to a valid shared memory location
                    // it must be on the stride grid and within the tile
                    if (shRow >= 0 && shRow < TILE_SIZE * stride && 
                        shCol >= 0 && shCol < TILE_SIZE * stride &&
                        shRow % stride == 0 && shCol % stride == 0) {
                        int localRow = shRow / stride;
                        int localCol = shCol / stride;
                        if (localRow >= 0 && localRow < TILE_SIZE && localCol >= 0 && localCol < TILE_SIZE) {
                            inputVal = sharedInput[localRow][localCol];
                        } else {
                            // halo cell - read from global memory (should be in L2)
                            inputVal = input[curInRow * inputWidth + curInCol];
                        }
                    } else {
                        // not on the stride grid, read from global
                        inputVal = input[curInRow * inputWidth + curInCol];
                    }
                }

                int kernelIdx = (m + kernelRadius) * kernelSize + (n + kernelRadius);
                sum += inputVal * d_constKernel[kernelIdx];
            }
        }

        output[outRow * outputWidth + outCol] = sum;
    }
}

void convolve2D(
    const float *input,
    const float *kernel,
    float *output,
    unsigned int inputHeight,
    unsigned int inputWidth,
    unsigned int kernelSize,
    unsigned int outputHeight,
    unsigned int outputWidth,
    unsigned int padding,
    unsigned int stride,
    unsigned int dilation) {

    float *deviceInput, *deviceOutput;

    int inputSize = inputHeight * inputWidth * sizeof(float);
    int kernelSizeBytes = kernelSize * kernelSize * sizeof(float);
    int outputSize = outputHeight * outputWidth * sizeof(float);

    gpuErrchk(cudaMalloc((void **)&deviceInput, inputSize));
    gpuErrchk(cudaMalloc((void **)&deviceOutput, outputSize));

    gpuErrchk(cudaMemcpy(deviceInput, input, inputSize, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpyToSymbol(d_constKernel, kernel, kernelSizeBytes));

    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(
        (outputWidth + TILE_SIZE - 1) / TILE_SIZE,
        (outputHeight + TILE_SIZE - 1) / TILE_SIZE
    );

    convolve2D_tiled_cache_kernel<<<gridDim, blockDim>>>(
        deviceInput, deviceOutput,
        inputWidth, inputHeight,
        kernelSize, outputWidth, outputHeight,
        stride, dilation
    );

    gpuErrchk(cudaDeviceSynchronize());

    gpuErrchk(cudaMemcpy(output, deviceOutput, outputSize, cudaMemcpyDeviceToHost));

    gpuErrchk(cudaFree(deviceInput));
    gpuErrchk(cudaFree(deviceOutput));
}