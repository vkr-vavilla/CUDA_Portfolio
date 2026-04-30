#include "conv2d_gpu.h"

// max filter size is 5x5 = 25 elements, store in constant mem
#define MAX_KERNEL_SIZE 5
#define MAX_KERNEL_ELEMS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

// constant memory for the filter - this is cached and broadcast to all threads
__constant__ float d_constKernel[MAX_KERNEL_ELEMS];

// kernel using constant memory for filter
// filter is already in constant mem so we dont need to pass it
__global__ void convolve2D_constant_kernel(
    const float* input, 
    float* output, 
    int inputWidth, int inputHeight, 
    int kernelSize, int outputWidth, int outputHeight, 
    int stride, int dilation) {

    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (outRow < outputHeight && outCol < outputWidth) {
        float sum = 0.0f;
        int kernelRadius = kernelSize / 2;

        for (int m = -kernelRadius; m <= kernelRadius; m++) {
            for (int n = -kernelRadius; n <= kernelRadius; n++) {
                int inRow = outRow * stride + m * dilation;
                int inCol = outCol * stride + n * dilation;

                // bounds check for the input
                if (inRow >= 0 && inRow < inputHeight && inCol >= 0 && inCol < inputWidth) {
                    int inputIdx = inRow * inputWidth + inCol;
                    int kernelIdx = (m + kernelRadius) * kernelSize + (n + kernelRadius);
                    // read filter from constant memory instead of global
                    sum += input[inputIdx] * d_constKernel[kernelIdx];
                }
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

    // allocate device memory for input and output
    gpuErrchk(cudaMalloc((void **)&deviceInput, inputSize));
    gpuErrchk(cudaMalloc((void **)&deviceOutput, outputSize));

    // copy input data to device global memory
    gpuErrchk(cudaMemcpy(deviceInput, input, inputSize, cudaMemcpyHostToDevice));

    // copy the filter to constant memory - this is the main optimization
    // constant memory is cached so all threads reading same filter value is fast
    gpuErrchk(cudaMemcpyToSymbol(d_constKernel, kernel, kernelSizeBytes));

    // 16x16 block size
    dim3 blockDim(16, 16);
    dim3 gridDim(
        (outputWidth + blockDim.x - 1) / blockDim.x,
        (outputHeight + blockDim.y - 1) / blockDim.y
    );

    // launch the constant memory version
    convolve2D_constant_kernel<<<gridDim, blockDim>>>(
        deviceInput, deviceOutput,
        inputWidth, inputHeight,
        kernelSize, outputWidth, outputHeight,
        stride, dilation
    );

    gpuErrchk(cudaDeviceSynchronize());

    // copy result back
    gpuErrchk(cudaMemcpy(output, deviceOutput, outputSize, cudaMemcpyDeviceToHost));

    // cleanup
    gpuErrchk(cudaFree(deviceInput));
    gpuErrchk(cudaFree(deviceOutput));
}