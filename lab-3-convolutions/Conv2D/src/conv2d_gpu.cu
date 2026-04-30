#include "conv2d_gpu.h"

// basic 2d convolution kernel - each thread compute one output element
__global__ void convolve2D_kernel(
    const float* input, 
    const float* kernel, 
    float* output, 
    int inputWidth, int inputHeight, 
    int kernelSize, int outputWidth, int outputHeight, 
    int padding, int stride, int dilation) {

    // figure out which output pixel this thread is doing
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;

    // make sure we dont go out of bounds of output
    if (outRow < outputHeight && outCol < outputWidth) {
        float sum = 0.0f;
        int kernelRadius = kernelSize / 2;

        // go through the kernel elements
        for (int m = -kernelRadius; m <= kernelRadius; m++) {
            for (int n = -kernelRadius; n <= kernelRadius; n++) {
                // calculate where in input we need to look at, with stride and dilation
                int inRow = outRow * stride + m * dilation;
                int inCol = outCol * stride + n * dilation;

                // check if this position is valid (inside bounds)
                if (inRow >= 0 && inRow < inputHeight && inCol >= 0 && inCol < inputWidth) {
                    int inputIdx = inRow * inputWidth + inCol;
                    int kernelIdx = (m + kernelRadius) * kernelSize + (n + kernelRadius);
                    sum += input[inputIdx] * kernel[kernelIdx];
                }
            }
        }

        // write result to output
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

    // Allocate device memory
    float *deviceInput, *deviceKernel, *deviceOutput;

    int inputSize = inputHeight * inputWidth * sizeof(float);
    int kernelSizeBytes = kernelSize * kernelSize * sizeof(float);
    int outputSize = outputHeight * outputWidth * sizeof(float);

    gpuErrchk(cudaMalloc((void **)&deviceInput, inputSize));
    gpuErrchk(cudaMalloc((void **)&deviceKernel, kernelSizeBytes));
    gpuErrchk(cudaMalloc((void **)&deviceOutput, outputSize));

    // copy input and kernel data to device
    gpuErrchk(cudaMemcpy(deviceInput, input, inputSize, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(deviceKernel, kernel, kernelSizeBytes, cudaMemcpyHostToDevice));

    // setup block and grid dimensions
    // using 16x16 threads per block which is pretty standard
    dim3 blockDim(16, 16);
    dim3 gridDim(
        (outputWidth + blockDim.x - 1) / blockDim.x,
        (outputHeight + blockDim.y - 1) / blockDim.y
    );

    // launch kernel
    convolve2D_kernel<<<gridDim, blockDim>>>(
        deviceInput, deviceKernel, deviceOutput,
        inputWidth, inputHeight,
        kernelSize, outputWidth, outputHeight,
        padding, stride, dilation
    );

    gpuErrchk(cudaDeviceSynchronize());

    // copy result back to host
    gpuErrchk(cudaMemcpy(output, deviceOutput, outputSize, cudaMemcpyDeviceToHost));

    // free the device memory
    gpuErrchk(cudaFree(deviceInput));
    gpuErrchk(cudaFree(deviceKernel));
    gpuErrchk(cudaFree(deviceOutput));
}