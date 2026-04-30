#include "conv2d_gpu.h"

#define MAX_KERNEL_SIZE 5
#define MAX_KERNEL_ELEMS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

// constant memory for the filter
__constant__ float d_constKernel[MAX_KERNEL_ELEMS];

// using constant memory kernel since its good enough for 3x3 sobel
__global__ void convolve2D_kernel(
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

                if (inRow >= 0 && inRow < inputHeight && inCol >= 0 && inCol < inputWidth) {
                    int inputIdx = inRow * inputWidth + inCol;
                    int kernelIdx = (m + kernelRadius) * kernelSize + (n + kernelRadius);
                    sum += input[inputIdx] * d_constKernel[kernelIdx];
                }
            }
        }

        output[outRow * outputWidth + outCol] = sum;
    }
}

void convolve2D_gpu(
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

    dim3 blockDim(16, 16);
    dim3 gridDim(
        (outputWidth + blockDim.x - 1) / blockDim.x,
        (outputHeight + blockDim.y - 1) / blockDim.y
    );

    convolve2D_kernel<<<gridDim, blockDim>>>(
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
