#include "gputk.h"

#include "color_to_grayscale_gpu.h"

__global__
void colorToGrayscale_kernel(float *output, float *input, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int idx = row * width + col;
        float r = input[3 * idx];
        float g = input[3 * idx + 1];
        float b = input[3 * idx + 2];
        output[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}

void colorToGrayscale(float *output, float *input, int height, int width) {
    float *deviceInputImageData = nullptr;
    float *deviceOutputImageData = nullptr;

    gpuTKTime_start(GPU, "Doing GPU Computation (memory + compute)");

    gpuTKTime_start(GPU, "Doing GPU memory allocation");
    cudaMalloc((void **)&deviceInputImageData, width * height * 3 * sizeof(float));
    cudaMalloc((void **)&deviceOutputImageData, width * height * sizeof(float));
    gpuTKTime_stop(GPU, "Doing GPU memory allocation");

    gpuTKTime_start(Copy, "Copying data to the GPU");
    cudaMemcpy(deviceInputImageData, input, width * height * 3 * sizeof(float), cudaMemcpyHostToDevice);
    gpuTKTime_stop(Copy, "Copying data to the GPU");

    ///////////////////////////////////////////////////////
    gpuTKTime_start(Compute, "Doing the computation on the GPU");
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);
    colorToGrayscale_kernel<<<gridDim, blockDim>>>(deviceOutputImageData, deviceInputImageData, width, height);
    gpuTKTime_stop(Compute, "Doing the computation on the GPU");

    ///////////////////////////////////////////////////////
    gpuTKTime_start(Copy, "Copying data from the GPU");
    cudaMemcpy(output, deviceOutputImageData, width * height * sizeof(float), cudaMemcpyDeviceToHost);
    gpuTKTime_stop(Copy, "Copying data from the GPU");

    gpuTKTime_stop(GPU, "Doing GPU Computation (memory + compute)");

    cudaFree(deviceInputImageData);
    cudaFree(deviceOutputImageData);
}