#include "blur_gpu.h"

#include "gputk.h"

__global__
void blurKernel(float *out, float *in, int size, int width, int height, int channels) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        for (int c = 0; c < channels; c++) {
            float pixVal = 0;
            int pixels = 0;

            for (int blurrow = -size; blurrow < size + 1; blurrow++) {
                for (int blurcol = -size; blurcol < size + 1; blurcol++) {
                    int currow = row + blurrow;
                    int curcol = col + blurcol;
                    if (currow > -1 && currow < height && curcol > -1 && curcol < width) {
                        pixVal += in[(currow * width + curcol) * channels + c];
                        pixels++;
                    }
                }
            }

            out[(row * width + col) * channels + c] = pixVal / pixels;
        }
    }
}

void blur(float *out_h, float *in_h, int size, int width, int height, int channels) {
    float *deviceInputImageData = nullptr;
    float *deviceOutputImageData = nullptr;

    int imageSize = width * height * channels * sizeof(float);

    gpuTKTime_start(GPU, "Doing GPU Computation (memory + compute)");

    gpuTKTime_start(GPU, "Doing GPU memory allocation");
    cudaMalloc((void **)&deviceInputImageData, imageSize);
    cudaMalloc((void **)&deviceOutputImageData, imageSize);
    gpuTKTime_stop(GPU, "Doing GPU memory allocation");

    gpuTKTime_start(Copy, "Copying data to the GPU");
    cudaMemcpy(deviceInputImageData, in_h, imageSize, cudaMemcpyHostToDevice);
    gpuTKTime_stop(Copy, "Copying data to the GPU");

    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);

    gpuTKTime_start(Compute, "Doing the computation on the GPU");
    blurKernel<<<gridDim, blockDim>>>(deviceOutputImageData, deviceInputImageData, size, width, height, channels);
    gpuTKTime_stop(Compute, "Doing the computation on the GPU");

    gpuTKTime_start(Copy, "Copying data from the GPU");
    cudaMemcpy(out_h, deviceOutputImageData, imageSize, cudaMemcpyDeviceToHost);
    gpuTKTime_stop(Copy, "Copying data from the GPU");

    gpuTKTime_stop(GPU, "Doing GPU Computation (memory + compute)");

    cudaFree(deviceInputImageData);
    cudaFree(deviceOutputImageData);
}