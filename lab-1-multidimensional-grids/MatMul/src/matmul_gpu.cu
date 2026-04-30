#include "gputk.h"

#include "matmul_gpu.cuh"

__global__
void sgemm_kernel(float *A, float *B, float *C, int numARows,
                  int numACols, int numBRows, int numBCols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    int numCCols = numBCols;
    int numCRows = numARows;

    if (row < numCRows && col < numCCols) {
        float sum = 0.0f;
        for (int k = 0; k < numACols; k++) {
            sum += A[row * numACols + k] * B[k * numBCols + col];
        }
        C[row * numCCols + col] = sum;
    }
}

int sgemm(float *A_h, float *B_h, float *C_h, int numARows, int numACols,
           int numBRows, int numBCols) {
    float *A_d, *B_d, *C_d;

    int numCRows = numARows;
    int numCCols = numBCols;

    gpuTKTime_start(GPU, "Allocating GPU memory.");
    gpuTKCheck(cudaMalloc((void **)&A_d, numARows * numACols * sizeof(float)));
    gpuTKCheck(cudaMalloc((void **)&B_d, numBRows * numBCols * sizeof(float)));
    gpuTKCheck(cudaMalloc((void **)&C_d, numCRows * numCCols * sizeof(float)));
    gpuTKTime_stop(GPU, "Allocating GPU memory.");

    gpuTKTime_start(GPU, "Copying input memory to the GPU.");
    gpuTKCheck(cudaMemcpy(A_d, A_h, numARows * numACols * sizeof(float), cudaMemcpyHostToDevice));
    gpuTKCheck(cudaMemcpy(B_d, B_h, numBRows * numBCols * sizeof(float), cudaMemcpyHostToDevice));
    gpuTKTime_stop(GPU, "Copying input memory to the GPU.");

    dim3 blockDim(16, 16);
    dim3 gridDim((numCCols + blockDim.x - 1) / blockDim.x, (numCRows + blockDim.y - 1) / blockDim.y);

    gpuTKLog(TRACE, "The block dimensions are ", blockDim.x, " x ", blockDim.y);
    gpuTKLog(TRACE, "The grid dimensions are ", gridDim.x, " x ", gridDim.y);

    gpuTKTime_start(Compute, "Performing CUDA computation");
    sgemm_kernel<<<gridDim, blockDim>>>(A_d, B_d, C_d, numARows, numACols, numBRows, numBCols);
    cudaDeviceSynchronize();
    gpuTKTime_stop(Compute, "Performing CUDA computation");

    gpuTKTime_start(Copy, "Copying output memory to the CPU");
    gpuTKCheck(cudaMemcpy(C_h, C_d, numCRows * numCCols * sizeof(float), cudaMemcpyDeviceToHost));
    gpuTKTime_stop(Copy, "Copying output memory to the CPU");

    gpuTKTime_start(GPU, "Freeing GPU Memory");
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
    gpuTKTime_stop(GPU, "Freeing GPU Memory");

    return 0;
}