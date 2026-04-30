#include "gputk.h"
#include "tiled_matmul.h"

#define TILE_WIDTH 32

__global__
void sgemm_tiled_kernel(float *A, float *B, float *C,
                        int numARows, int numACols,
                        int numBRows, int numBCols) {
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float Pvalue = 0.0f;

    int numPhases = (numACols + TILE_WIDTH - 1) / TILE_WIDTH;
    for (int ph = 0; ph < numPhases; ph++) {
        // load A tile into shared memory
        if (Row < numARows && (ph * TILE_WIDTH + tx) < numACols) {
            Mds[ty][tx] = A[Row * numACols + ph * TILE_WIDTH + tx];
        } else {
            Mds[ty][tx] = 0.0f;
        }

        // load B tile into shared memory
        if ((ph * TILE_WIDTH + ty) < numBRows && Col < numBCols) {
            Nds[ty][tx] = B[(ph * TILE_WIDTH + ty) * numBCols + Col];
        } else {
            Nds[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; k++) {
            Pvalue += Mds[ty][k] * Nds[k][tx];
        }

        __syncthreads();
    }

    if (Row < numARows && Col < numBCols) {
        C[Row * numBCols + Col] = Pvalue;
    }
}

int sgemm_tiled(float *A_h, float *B_h, float *C_h,
                int numARows, int numACols,
                int numBRows, int numBCols) {
    float *A_d, *B_d, *C_d;

    gpuErrchk(cudaMalloc((void **)&A_d, numARows * numACols * sizeof(float)));
    gpuErrchk(cudaMalloc((void **)&B_d, numBRows * numBCols * sizeof(float)));
    gpuErrchk(cudaMalloc((void **)&C_d, numARows * numBCols * sizeof(float)));

    gpuErrchk(cudaMemcpy(A_d, A_h, numARows * numACols * sizeof(float),
                          cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(B_d, B_h, numBRows * numBCols * sizeof(float),
                          cudaMemcpyHostToDevice));

    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 dimGrid((numBCols + TILE_WIDTH - 1) / TILE_WIDTH,
                 (numARows + TILE_WIDTH - 1) / TILE_WIDTH);

    sgemm_tiled_kernel<<<dimGrid, dimBlock>>>(A_d, B_d, C_d,
                                              numARows, numACols,
                                              numBRows, numBCols);
    gpuErrchk(cudaDeviceSynchronize());

    gpuErrchk(cudaMemcpy(C_h, C_d, numARows * numBCols * sizeof(float),
                          cudaMemcpyDeviceToHost));

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);

    return 0;
}