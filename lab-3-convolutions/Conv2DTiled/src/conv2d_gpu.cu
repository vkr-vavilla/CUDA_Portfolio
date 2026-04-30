#include "conv2d_gpu.h"

#define TILE_SIZE 16
#define MAX_KERNEL_SIZE 5
#define MAX_KERNEL_ELEMS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

// put filter in constant memory same as part 2
__constant__ float d_constKernel[MAX_KERNEL_ELEMS];

// tiled convolution kernel
// each block loads a tile of input into shared memory first
// the tile includes halo region needed for the convolution
__global__ void convolve2D_tiled_kernel(
    const float* input,
    float* output,
    int inputWidth, int inputHeight,
    int kernelSize, int outputWidth, int outputHeight,
    int stride, int dilation) {

    int kernelRadius = kernelSize / 2;

    // for each output tile of TILE_SIZE x TILE_SIZE, the input region we need is:
    // from (blockStart - kernelRadius*dilation) to (blockStart + (TILE_SIZE-1)*stride + kernelRadius*dilation)
    // so the total shared memory width/height is:
    int halo = kernelRadius * dilation;
    int tileLoadWidth = (TILE_SIZE - 1) * stride + 1 + 2 * halo;
    int tileLoadHeight = (TILE_SIZE - 1) * stride + 1 + 2 * halo;

    // dynamically allocate shared memory for the input tile
    extern __shared__ float sharedInput[];

    // figure out which output pixel this thread handles
    int outCol = blockIdx.x * TILE_SIZE + threadIdx.x;
    int outRow = blockIdx.y * TILE_SIZE + threadIdx.y;

    // the input coordinate for the top-left output pixel of this block
    // then we subtract halo to include the border pixels needed
    int inputStartCol = blockIdx.x * TILE_SIZE * stride - halo;
    int inputStartRow = blockIdx.y * TILE_SIZE * stride - halo;

    // cooperatively load input tile into shared memory
    // each thread might need to load more then one element
    int totalSharedElems = tileLoadWidth * tileLoadHeight;
    int threadCount = blockDim.x * blockDim.y;
    int threadId = threadIdx.y * blockDim.x + threadIdx.x;

    for (int idx = threadId; idx < totalSharedElems; idx += threadCount) {
        int localRow = idx / tileLoadWidth;
        int localCol = idx % tileLoadWidth;
        int globalRow = inputStartRow + localRow;
        int globalCol = inputStartCol + localCol;

        // load from global memory, or 0 if outside bounds
        if (globalRow >= 0 && globalRow < inputHeight && globalCol >= 0 && globalCol < inputWidth) {
            sharedInput[localRow * tileLoadWidth + localCol] = input[globalRow * inputWidth + globalCol];
        } else {
            sharedInput[localRow * tileLoadWidth + localCol] = 0.0f;
        }
    }

    // make sure all threads done loading before computing
    __syncthreads();

    // now do convolution using shared memory
    if (outRow < outputHeight && outCol < outputWidth) {
        float sum = 0.0f;

        for (int m = -kernelRadius; m <= kernelRadius; m++) {
            for (int n = -kernelRadius; n <= kernelRadius; n++) {
                // position in shared memory
                // the center of this thread's receptive field in shared memory is at:
                // row: threadIdx.y * stride + halo (because we offset by halo when loading)
                // col: threadIdx.x * stride + halo
                int sharedRow = threadIdx.y * stride + halo + m * dilation;
                int sharedCol = threadIdx.x * stride + halo + n * dilation;

                int kernelIdx = (m + kernelRadius) * kernelSize + (n + kernelRadius);
                sum += sharedInput[sharedRow * tileLoadWidth + sharedCol] * d_constKernel[kernelIdx];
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

    // copy filter to constant memory
    gpuErrchk(cudaMemcpyToSymbol(d_constKernel, kernel, kernelSizeBytes));

    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(
        (outputWidth + TILE_SIZE - 1) / TILE_SIZE,
        (outputHeight + TILE_SIZE - 1) / TILE_SIZE
    );

    // figure out shared memory size needed
    int kernelRadius = kernelSize / 2;
    int halo = kernelRadius * dilation;
    int tileLoadWidth = (TILE_SIZE - 1) * stride + 1 + 2 * halo;
    int tileLoadHeight = (TILE_SIZE - 1) * stride + 1 + 2 * halo;
    int sharedMemSize = tileLoadWidth * tileLoadHeight * sizeof(float);

    // launch with dynamic shared memory
    convolve2D_tiled_kernel<<<gridDim, blockDim, sharedMemSize>>>(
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