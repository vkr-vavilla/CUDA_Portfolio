#include "gputk.h"
#include "reduce.h"

int main(int argc, char **argv) {
    int ii;
    gpuTKArg_t args;
    float *hostInput;  // The input 1D list
    float *hostOutput; // The output list
    float *deviceInput;
    float *deviceOutput;
    int numInputElements;  // number of elements in the input list
    int numOutputElements; // number of elements in the output list

    args = gpuTKArg_read(argc, argv);

    hostInput =
        (float *)gpuTKImport(gpuTKArg_getInputFile(args, 0), &numInputElements);

    numOutputElements = numInputElements / (BLOCK_SIZE << 1);
    if (numInputElements % (BLOCK_SIZE << 1)) {
        numOutputElements++;
    }
    hostOutput = (float *)malloc(numOutputElements * sizeof(float));

    // We'll call our GPU reduction routine here. 
    // It'll fill hostOutput with the sum computed by each block.
    reduce(hostInput, hostOutput, numInputElements);

    /********************************************************************
     * Reduce output vector on the host
     ********************************************************************/
    // Now we just loop through the block results and sum them up on the CPU 
    // to get the final total.
    for (ii = 1; ii < numOutputElements; ii++) {
        hostOutput[0] += hostOutput[ii];
    }
    // Everything is handled within the reduce function and local memory management.

    gpuTKSolution(args, hostOutput, 1);

    free(hostInput);
    free(hostOutput);

    return 0;
}