# Part 1: Color to Grayscale

1. The kernel code is written in a way that each thread processes considers all 3 channels per pixel. How would this compare to a kernel that processes only one channel per pixel?

If you only do one channel per thread then you'd need 3x the threads which is already worse. But the bigger problem is that grayscale needs all 3 channel values (R G B) to compute the output, so a single-channel thread would still have to go read the other two channels anyway. That just adds extra memory reads for no real benefit.

# Part 2: Blurring an Image

1. When checking for kernel size, does it make more sense to check this before launching the kernel or inside the kernel? Why?

Definitely before launching. The blur size is the same for all pixels so theres no point checking it inside the kernel where every single thread would be doing the exact same check. Just validate it on the CPU side and dont even bother launching if its bad.

# Part 3: Matrix Multiplication

1. How many global memory access does each thread perform given two matrices of size $m \times n$ and $n \times p$, respectively?

Each thread computes one element of the output so it reads n values from a row of A and n values from a column of B, thats 2n reads. Then it writes 1 value to C. So 2n + 1 total.