#!/bin/bash
#SBATCH --export=/usr/local/cuda/bin
#SBATCH --gres=gpu:1

ncu --set full -o matmul_benchmark -f ./build/release/matmul_benchmark 1024 1024 1024