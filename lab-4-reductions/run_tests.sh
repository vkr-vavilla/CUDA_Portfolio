#!/bin/bash
#SBATCH --export=/usr/local/cuda/bin
#SBATCH --gres=gpu:1

cmake -B build
cmake --build build

# Run datagen if data/rgb2gray does not exist
if [ ! -d data ]; then
    ./build/release/reduce_datagen
fi

echo "********************************"
echo "** Running tests for reduce **"
echo "********************************"

# Loop through directories 0 to 9
for dir in $(seq 0 9)
do
    echo "Running test for directory $dir"
    ./build/release/reduce_test -e data/$dir/output.raw -i data/$dir/input.raw -t vector
done