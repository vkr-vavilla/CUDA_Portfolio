#!/bin/bash
#SBATCH --gres=gpu:1

user_id=1000 # change to your ID

cmake -B build # -DGPUTK_INSTALL_PATH=/path/to/install # uncomment and change path to install directory if needed
cmake --build build

./build/release/datagen $user_id

# Loop through directories 0 to 9
for dir in $(seq 0 9)
do
    echo "Running test for directory $dir"
    ./build/release/main -e data/$dir/output.raw -i data/$dir/input0.raw,data/$dir/input1.raw -t vector
done
