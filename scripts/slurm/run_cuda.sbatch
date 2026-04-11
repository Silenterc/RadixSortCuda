#!/usr/bin/env bash
#SBATCH --job-name=radix-cuda
#SBATCH --partition=gpu
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
BUILD_DIR="${PROJECT_ROOT}/build"

cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --target radix_cuda -j

srun "${BUILD_DIR}/radix_cuda" --width u32 --distribution uniform --count n1000000 --sample 1 --runs 5 --warmup 1
