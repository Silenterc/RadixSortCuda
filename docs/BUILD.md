# Build and run

## Local build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This generates two binaries (both are placeholders right now):

- `build/radix_seq` (hello world)
- `build/radix_cuda` (hello world)

## Run

```bash
./build/radix_seq 1000000
./build/radix_cuda 1000000
```

The current template ignores runtime arguments.

## SLURM

```bash
sbatch scripts/slurm/run_seq.sbatch
sbatch scripts/slurm/run_cuda.sbatch
```

Update partition/account directives in the sbatch files for your cluster setup.
