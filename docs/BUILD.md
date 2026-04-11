# Build and run

## Local build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This generates two benchmark binaries:

- `build/radix_seq`
- `build/radix_cuda`

## Run

```bash
./build/radix_seq --width u32 --distribution uniform --count n2p18 --sample 1 --runs 5 --warmup 1
./build/radix_cuda --width u32 --distribution uniform --count n2p18 --sample 1 --runs 5 --warmup 1
```

To print a compact CSV summary row instead of labeled output, add `--compact-csv`.

## Batch benchmark script

```bash
python3 scripts/bench.py explore
```

This runs the `explore` pass, writes a raw results CSV and a summary CSV into `results/`, and builds the project automatically before benchmarking.

## SLURM

```bash
sbatch scripts/slurm/run_seq.sbatch
sbatch scripts/slurm/run_cuda.sbatch
sbatch scripts/slurm/run_bench.sbatch
```

`scripts/slurm/run_bench.sbatch` currently hardcodes `python3 scripts/bench.py explore` for a simple first pass. Edit that line if you want to run `stability`, `final`, or pass extra overrides.

Update partition/account directives in the sbatch files for your cluster setup.
