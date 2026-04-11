#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_HEADERS = [
    "impl",
    "width",
    "distribution",
    "count",
    "sample",
    "runs",
    "warmup",
    "min_ms",
    "median_ms",
    "mean_ms",
    "max_ms",
]
SUMMARY_HEADERS = [
    "width",
    "distribution",
    "count",
    "sample",
    "runs",
    "warmup",
    "cpu_min_ms",
    "cpu_median_ms",
    "cpu_mean_ms",
    "cpu_max_ms",
    "cuda_min_ms",
    "cuda_median_ms",
    "cuda_mean_ms",
    "cuda_max_ms",
    "speedup_min",
    "speedup_median",
    "speedup_mean",
    "speedup_max",
]
DEFAULTS = {
    "explore": {
        "widths": ["u8", "u16", "u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p18", "n2p20", "n2p22", "n2p24", "n1000000"],
        "samples": 1,
        "runs": 3,
        "warmup": 1,
        "impls": ["cpu", "cuda"],
    },
    "stability": {
        "widths": ["u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p18", "n2p20", "n2p22", "n2p24", "n1000000"],
        "samples": 5,
        "runs": 5,
        "warmup": 1,
        "impls": ["cpu", "cuda"],
    },
    "final": {
        "widths": ["u8", "u16", "u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p18", "n2p20", "n2p22", "n2p24", "n1000000"],
        "samples": 10,
        "runs": 5,
        "warmup": 1,
        "impls": ["cpu", "cuda"],
    },
}


@dataclass(frozen=True)
class BenchmarkCase:
    impl: str
    width: str
    distribution: str
    count: str
    sample: int


def comma_list(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def default_output_path(mode: str, suffix: str) -> Path:
    return REPO_ROOT / "results" / f"{mode}_{suffix}.csv"


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run radix benchmark sweeps and collect CSV outputs."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    for mode, defaults in DEFAULTS.items():
        sub = subparsers.add_parser(mode, help=f"Run the {mode} benchmark pass")
        sub.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build")
        sub.add_argument("--root", type=Path, default=REPO_ROOT)
        sub.add_argument("--output", type=Path, default=default_output_path(mode, "results"))
        sub.add_argument("--summary", type=Path, default=default_output_path(mode, "summary"))
        sub.add_argument("--runs", type=positive_int, default=defaults["runs"])
        sub.add_argument("--warmup", type=non_negative_int, default=defaults["warmup"])
        sub.add_argument("--samples", type=positive_int, default=defaults["samples"])
        sub.add_argument("--widths", default=",".join(defaults["widths"]))
        sub.add_argument("--distributions", default=",".join(defaults["distributions"]))
        sub.add_argument("--counts", default=",".join(defaults["counts"]))
        sub.add_argument("--impls", default=",".join(defaults["impls"]))

    return parser


def ensure_build(root: Path, build_dir: Path) -> None:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "radix_seq", "radix_cuda", "-j"],
        check=True,
    )


def binary_path(build_dir: Path, impl: str) -> Path:
    if impl == "cpu":
        return build_dir / "radix_seq"
    if impl == "cuda":
        return build_dir / "radix_cuda"
    raise ValueError(f"Unsupported implementation: {impl}")


def build_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    widths = comma_list(args.widths)
    distributions = comma_list(args.distributions)
    counts = comma_list(args.counts)
    impls = comma_list(args.impls)
    samples = range(1, args.samples + 1)

    if not widths:
        raise ValueError("No widths were selected")
    if not distributions:
        raise ValueError("No distributions were selected")
    if not counts:
        raise ValueError("No counts were selected")
    if not impls:
        raise ValueError("No implementations were selected")

    for impl in impls:
        if impl not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported implementation: {impl}")

    return [
        BenchmarkCase(impl, width, distribution, count, sample)
        for width, distribution, count, sample, impl in product(
            widths, distributions, counts, samples, impls
        )
    ]


def parse_row(stdout: str) -> dict[str, str]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Benchmark command produced no output")

    values = [item.strip() for item in lines[-1].split(",")]
    if len(values) != len(RAW_HEADERS):
        raise ValueError(f"Expected {len(RAW_HEADERS)} CSV columns, got {len(values)}: {lines[-1]}")

    return dict(zip(RAW_HEADERS, values))


def run_case(
    root: Path,
    build_dir: Path,
    runs: int,
    warmup: int,
    case: BenchmarkCase,
) -> dict[str, str]:
    cmd = [
        str(binary_path(build_dir, case.impl)),
        "--root",
        str(root),
        "--width",
        case.width,
        "--distribution",
        case.distribution,
        "--count",
        case.count,
        "--sample",
        str(case.sample),
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--compact-csv",
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return parse_row(completed.stdout)


def write_raw_csv(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def safe_speedup(cpu_value: float, cuda_value: float) -> str:
    if cuda_value == 0.0:
        return ""
    return f"{cpu_value / cuda_value:.6f}"


def write_summary_csv(path: Path, rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        key = (row["width"], row["distribution"], row["count"], row["sample"])
        grouped.setdefault(key, {})[row["impl"]] = row

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_HEADERS)
        writer.writeheader()

        for key in sorted(grouped, key=lambda item: (item[0], item[1], item[2], int(item[3]))):
            pair = grouped[key]
            cpu_row = pair.get("cpu")
            cuda_row = pair.get("cuda")
            if cpu_row is None or cuda_row is None:
                continue

            cpu_min = float(cpu_row["min_ms"])
            cpu_median = float(cpu_row["median_ms"])
            cpu_mean = float(cpu_row["mean_ms"])
            cpu_max = float(cpu_row["max_ms"])
            cuda_min = float(cuda_row["min_ms"])
            cuda_median = float(cuda_row["median_ms"])
            cuda_mean = float(cuda_row["mean_ms"])
            cuda_max = float(cuda_row["max_ms"])

            writer.writerow(
                {
                    "width": key[0],
                    "distribution": key[1],
                    "count": key[2],
                    "sample": key[3],
                    "runs": cpu_row["runs"],
                    "warmup": cpu_row["warmup"],
                    "cpu_min_ms": cpu_row["min_ms"],
                    "cpu_median_ms": cpu_row["median_ms"],
                    "cpu_mean_ms": cpu_row["mean_ms"],
                    "cpu_max_ms": cpu_row["max_ms"],
                    "cuda_min_ms": cuda_row["min_ms"],
                    "cuda_median_ms": cuda_row["median_ms"],
                    "cuda_mean_ms": cuda_row["mean_ms"],
                    "cuda_max_ms": cuda_row["max_ms"],
                    "speedup_min": safe_speedup(cpu_min, cuda_min),
                    "speedup_median": safe_speedup(cpu_median, cuda_median),
                    "speedup_mean": safe_speedup(cpu_mean, cuda_mean),
                    "speedup_max": safe_speedup(cpu_max, cuda_max),
                }
            )


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()

    ensure_build(args.root, args.build_dir)

    cases = build_cases(args)
    total = len(cases)
    rows: list[dict[str, str]] = []

    for index, case in enumerate(cases, start=1):
        print(
            f"[{index}/{total}] {case.impl} width={case.width} "
            f"distribution={case.distribution} count={case.count} sample={case.sample}",
            flush=True,
        )
        row = run_case(args.root, args.build_dir, args.runs, args.warmup, case)
        rows.append(row)

    write_raw_csv(args.output, rows)
    write_summary_csv(args.summary, rows)

    print(f"Wrote raw results to {args.output}")
    print(f"Wrote summary to {args.summary}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(f"Benchmark command failed: {' '.join(str(part) for part in exc.cmd)}\n")
        if exc.stdout:
            sys.stdout.write(exc.stdout)
        if exc.stderr:
            sys.stderr.write(exc.stderr)
        raise SystemExit(exc.returncode)
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        raise SystemExit(1)
