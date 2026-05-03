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
    "run_label",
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
    "run_label",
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
DEFAULTS = {
    "explore": {
        "widths": ["u8", "u16", "u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p24", "n2p25", "n50000000"],
        "samples": 1,
        "runs": 3,
        "warmup": 1,
        "impls": ["cpu", "cuda", "cub"],
    },
    "stability": {
        "widths": ["u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p24", "n2p25", "n50000000"],
        "samples": 5,
        "runs": 3,
        "warmup": 1,
        "impls": ["cpu", "cuda", "cub"],
    },
    "final": {
        "widths": ["u8", "u16", "u32"],
        "distributions": ["uniform", "nearlySorted", "heavyHitter"],
        "counts": ["n2p24", "n2p25", "n50000000"],
        "samples": 5,
        "runs": 3,
        "warmup": 1,
        "impls": ["cpu", "cuda", "cub"],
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


def default_output_path(mode: str, run_label: str, suffix: str) -> Path:
    return REPO_ROOT / "results" / f"{mode}_{run_label}_{suffix}.csv"


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run radix benchmark sweeps and collect CSV outputs."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    for mode, defaults in DEFAULTS.items():
        sub = subparsers.add_parser(mode, help=f"Run the {mode} benchmark pass")
        sub.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build")
        sub.add_argument("--root", type=Path, default=REPO_ROOT)
        sub.add_argument("--run-label", required=True)
        sub.add_argument("--output", type=Path)
        sub.add_argument("--summary", type=Path)
        sub.add_argument("--runs", type=positive_int, default=defaults["runs"])
        sub.add_argument("--warmup", type=non_negative_int, default=defaults["warmup"])
        sub.add_argument("--samples", type=positive_int, default=defaults["samples"])
        sub.add_argument("--widths", default=",".join(defaults["widths"]))
        sub.add_argument("--distributions", default=",".join(defaults["distributions"]))
        sub.add_argument("--counts", default=",".join(defaults["counts"]))
        sub.add_argument("--impls", default=",".join(defaults["impls"]))

    return parser


def ensure_binaries(build_dir: Path, impls: Iterable[str]) -> None:
    missing: list[str] = []
    for impl in impls:
        binary = binary_path(build_dir, impl)
        if not binary.is_file():
            missing.append(str(binary))

    if missing:
        joined = "\n".join(missing)
        raise ValueError(
            "Missing benchmark binaries. Build them first and rerun bench.py:\n"
            f"{joined}"
        )


def binary_path(build_dir: Path, impl: str) -> Path:
    if impl == "cpu":
        return build_dir / "radix_seq"
    if impl == "cuda":
        return build_dir / "radix_cuda"
    if impl == "cub":
        return build_dir / "radix_cub"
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

    if len(impls) != 1:
        raise ValueError(
            "Per-config benchmark runs require exactly one implementation in --impls"
        )

    for impl in impls:
        if impl not in {"cpu", "cuda", "cub"}:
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

    emitted_headers = RAW_HEADERS[1:]
    values = [item.strip() for item in lines[-1].split(",")]
    if len(values) != len(emitted_headers):
        raise ValueError(
            f"Expected {len(emitted_headers)} CSV columns, got {len(values)}: {lines[-1]}"
        )

    return dict(zip(emitted_headers, values))


def run_case(
    run_label: str,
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
    row = parse_row(completed.stdout)
    row["run_label"] = run_label
    return row


def write_raw_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[dict[str, str]]) -> None:
    width_order = {"u8": 0, "u16": 1, "u32": 2}
    dist_order = {"uniform": 0, "nearlySorted": 1, "heavyHitter": 2}
    count_order = {
        "n2p24": 0,
        "n2p25": 1,
        "n50000000": 2,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_HEADERS)
        writer.writeheader()

        for row in sorted(
            rows,
            key=lambda item: (
                width_order.get(item["width"], 99),
                dist_order.get(item["distribution"], 99),
                count_order.get(item["count"], 99),
                int(item["sample"]),
            ),
        ):
            writer.writerow(
                {
                    "run_label": row["run_label"],
                    "impl": row["impl"],
                    "width": row["width"],
                    "distribution": row["distribution"],
                    "count": row["count"],
                    "sample": row["sample"],
                    "runs": row["runs"],
                    "warmup": row["warmup"],
                    "min_ms": row["min_ms"],
                    "median_ms": row["median_ms"],
                    "mean_ms": row["mean_ms"],
                    "max_ms": row["max_ms"],
                }
            )


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()
    if args.output is None:
        args.output = default_output_path(args.mode, args.run_label, "results")
    if args.summary is None:
        args.summary = default_output_path(args.mode, args.run_label, "summary")

    cases = build_cases(args)
    ensure_binaries(args.build_dir, comma_list(args.impls))
    total = len(cases)
    rows: list[dict[str, str]] = []

    for index, case in enumerate(cases, start=1):
        print(
            f"[{index}/{total}] {case.impl} width={case.width} "
            f"distribution={case.distribution} count={case.count} sample={case.sample}",
            flush=True,
        )
        row = run_case(args.run_label, args.root, args.build_dir, args.runs, args.warmup, case)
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
