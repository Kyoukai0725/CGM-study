"""Run CGMacros external validation (+ optional Glucotypes Gen1–3 benchmark)."""
from __future__ import annotations

import argparse

from .cgmacros_benchmark import run_cgmacros_benchmark
from .cgmacros_csd import run_cgmacros_csd
from .cgmacros_ogtt import run_cgmacros_ogtt
from .glucotypes_benchmark import run_glucotypes_benchmark


def main() -> None:
    p = argparse.ArgumentParser(description="External validation / generation benchmarks")
    p.add_argument("--skip-glucotypes", action="store_true", help="Skip Glucotypes Gen1–3 AUC")
    p.add_argument("--only-glucotypes", action="store_true", help="Only Glucotypes Gen1–3 AUC")
    args = p.parse_args()

    if args.only_glucotypes:
        print("=== Glucotypes three-generation benchmark ===")
        run_glucotypes_benchmark(save=True)
        return

    print("=== 1/3 CGMacros CSD triad ===")
    run_cgmacros_csd(save=True)
    print("=== 2/3 CGMacros OGTT-2h ROC ===")
    run_cgmacros_ogtt(save=True)
    print("=== 3/3 CGMacros Gen1–3 benchmark ===")
    run_cgmacros_benchmark(save=True)
    if not args.skip_glucotypes:
        print("=== Glucotypes three-generation benchmark ===")
        run_glucotypes_benchmark(save=True)
    print("Done.")


if __name__ == "__main__":
    main()
