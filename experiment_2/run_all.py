#!/usr/bin/env python3
"""
Master script to run all experiments for the balanced symbolic operator benchmark.

Runs training jobs in parallel (one process per seed/holdout/mode combo).

Usage:
    python3 run_all.py                        # Run everything, 4 workers
    python3 run_all.py --workers 6            # More parallelism
    python3 run_all.py --stage train          # Only training
    python3 run_all.py --stage baselines      # Only baselines
    python3 run_all.py --stage interp         # Only mech-interp
    python3 run_all.py --quick                # Quick test (1 seed, 1 holdout, 20 epochs)
"""

import os
import sys
import argparse
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import DEFAULT_HOLDOUTS, DEFAULT_SEEDS, safe_chain_name


def run_single_train(args_tuple):
    """Run a single training job. Returns (desc, returncode, elapsed)."""
    py, holdout, seed, mode_args, common_args, desc = args_tuple
    cmd = [py, "-u", "train.py"] + common_args + ["--holdout", holdout, "--seed", str(seed)] + mode_args
    t0 = time.time()
    logfile = os.path.join(
        common_args[common_args.index("--output_dir") + 1],
        f"log_{safe_chain_name(holdout)}_{seed}_{'_'.join(mode_args) or 'full'}.txt"
    )
    # Set thread limits for CPU workers to prevent contention
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '2'
    env['MKL_NUM_THREADS'] = '2'
    with open(logfile, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                cwd=os.path.dirname(os.path.abspath(__file__)),
                                env=env)
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAIL({result.returncode})"
    print(f"  [{status}] {desc} ({elapsed/60:.1f}min)", flush=True)
    return desc, result.returncode, elapsed


def run_cmd(cmd_args, desc=""):
    """Run a command synchronously."""
    print(f"\n{'='*60}")
    if desc:
        print(f"  {desc}")
    print(f"  $ {' '.join(cmd_args)}")
    print(f"{'='*60}\n", flush=True)
    result = subprocess.run(cmd_args, cwd=os.path.dirname(os.path.abspath(__file__)))
    if result.returncode != 0:
        print(f"\n  FAILED (exit code {result.returncode})")
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "baselines", "interp", "all"], default="all")
    parser.add_argument("--quick", action="store_true", help="Quick test run")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--workers", type=int, default=4,
                        help="Max parallel training jobs")
    args = parser.parse_args()

    base_dir = args.output_dir
    os.makedirs(base_dir, exist_ok=True)

    start = time.time()
    py = sys.executable

    if args.quick:
        epochs = "20"
        holdouts = ["^|"]
        seeds = [42]
        train_per_chain = "500"
        test_per_chain = "100"
    else:
        epochs = "150"
        holdouts = DEFAULT_HOLDOUTS
        seeds = DEFAULT_SEEDS
        train_per_chain = "3000"
        test_per_chain = "500"

    common_args = [
        "--epochs", epochs,
        "--num_train_per_chain", train_per_chain,
        "--num_test_per_chain", test_per_chain,
        "--output_dir", base_dir,
    ]

    # Use MPS (Apple Silicon GPU) for all workers
    common_args += ["--device", "mps"]

    # ---- Stage 1: Training (parallel) ----
    if args.stage in ("train", "all"):
        print("\n" + "#"*60)
        print("# STAGE 1: TRANSFORMER TRAINING (parallel)")
        print("#"*60)

        # Build job list: (holdout, seed, mode_args, description)
        modes = [
            ([], "full_familiar"),
            (["--opaque"], "full_opaque"),
            (["--label_only"], "label_only_familiar"),
        ]

        jobs = []
        for holdout in holdouts:
            for seed in seeds:
                for mode_args, mode_name in modes:
                    # Skip if already done
                    out_dir = os.path.join(base_dir, f"holdout_{safe_chain_name(holdout)}_seed_{seed}_{mode_name}")
                    if os.path.exists(os.path.join(out_dir, "results.json")):
                        print(f"  [SKIP] {holdout} seed={seed} {mode_name} (already done)")
                        continue
                    desc = f"{holdout} seed={seed} {mode_name}"
                    jobs.append((py, holdout, seed, mode_args, common_args, desc))

        if jobs:
            print(f"\n  {len(jobs)} jobs to run with {args.workers} workers\n")
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_single_train, job): job[-1] for job in jobs}
                failed = []
                for future in as_completed(futures):
                    desc, rc, elapsed = future.result()
                    if rc != 0:
                        failed.append(desc)

            if failed:
                print(f"\n  WARNING: {len(failed)} jobs failed:")
                for f in failed:
                    print(f"    {f}")
        else:
            print("  All training jobs already complete.")

    # ---- Stage 2: Baselines ----
    if args.stage in ("baselines", "all"):
        print("\n" + "#"*60)
        print("# STAGE 2: BASELINES")
        print("#"*60)

        baseline_args = [
            "--num_train_per_chain", train_per_chain,
            "--num_test_per_chain", test_per_chain,
            "--output_dir", f"{base_dir}/baselines",
        ]
        if args.quick:
            baseline_args += ["--holdout", "^|"]

        run_cmd([py, "baselines.py"] + baseline_args, "All baselines")

    # ---- Stage 3: Mechanistic Interpretability ----
    if args.stage in ("interp", "all"):
        print("\n" + "#"*60)
        print("# STAGE 3: MECHANISTIC INTERPRETABILITY")
        print("#"*60)

        for holdout in holdouts:
            seed = seeds[0]
            model_dir = os.path.join(base_dir, f"holdout_{safe_chain_name(holdout)}_seed_{seed}_full_familiar")
            opaque_dir = os.path.join(base_dir, f"holdout_{safe_chain_name(holdout)}_seed_{seed}_full_opaque")

            if not os.path.exists(os.path.join(model_dir, "best_model.pt")):
                print(f"  Skipping interp for {holdout}: no model found at {model_dir}")
                continue

            interp_cmd = [
                py, "mech_interp.py",
                "--model_dir", model_dir,
                "--holdout", holdout,
                "--seed", str(seed),
            ]
            if os.path.exists(os.path.join(opaque_dir, "best_model.pt")):
                interp_cmd += ["--opaque_model_dir", opaque_dir]

            run_cmd(interp_cmd, f"Mech-interp for holdout={holdout}")

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL DONE in {elapsed/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
