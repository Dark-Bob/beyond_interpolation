"""
Coverage study: run all 49 operator-pair holdouts under full-familiar condition.

Usage:
    python3 run_coverage.py --workers 5 --epochs 80
"""

import os
import sys
import json
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from config import ALL_CHAINS, DEFAULT_SEEDS, safe_chain_name


def run_single(holdout, seed, epochs, output_dir):
    """Run a single training job. Returns (holdout, seed, success, message)."""
    # Check if already done
    run_dir = os.path.join(output_dir, f"holdout_{safe_chain_name(holdout)}_seed_{seed}_full_familiar")
    results_file = os.path.join(run_dir, "results.json")
    if os.path.exists(results_file):
        with open(results_file) as f:
            d = json.load(f)
        return (holdout, seed, True, f"SKIP (exists, best={d['best_holdout_accuracy']:.1%})")

    cmd = [
        sys.executable, "train.py",
        "--holdout", holdout,
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--output_dir", output_dir,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        if result.returncode == 0 and os.path.exists(results_file):
            with open(results_file) as f:
                d = json.load(f)
            return (holdout, seed, True, f"OK best={d['best_holdout_accuracy']:.1%}")
        else:
            return (holdout, seed, False, f"FAIL: {result.stderr[-200:] if result.stderr else 'no stderr'}")
    except subprocess.TimeoutExpired:
        return (holdout, seed, False, "TIMEOUT")
    except Exception as e:
        return (holdout, seed, False, f"ERROR: {e}")


def main():
    parser = argparse.ArgumentParser(description="Coverage study: all 49 holdouts")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    # Build job list: all 49 chains × all seeds
    jobs = []
    for chain in ALL_CHAINS:
        for seed in args.seeds:
            jobs.append((chain, seed))

    print(f"Coverage study: {len(jobs)} total jobs ({len(ALL_CHAINS)} holdouts × {len(args.seeds)} seeds)")
    print(f"Epochs: {args.epochs}, Workers: {args.workers}")

    # Count existing
    existing = sum(1 for h, s in jobs
                   if os.path.exists(os.path.join(args.output_dir, f"holdout_{safe_chain_name(h)}_seed_{s}_full_familiar", "results.json")))
    print(f"Already completed: {existing}, Remaining: {len(jobs) - existing}")
    print("=" * 60)

    completed = 0
    failed = 0
    skipped = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_single, h, s, args.epochs, args.output_dir): (h, s)
            for h, s in jobs
        }
        for future in as_completed(futures):
            holdout, seed = futures[future]
            try:
                h, s, success, msg = future.result()
                if "SKIP" in msg:
                    skipped += 1
                elif success:
                    completed += 1
                else:
                    failed += 1
                done = completed + failed + skipped
                print(f"[{done}/{len(jobs)}] {h} seed={s}: {msg}")
            except Exception as e:
                failed += 1
                done = completed + failed + skipped
                print(f"[{done}/{len(jobs)}] {holdout} seed={seed}: EXCEPTION: {e}")

    print("=" * 60)
    print(f"Done. Completed: {completed}, Skipped: {skipped}, Failed: {failed}")


if __name__ == "__main__":
    main()
