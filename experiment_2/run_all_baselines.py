"""
Run baselines for all 49 holdout pairs in parallel, skipping existing results.

Usage:
    python run_all_baselines.py --workers 5     # run with 5 parallel workers
    python run_all_baselines.py --dry-run       # just show what would run
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import ALL_CHAINS, safe_chain_name


def get_existing_baselines():
    """Find holdouts that already have baseline results."""
    done = set()
    for path in glob.glob('results/baselines/baselines_*.json'):
        safe_name = os.path.basename(path).replace('baselines_', '').replace('.json', '')
        done.add(safe_name)
    return done


def run_one(holdout, seed):
    """Run baselines for a single holdout via subprocess."""
    result = subprocess.run(
        [sys.executable, 'baselines.py', '--holdout', holdout, '--seed', str(seed)],
        capture_output=True, text=True,
    )
    return holdout, result.returncode, result.stdout, result.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    holdouts = sorted(set(ALL_CHAINS))
    existing = get_existing_baselines()
    todo = [h for h in holdouts if safe_chain_name(h) not in existing]

    print(f'Total holdouts: {len(holdouts)}')
    print(f'Already done: {len(existing)}')
    print(f'To run: {len(todo)}')

    if args.dry_run:
        for h in todo:
            print(f'  would run: baselines.py --holdout "{h}"')
        return

    if not todo:
        print('All baselines complete.')
        return

    print(f'Running {len(todo)} holdouts with {args.workers} workers...\n')
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, h, args.seed): h for h in todo}
        done_count = 0
        for f in as_completed(futures):
            holdout, rc, stdout, stderr = f.result()
            done_count += 1
            if rc != 0:
                print(f'  [{done_count}/{len(todo)}] FAILED {holdout}: {stderr[-200:]}')
            else:
                # Extract KRR and MLP lines from output
                summary = []
                for line in stdout.split('\n'):
                    if 'Best KRR' in line or 'MLP best holdout' in line:
                        summary.append(line.strip())
                print(f'  [{done_count}/{len(todo)}] {holdout}: {"; ".join(summary)}')

    elapsed = time.time() - t0
    print(f'\nDone in {elapsed/60:.1f} min. Results in results/baselines/')


if __name__ == '__main__':
    main()
