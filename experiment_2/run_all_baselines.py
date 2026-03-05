"""
Run baselines for all 49 holdout pairs (or just those with completed coverage results).

Usage:
    python run_all_baselines.py                    # all 49
    python run_all_baselines.py --completed-only   # only holdouts with coverage results
    python run_all_baselines.py --dry-run           # just show what would run
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

from config import ALL_CHAINS


def get_completed_holdouts():
    """Find holdouts that have at least one coverage result."""
    holdouts = set()
    for path in glob.glob('results/holdout_*_full_familiar/results.json'):
        dirname = os.path.basename(os.path.dirname(path))
        h = dirname.split('holdout_')[1].split('_seed_')[0]
        holdouts.add(h)
    return sorted(holdouts)


def get_existing_baselines():
    """Find holdouts that already have baseline results."""
    done = set()
    for path in glob.glob('results/baselines/baselines_*.json'):
        h = os.path.basename(path).replace('baselines_', '').replace('.json', '')
        done.add(h)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--completed-only', action='store_true',
                        help='Only run for holdouts with coverage results')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.completed_only:
        holdouts = get_completed_holdouts()
    else:
        holdouts = sorted(ALL_CHAINS)

    existing = get_existing_baselines()
    todo = [h for h in holdouts if h not in existing]

    print(f'Total holdouts: {len(holdouts)}')
    print(f'Already done: {len(existing)} ({", ".join(sorted(existing))})')
    print(f'To run: {len(todo)}')

    if args.dry_run:
        for h in todo:
            print(f'  would run: python baselines.py --holdout "{h}" --seed {args.seed}')
        return

    for i, h in enumerate(todo):
        print(f'\n[{i+1}/{len(todo)}] Running baselines for holdout: {h}')
        t0 = time.time()
        result = subprocess.run(
            [sys.executable, 'baselines.py', '--holdout', h, '--seed', str(args.seed)],
            capture_output=True, text=True,
        )
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f'  FAILED ({elapsed:.0f}s): {result.stderr[-200:]}')
        else:
            # Extract summary
            for line in result.stdout.split('\n'):
                if 'KRR best' in line or 'KNN' in line or 'MLP' in line:
                    print(f'  {line.strip()}')
            print(f'  Done in {elapsed:.0f}s')

    print(f'\nAll baselines complete. Results in results/baselines/')


if __name__ == '__main__':
    main()
