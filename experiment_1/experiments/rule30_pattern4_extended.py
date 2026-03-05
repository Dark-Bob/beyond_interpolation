"""
Rule 30 Pattern 4 extended training test.

Pattern 4 (100 -> 1) completely failed in 50-epoch training:
- 9/10 seeds got 0.0% holdout accuracy
- 1/10 seeds got 41.6% (seed 5555)

This tests whether extended training (220 epochs) can learn this pattern.
Uses the SAME seeds as the original to prove it's training duration, not luck.

4 seeds x 1 pattern = 4 runs (quick test)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import EXTENDED_EPOCHS, GUMBEL_ANNEAL_EPOCHS
from data import rule30
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results, default_after_hook,
)

EXPERIMENT_NAME = 'rule30_pattern4_extended'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

# Use same seeds as original experiment to prove it's duration not luck
CONFIG = {
    'rule_function': rule30,
    'radius': 1,
    'unroll_mode': 'gumbel',
    'num_steps': 4,
    'num_epochs': EXTENDED_EPOCHS,
    'gumbel_anneal_epochs': GUMBEL_ANNEAL_EPOCHS,
    'early_stopping_threshold': 0.95,  # Stop when holdout hits 95%
    'seeds': [42, 123, 456, 789],  # Same seeds that got 0% in original
    'hidden_pattern_sets': [[4]],  # Only pattern 4
}


def create_data_report():
    """Generate comprehensive data report for this experiment."""
    return ExperimentDataReport(
        rule_function=CONFIG['rule_function'],
        radius=CONFIG['radius'],
        hidden_pattern_sets=CONFIG['hidden_pattern_sets'],
        num_steps=CONFIG['num_steps'],
    )


def build_runs():
    """Build list of run configurations."""
    runs = []
    for seed in CONFIG['seeds']:
        for hidden_patterns in CONFIG['hidden_pattern_sets']:
            pattern_str = '_'.join(map(str, hidden_patterns))
            runs.append({
                'name': f"rule30_p4_ext_seed{seed}",
                'rule_function': CONFIG['rule_function'],
                'radius': CONFIG['radius'],
                'hidden_patterns': hidden_patterns,
                'seed': seed,
                'unroll_mode': CONFIG['unroll_mode'],
                'num_steps': CONFIG['num_steps'],
                'num_epochs': CONFIG['num_epochs'],
                'gumbel_anneal_epochs': CONFIG['gumbel_anneal_epochs'],
                'early_stopping_threshold': CONFIG['early_stopping_threshold'],
            })
    return runs


def register(target_runner, rerun=False):
    """Register experiment with runner."""
    runs = build_runs()
    completed_run_outputs = None

    if not rerun:
        runs = filter_completed_runs(runs, OUTPUT_DIR)
        if not runs:
            if after_hook_completed(OUTPUT_DIR):
                print(f"  {EXPERIMENT_NAME}: all runs complete, skipping")
                return
            completed_run_outputs = collect_completed_results(OUTPUT_DIR)
            if not completed_run_outputs:
                print(f"  {EXPERIMENT_NAME}: no completed runs found, skipping")
                return
            print(f"  {EXPERIMENT_NAME}: registering after hook for {len(completed_run_outputs)} completed runs")

    target_runner.add_experiment(
        name=EXPERIMENT_NAME,
        runs=runs,
        output_dir=OUTPUT_DIR,
        once_per_experiment=create_data_report,
        after_last_run=default_after_hook,
        completed_run_outputs=completed_run_outputs,
    )


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    register(runner, rerun=rerun)
    if runner.runs:
        runner.run()
    else:
        print("Nothing to run.")
