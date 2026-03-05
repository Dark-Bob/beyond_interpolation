"""
Rule 150 with extended training (220 epochs) and early stopping.

Rule 150 formula: left XOR center XOR right (pure 3-way XOR, no shortcuts)

The standard 50-epoch training showed patterns 2 and 5 learnable (2/10 and 1/10
perfect) while patterns 0, 1, 3, 4, 6, 7 completely failed (0/10 perfect).
Extended training demonstrates these 6 patterns ARE learnable given sufficient
epochs — the issue is pattern-dependent convergence speed, not learnability.

Combined with the 50-epoch results for patterns 2 and 5 (10 seeds each),
this gives full 10-seed coverage across all 8 patterns.

6 patterns x 10 seeds = 60 experiment runs.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import DEFAULT_SEEDS, EXTENDED_EPOCHS, GUMBEL_ANNEAL_EPOCHS
from data import rule150
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results, default_after_hook,
)

EXPERIMENT_NAME = 'rule150_soft_extended'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': rule150,
    'radius': 1,
    'unroll_mode': 'gumbel',
    'num_steps': 4,
    'num_epochs': EXTENDED_EPOCHS,
    'gumbel_anneal_epochs': GUMBEL_ANNEAL_EPOCHS,
    'early_stopping_threshold': 0.95,  # Stop when holdout hits 95%
    'seeds': DEFAULT_SEEDS,
    # Patterns that failed at 50 epochs (0/10 perfect)
    # Patterns 2 and 5 already have 10-seed results from rule150_soft
    'hidden_pattern_sets': [[p] for p in [0, 1, 3, 4, 6, 7]],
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
    """Build list of run configurations.

    Order: seeds -> patterns
    This ensures we cover all patterns first before adding more seeds.
    """
    runs = []
    for seed in CONFIG['seeds']:
        for hidden_patterns in CONFIG['hidden_pattern_sets']:
            pattern_str = '_'.join(map(str, hidden_patterns))
            runs.append({
                'name': f"rule150_ext_pattern{pattern_str}_seed{seed}",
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
