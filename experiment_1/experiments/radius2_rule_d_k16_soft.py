"""
Radius-2 Rule D with k=16 hidden patterns, soft (Gumbel) unrolling, 10 seeds.

Rule D formula: left1 XOR ((center OR right1) AND (left2 OR right2))
Wolfram code: 0x03FC57A8 = 66,869,160
Hidden patterns: 0-15 (the 16 patterns where left2=0 or left1=0)

This tests whether constraint propagation scales when half the patterns are hidden.

1 pattern set x 10 seeds = 10 experiment runs.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import DEFAULT_SEEDS, DEFAULT_NUM_STEPS, DEFAULT_EPOCHS
from data import radius2_rule_d
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results, default_after_hook,
)

EXPERIMENT_NAME = 'radius2_rule_d_k16_soft'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': radius2_rule_d,
    'radius': 2,
    'unroll_mode': 'gumbel',
    'num_steps': DEFAULT_NUM_STEPS,
    'num_epochs': DEFAULT_EPOCHS,
    'seeds': DEFAULT_SEEDS,
    'hidden_pattern_sets': [list(range(16))],  # Patterns 0-15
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
            runs.append({
                'name': f"radius2_rule_d_k16_soft_seed{seed}",
                'rule_function': CONFIG['rule_function'],
                'radius': CONFIG['radius'],
                'hidden_patterns': hidden_patterns,
                'seed': seed,
                'unroll_mode': CONFIG['unroll_mode'],
                'num_steps': CONFIG['num_steps'],
                'num_epochs': CONFIG['num_epochs'],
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
