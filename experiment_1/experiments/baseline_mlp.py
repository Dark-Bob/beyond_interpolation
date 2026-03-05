"""
MLP baseline: isolates whether attention matters for constraint propagation.

Uses CAMLP (local-neighborhood MLP) instead of CATransformer, with identical:
- Rule: radius-2 Rule D
- Hidden patterns: k=8 (patterns 0-7)
- Unrolling: 4-step Gumbel-sigmoid (soft)
- No-leak masking at all timesteps
- Training: 50 epochs, 10 seeds

CAMLP processes each position using only its local 5-cell neighborhood (radius=2),
with no self-attention and no position embeddings. It is translation-invariant —
the correct inductive bias for CAs.

Key question: Can constraint propagation work through purely local processing
+ multi-step unrolling, or does the transformer's global attention within each
step provide essential information flow?

With radius=2 and 4 unrolling steps, the MLP's effective receptive field is
8 positions in each direction (16 total). The transformer sees all 101 positions
per step.

Comparison target: radius2_rule_d_k8_soft (96.7% mean holdout with transformer)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import DEFAULT_SEEDS, DEFAULT_NUM_STEPS, DEFAULT_EPOCHS
from data import radius2_rule_d
from model_mlp import CAMLP
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results, default_after_hook,
)

EXPERIMENT_NAME = 'baseline_mlp'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': radius2_rule_d,
    'radius': 2,
    'unroll_mode': 'gumbel',
    'num_steps': DEFAULT_NUM_STEPS,
    'num_epochs': DEFAULT_EPOCHS,
    'seeds': DEFAULT_SEEDS,
    'hidden_pattern_sets': [list(range(8))],  # k=8, same as main experiment
    'early_stopping_threshold': 0.99,
    'model_class': CAMLP,
    'model_kwargs': {
        'width': 101,
        'radius': 2,
        'hidden_dim': 128,
        'num_hidden_layers': 3,
        'dropout': 0.1,
    },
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
            runs.append({
                'name': f"baseline_mlp_seed{seed}",
                'rule_function': CONFIG['rule_function'],
                'radius': CONFIG['radius'],
                'hidden_patterns': hidden_patterns,
                'seed': seed,
                'unroll_mode': CONFIG['unroll_mode'],
                'num_steps': CONFIG['num_steps'],
                'num_epochs': CONFIG['num_epochs'],
                'early_stopping_threshold': CONFIG['early_stopping_threshold'],
                'model_class': CONFIG['model_class'],
                'model_kwargs': CONFIG['model_kwargs'],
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
