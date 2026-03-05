"""
Never-Seen vs Indirect Pattern Comparison

Compares model performance on:
- Indirect patterns: masked at loss but appear in training sequences (learned via constraint propagation)
- Never-seen patterns: completely filtered from all training data (should be random guessing)

Tests patterns across two batches:
1. b4=0 patterns (10, 11, 12, 13) - where (left2 AND right2) term is 0
2. b4=1 patterns (16, 17, 24) - where (left2 AND right2) term can be 1

Key findings:
- Pattern 13 shows strongest signature (18% accuracy gap)
- Most other patterns generalize perfectly even when never seen
- Pattern 16 (output=0) fails completely - model has bias toward predicting 1
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parallel_experiment_runner import runner
from helpers import filter_completed_runs, after_hook_completed, collect_completed_results

EXPERIMENT_NAME = 'never_seen_vs_indirect'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

# Test patterns from both batches
NEVER_SEEN_PATTERNS_TO_TEST = [
    # Batch 1: b4=0, all output=0
    10, 11, 12, 13,
    # Batch 2: b4=1, mixed outputs (skip 25 - too slow to generate data)
    16, 17, 24,
]

CONFIG = {
    'indirect_patterns': [0, 1],
    'never_seen_patterns_to_test': NEVER_SEEN_PATTERNS_TO_TEST,
    'target_train_sequences': 20000,
    'target_test_sequences': 2000,
    'max_timestep_filter': 2,
    'num_epochs': 50,
    'seed': 42,
}


def _run_executor(config):
    """Run a single mechanistic signature experiment."""
    from experiments.mechanistic_learning_signature import (
        ExperimentConfig,
        run_single_experiment,
    )
    import torch

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    visible_patterns = [p for p in range(32)
                       if p not in config['indirect_patterns']
                       and p not in config['never_seen_patterns']]

    exp_config = ExperimentConfig(
        indirect_patterns=config['indirect_patterns'],
        never_seen_patterns=config['never_seen_patterns'],
        visible_patterns=visible_patterns,
        seed=config['seed'],
        output_dir=config['output_dir'],
        target_train_sequences=config['target_train_sequences'],
        target_test_sequences=config['target_test_sequences'],
        max_timestep_filter=config['max_timestep_filter'],
    )

    results = run_single_experiment(exp_config, device)
    results['never_seen_pattern'] = config['never_seen_patterns'][0]
    return results


def build_runs():
    """Build list of run configurations - one per never-seen pattern."""
    runs = []
    for never_seen_pattern in CONFIG['never_seen_patterns_to_test']:
        run_output_dir = os.path.join(OUTPUT_DIR, f"mech_sig_pattern{never_seen_pattern}")
        runs.append({
            'name': f"mech_sig_pattern{never_seen_pattern}",
            'output_dir': run_output_dir,
            'indirect_patterns': CONFIG['indirect_patterns'],
            'never_seen_patterns': [never_seen_pattern],
            'target_train_sequences': CONFIG['target_train_sequences'],
            'target_test_sequences': CONFIG['target_test_sequences'],
            'max_timestep_filter': CONFIG['max_timestep_filter'],
            'num_epochs': CONFIG['num_epochs'],
            'seed': CONFIG['seed'],
            '_run_executor': _run_executor,
        })
    return runs


def after_hook(experiment_name, output_dir, once_output, run_outputs):
    """Generate summary comparing all patterns."""
    import json
    import numpy as np
    from experiments.mechanistic_learning_signature import RULE_TABLE

    results_table = []
    for run_output in run_outputs:
        if run_output and 'accuracies' in run_output:
            pattern_id = run_output.get('never_seen_pattern', '?')
            results_table.append({
                'pattern': pattern_id,
                'bits': f"{pattern_id:05b}" if isinstance(pattern_id, int) else '?',
                'true_output': RULE_TABLE.get(pattern_id, '?'),
                'indirect': run_output['accuracies']['indirect'],
                'never_seen': run_output['accuracies']['never_seen'],
                'gap': run_output['accuracies']['indirect'] - run_output['accuracies']['never_seen'],
            })

    # Sort by gap (descending)
    results_table.sort(key=lambda x: x['gap'], reverse=True)

    # Compute aggregate stats
    indirect_accs = [r['indirect'] for r in results_table]
    never_seen_accs = [r['never_seen'] for r in results_table]

    summary = {
        'experiment': experiment_name,
        'num_patterns_tested': len(results_table),
        'results': results_table,
        'aggregate': {
            'indirect_mean': float(np.mean(indirect_accs)),
            'indirect_std': float(np.std(indirect_accs)),
            'never_seen_mean': float(np.mean(never_seen_accs)),
            'never_seen_std': float(np.std(never_seen_accs)),
            'mean_gap': float(np.mean(indirect_accs) - np.mean(never_seen_accs)),
        }
    }

    # Save JSON
    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Generate markdown report
    results_path = os.path.join(output_dir, 'results.md')
    with open(results_path, 'w') as f:
        f.write(f"# {experiment_name}\n\n")
        f.write(f"## Per-Pattern Results\n\n")
        f.write(f"| Pattern | Bits | Output | Indirect | Never-seen | Gap | Signature? |\n")
        f.write(f"|---------|------|--------|----------|------------|-----|------------|\n")
        for r in results_table:
            has_sig = "Yes" if r['gap'] > 0.05 else "No"
            f.write(f"| {r['pattern']} | {r['bits']} | {r['true_output']} | "
                   f"{r['indirect']:.1%} | {r['never_seen']:.1%} | {r['gap']:.1%} | {has_sig} |\n")

        f.write(f"\n## Aggregate\n\n")
        f.write(f"- Indirect: {summary['aggregate']['indirect_mean']:.1%} +/- {summary['aggregate']['indirect_std']:.1%}\n")
        f.write(f"- Never-seen: {summary['aggregate']['never_seen_mean']:.1%} +/- {summary['aggregate']['never_seen_std']:.1%}\n")
        f.write(f"- Mean gap: {summary['aggregate']['mean_gap']:.1%}\n")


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
        after_last_run=after_hook,
        completed_run_outputs=completed_run_outputs,
    )


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    register(runner, rerun=rerun)
    if runner.runs:
        runner.run()
    else:
        print("Nothing to run.")
