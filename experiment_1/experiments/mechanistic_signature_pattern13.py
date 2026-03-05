"""
Mechanistic Signature Experiment - Pattern 13

This experiment tests whether we can distinguish patterns learned via
constraint propagation (indirect) from patterns the model has never seen
(never-seen) using internal model representations.

Key setup:
- Indirect patterns: [0, 1] - masked at loss but appear in sequences
- Never-seen pattern: [13] - completely filtered from all training data
- Visible patterns: [2-31 except 13] - directly supervised

Expected result: Indirect ~99.9%, Never-seen ~82% (17% gap)
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parallel_experiment_runner import runner
from helpers import filter_completed_runs, after_hook_completed, collect_completed_results

EXPERIMENT_NAME = 'mechanistic_signature_pattern13'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'indirect_patterns': [0, 1],
    'never_seen_patterns': [13],
    'target_train_sequences': 20000,
    'target_test_sequences': 2000,
    'max_timestep_filter': 2,
    'num_epochs': 50,
    'seeds': [42, 123, 456, 789],
}


def _run_executor(config):
    """Run a single mechanistic signature experiment."""
    # Import here to avoid circular imports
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
    return results


def build_runs():
    """Build list of run configurations."""
    runs = []
    for seed in CONFIG['seeds']:
        run_output_dir = os.path.join(OUTPUT_DIR, f"mech_sig_p13_seed{seed}")
        runs.append({
            'name': f"mech_sig_p13_seed{seed}",
            'output_dir': run_output_dir,
            'indirect_patterns': CONFIG['indirect_patterns'],
            'never_seen_patterns': CONFIG['never_seen_patterns'],
            'target_train_sequences': CONFIG['target_train_sequences'],
            'target_test_sequences': CONFIG['target_test_sequences'],
            'max_timestep_filter': CONFIG['max_timestep_filter'],
            'num_epochs': CONFIG['num_epochs'],
            'seed': seed,
            '_run_executor': _run_executor,
        })
    return runs


def after_hook(experiment_name, output_dir, once_output, run_outputs):
    """Generate summary after all runs complete."""
    import json
    import numpy as np

    indirect_accs = []
    never_seen_accs = []

    for run_output in run_outputs:
        if run_output and 'accuracies' in run_output:
            indirect_accs.append(run_output['accuracies']['indirect'])
            never_seen_accs.append(run_output['accuracies']['never_seen'])

    summary = {
        'experiment': experiment_name,
        'num_seeds': len(run_outputs),
        'indirect_mean': float(np.mean(indirect_accs)) if indirect_accs else None,
        'indirect_std': float(np.std(indirect_accs)) if indirect_accs else None,
        'never_seen_mean': float(np.mean(never_seen_accs)) if never_seen_accs else None,
        'never_seen_std': float(np.std(never_seen_accs)) if never_seen_accs else None,
        'gap': float(np.mean(indirect_accs) - np.mean(never_seen_accs)) if indirect_accs else None,
    }

    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    results_path = os.path.join(output_dir, 'results.md')
    with open(results_path, 'w') as f:
        f.write(f"# {experiment_name}\n\n")
        f.write(f"## Summary\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Seeds | {summary['num_seeds']} |\n")
        f.write(f"| Indirect | {summary['indirect_mean']:.1%} +/- {summary['indirect_std']:.1%} |\n")
        f.write(f"| Never-seen | {summary['never_seen_mean']:.1%} +/- {summary['never_seen_std']:.1%} |\n")
        f.write(f"| Gap | {summary['gap']:.1%} |\n")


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
