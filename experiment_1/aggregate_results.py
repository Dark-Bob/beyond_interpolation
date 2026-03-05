"""
Aggregate results from existing metrics.json files.

Use this to generate summary results when the after_hook hasn't run yet.
"""

import json
import os
from collections import defaultdict
from glob import glob


def aggregate_results(results_dir='results'):
    """Aggregate all metrics.json files into a summary."""
    metrics_files = glob(os.path.join(results_dir, '**/metrics.json'), recursive=True)

    print(f"Found {len(metrics_files)} completed runs\n")

    # Group by experiment (based on naming pattern)
    experiments = defaultdict(list)

    for metrics_path in sorted(metrics_files):
        with open(metrics_path) as f:
            data = json.load(f)

        # Extract experiment name from run name
        run_name = data.get('name', os.path.basename(os.path.dirname(metrics_path)))

        # Determine experiment type
        if 'knn' in run_name.lower():
            exp_name = 'knn_baseline'
        elif 'rule30_soft' in run_name or (data.get('rule_function') == 'rule30' and data.get('unroll_mode') == 'gumbel'):
            exp_name = 'rule30_soft'
        elif 'rule30_hard' in run_name or (data.get('rule_function') == 'rule30' and data.get('unroll_mode') == 'ste'):
            exp_name = 'rule30_hard'
        elif 'rule150' in run_name or data.get('rule_function') == 'rule150':
            exp_name = 'rule150_soft'
        elif 'rule106' in run_name or data.get('rule_function') == 'rule106':
            exp_name = 'rule106_soft'
        elif 'radius2' in run_name:
            exp_name = 'radius2'
        else:
            exp_name = 'other'

        experiments[exp_name].append(data)

    # Print summary per experiment
    for exp_name, runs in sorted(experiments.items()):
        print(f"{'='*60}")
        print(f"EXPERIMENT: {exp_name}")
        print(f"{'='*60}")
        print(f"Runs: {len(runs)}")

        # Group by pattern
        by_pattern = defaultdict(list)
        for run in runs:
            pattern = tuple(run.get('hidden_patterns', []))
            by_pattern[pattern].append(run)

        print(f"\n| Pattern | Seeds | Holdout Acc | Visible Acc |")
        print(f"|---------|-------|-------------|-------------|")

        for pattern, pattern_runs in sorted(by_pattern.items()):
            holdout_accs = [r.get('best_holdout_accuracy', 0) for r in pattern_runs]
            visible_accs = [r.get('final_other_accuracy', 0) for r in pattern_runs]

            avg_holdout = sum(holdout_accs) / len(holdout_accs) if holdout_accs else 0
            avg_visible = sum(visible_accs) / len(visible_accs) if visible_accs else 0

            print(f"| {list(pattern)} | {len(pattern_runs)} | {avg_holdout:.1%} | {avg_visible:.1%} |")

        print()

    # Save aggregated JSON
    output_path = os.path.join(results_dir, 'aggregated_results.json')
    aggregated = {
        'total_runs': len(metrics_files),
        'experiments': {
            name: {
                'num_runs': len(runs),
                'runs': runs
            }
            for name, runs in experiments.items()
        }
    }

    with open(output_path, 'w') as f:
        json.dump(aggregated, f, indent=2)

    print(f"Full results saved to: {output_path}")


if __name__ == '__main__':
    aggregate_results()
