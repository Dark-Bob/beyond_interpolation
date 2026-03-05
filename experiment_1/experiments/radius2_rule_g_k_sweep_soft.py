"""
Radius-2 Rule G k-sweep: characterize the performance cliff for a structurally easier rule.

Rule G formula: (left1 XOR (center OR right1)) OR (left2 AND right2)
Output bias: 62.5% (20/32 output 1). Top-level OR makes it decomposable.

Prior testing (out_of_sample_chirp) showed Rule G succeeds up to k=28 (86.3%)
while Rule D fails at k=16. This sweep characterizes the full performance curve
for Rule G and enables direct comparison with the Rule D k-sweep.

k=8 results are read from the radius2_rule_g_k8_soft experiment directory.
All other k values are run fresh here.

Total patterns: 32 (radius-2, 5-bit neighborhoods)
Hidden patterns: always list(range(k)).
New k values x 10 seeds each.
"""

import sys
import os
import json
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import DEFAULT_SEEDS, DEFAULT_NUM_STEPS, DEFAULT_EPOCHS
from data import radius2_rule_g
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results,
)

EXPERIMENT_NAME = 'radius2_rule_g_k_sweep_soft'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

# All k values we want in the final curve
ALL_K_VALUES = [4, 8, 10, 12, 14, 16, 20, 24, 26, 27, 28]

# Existing results from the k=8 baseline experiment
EXISTING_K_DIRECTORIES = {
    8: os.path.join('results', 'radius2_rule_g_k8_soft'),
}

# New k values that need to be run
NEW_K_VALUES = [k for k in ALL_K_VALUES if k not in EXISTING_K_DIRECTORIES]

CONFIG = {
    'rule_function': radius2_rule_g,
    'radius': 2,
    'unroll_mode': 'gumbel',
    'num_steps': DEFAULT_NUM_STEPS,
    'num_epochs': DEFAULT_EPOCHS,
    'seeds': DEFAULT_SEEDS,
    'early_stopping_threshold': 0.99,
}


def create_data_report():
    """Generate data reports for all k values."""
    hidden_pattern_sets = [list(range(k)) for k in NEW_K_VALUES]
    return ExperimentDataReport(
        rule_function=CONFIG['rule_function'],
        radius=CONFIG['radius'],
        hidden_pattern_sets=hidden_pattern_sets,
        num_steps=CONFIG['num_steps'],
    )


def build_runs():
    """Build list of run configurations for all NEW k values."""
    runs = []
    for k in NEW_K_VALUES:
        hidden_patterns = list(range(k))
        for seed in CONFIG['seeds']:
            runs.append({
                'name': f"radius2_rule_g_k{k}_soft_seed{seed}",
                'rule_function': CONFIG['rule_function'],
                'radius': CONFIG['radius'],
                'hidden_patterns': hidden_patterns,
                'seed': seed,
                'unroll_mode': CONFIG['unroll_mode'],
                'num_steps': CONFIG['num_steps'],
                'num_epochs': CONFIG['num_epochs'],
                'early_stopping_threshold': CONFIG['early_stopping_threshold'],
            })
    return runs


def _collect_existing_k_results():
    """Read results from existing experiment directories."""
    existing_results = {}
    for k, directory in EXISTING_K_DIRECTORIES.items():
        if not os.path.exists(directory):
            continue
        results = []
        pattern = os.path.join(directory, '*', 'metrics.json')
        for metrics_path in sorted(glob.glob(pattern)):
            with open(metrics_path) as f:
                result = json.load(f)
                results.append(result)
        if results:
            existing_results[k] = results
    return existing_results


def _group_new_results_by_k(run_outputs):
    """Group new run outputs by their k value (number of hidden patterns)."""
    grouped = {}
    for result in run_outputs:
        if 'error' in result:
            continue
        k = result.get('num_hidden', len(result.get('hidden_patterns', [])))
        if k not in grouped:
            grouped[k] = []
        grouped[k].append(result)
    return grouped


def k_sweep_after_hook(experiment_name, output_dir, once_output, run_outputs):
    """Generate comprehensive k-sweep results combining new and existing data."""
    import numpy as np

    # Collect all results by k
    all_k_results = _collect_existing_k_results()

    # Add new results
    new_by_k = _group_new_results_by_k(run_outputs)
    for k, results in new_by_k.items():
        all_k_results[k] = results

    if not all_k_results:
        return

    # Build summary
    summary = {'experiment': experiment_name, 'k_values': {}}
    md_lines = [
        f"# {experiment_name} Results",
        "",
        "Performance curve for radius-2 Rule G as number of hidden patterns (k) increases.",
        "Rule G: `(left1 XOR (center OR right1)) OR (left2 AND right2)`",
        "Output bias: 62.5% (20/32 output 1). Top-level OR, decomposable structure.",
        "Total patterns: 32. Hidden patterns: list(range(k)).",
        "",
        "## Performance Curve",
        "",
        "| k | Hidden % | Visible | Runs | Mean Holdout | Std | Min | Max | Perfect |",
        "|---|----------|---------|------|-------------|-----|-----|-----|---------|",
    ]

    for k in sorted(all_k_results.keys()):
        results = all_k_results[k]
        holdouts = [r.get('final_holdout_accuracy', 0) for r in results]

        hidden_pct = k / 32 * 100
        visible = 32 - k
        mean_holdout = float(np.mean(holdouts))
        std_holdout = float(np.std(holdouts)) if len(holdouts) > 1 else 0.0
        min_holdout = float(np.min(holdouts))
        max_holdout = float(np.max(holdouts))
        perfect = sum(1 for h in holdouts if h >= 0.999)

        summary['k_values'][k] = {
            'k': k,
            'hidden_pct': hidden_pct,
            'visible': visible,
            'num_runs': len(results),
            'mean_holdout': mean_holdout,
            'std_holdout': std_holdout,
            'min_holdout': min_holdout,
            'max_holdout': max_holdout,
            'perfect_runs': perfect,
        }

        source = " *" if k in EXISTING_K_DIRECTORIES else ""
        md_lines.append(
            f"| {k} | {hidden_pct:.0f}% | {visible} | {len(results)} "
            f"| {mean_holdout:.1%} | {std_holdout:.1%} | {min_holdout:.1%} "
            f"| {max_holdout:.1%} | {perfect}/{len(results)}{source} |"
        )

    md_lines.extend([
        "",
        "\\* = results from existing experiment directory",
        "",
    ])

    # Per-k detail tables for new results only
    for k in sorted(new_by_k.keys()):
        results = new_by_k[k]
        md_lines.extend([
            f"## k={k} — Per-Seed Results",
            "",
            "| Seed | Holdout Acc | Visible Acc | Best Epoch |",
            "|------|-------------|-------------|------------|",
        ])
        for r in sorted(results, key=lambda x: x.get('seed', 0)):
            seed = r.get('seed', '?')
            holdout = r.get('final_holdout_accuracy', 0)
            visible = r.get('final_other_accuracy', 0)
            best_epoch = r.get('best_epoch', '?')
            md_lines.append(f"| {seed} | {holdout:.1%} | {visible:.1%} | {best_epoch} |")
        md_lines.append("")

    # Interpretation
    md_lines.extend([
        "## Interpretation",
        "",
        "Rule G has a top-level OR and decomposable structure, giving it a 62.5% output",
        "bias (vs 50% for Rule D). This structural advantage allows constraint propagation",
        "to succeed at much higher k values. Comparing this curve with Rule D's k-sweep",
        "demonstrates that the performance cliff depends on intrinsic rule complexity,",
        "not just the hiding ratio.",
        "",
        "## Rule G vs Rule D Comparison",
        "",
        "| Property | Rule D | Rule G |",
        "|----------|--------|--------|",
        "| Formula | `left1 XOR ((center OR right1) AND (left2 OR right2))` | `(left1 XOR (center OR right1)) OR (left2 AND right2)` |",
        "| Top-level op | XOR (maximally non-linear) | OR (biased toward 1) |",
        "| Output bias | 50.0% (16/32) | 62.5% (20/32) |",
        "| Decomposable | No (single XOR expression) | Yes (independent AND term) |",
        "",
    ])

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, 'results.md'), 'w') as f:
        f.write('\n'.join(md_lines))

    # Print summary
    print(f"\n{'='*70}")
    print(f"K-SWEEP RESULTS (Radius-2 Rule G)")
    print(f"{'='*70}")
    for k in sorted(all_k_results.keys()):
        s = summary['k_values'][k]
        print(f"  k={k:2d} ({s['hidden_pct']:4.0f}% hidden): "
              f"mean={s['mean_holdout']:.1%} std={s['std_holdout']:.1%} "
              f"perfect={s['perfect_runs']}/{s['num_runs']}")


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
                # Even with no new runs, re-run after hook if we have existing k results
                existing = _collect_existing_k_results()
                if existing:
                    print(f"  {EXPERIMENT_NAME}: registering after hook with existing k results")
                    completed_run_outputs = []
                else:
                    print(f"  {EXPERIMENT_NAME}: no results found, skipping")
                    return
            else:
                print(f"  {EXPERIMENT_NAME}: registering after hook for {len(completed_run_outputs)} completed runs")

    target_runner.add_experiment(
        name=EXPERIMENT_NAME,
        runs=runs,
        output_dir=OUTPUT_DIR,
        once_per_experiment=create_data_report if runs else None,
        after_last_run=k_sweep_after_hook,
        completed_run_outputs=completed_run_outputs,
    )


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    register(runner, rerun=rerun)
    if runner.runs:
        runner.run()
    else:
        print("Nothing to run.")
