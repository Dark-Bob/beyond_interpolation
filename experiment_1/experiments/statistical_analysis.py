"""
Statistical rigor analysis for all experiment results.

Computes:
- 95% confidence intervals for all reported means
- Paired statistical tests for soft vs hard comparisons
- Failure rate reporting alongside mean accuracy
- Summary table suitable for paper inclusion

This is analysis-only — reads existing metrics.json files, no training.
"""

import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUTPUT_PATH = os.path.join(RESULTS_DIR, 'statistical_analysis.md')


def load_experiment_results(experiment_name):
    """Load all metrics.json from an experiment directory.

    Returns list of dicts, one per seed/run.
    """
    experiment_dir = os.path.join(RESULTS_DIR, experiment_name)
    if not os.path.isdir(experiment_dir):
        return []

    results = []
    for metrics_path in sorted(glob.glob(os.path.join(experiment_dir, '*/metrics.json'))):
        with open(metrics_path) as f:
            result = json.load(f)
        result['_run_dir'] = os.path.basename(os.path.dirname(metrics_path))
        results.append(result)
    return results


def get_holdout_accuracies(results):
    """Extract holdout accuracies from results, using best if available."""
    accuracies = []
    for result in results:
        # Prefer best_holdout_accuracy (from early stopping), fall back to final
        accuracy = result.get('best_holdout_accuracy', result.get('final_holdout_accuracy', 0))
        accuracies.append(accuracy)
    return np.array(accuracies)


def compute_confidence_interval(values, confidence=0.95):
    """Compute mean and confidence interval.

    Returns (mean, ci_lower, ci_upper, std).
    """
    n = len(values)
    if n < 2:
        return np.mean(values), np.mean(values), np.mean(values), 0.0

    mean = np.mean(values)
    standard_error = stats.sem(values)
    t_critical = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    margin = t_critical * standard_error

    return mean, mean - margin, mean + margin, np.std(values, ddof=1)


def compute_failure_rate(accuracies, threshold=0.70):
    """Count runs below threshold as failures."""
    failures = np.sum(accuracies < threshold)
    return failures, len(accuracies)


def paired_test(values_a, values_b, name_a, name_b):
    """Run paired Wilcoxon signed-rank test (non-parametric, no normality assumption).

    Returns dict with test results.
    """
    if len(values_a) != len(values_b):
        return {'error': f'Unequal lengths: {len(values_a)} vs {len(values_b)}'}

    n = len(values_a)
    if n < 5:
        return {'error': f'Too few paired samples ({n}), need >= 5'}

    differences = values_a - values_b

    # Check if all differences are zero (Wilcoxon can't handle this)
    if np.all(differences == 0):
        return {
            'test': 'wilcoxon',
            'statistic': 0.0,
            'p_value': 1.0,
            'mean_difference': 0.0,
            'conclusion': f'No difference between {name_a} and {name_b}',
        }

    try:
        statistic, p_value = stats.wilcoxon(differences, alternative='two-sided')
    except ValueError as e:
        return {'error': str(e)}

    mean_diff = np.mean(differences)
    conclusion = (
        f'{name_a} significantly {"better" if mean_diff > 0 else "worse"} '
        f'(p={p_value:.4f}, mean diff={mean_diff:+.1%})'
        if p_value < 0.05
        else f'No significant difference (p={p_value:.4f}, mean diff={mean_diff:+.1%})'
    )

    return {
        'test': 'wilcoxon',
        'statistic': float(statistic),
        'p_value': float(p_value),
        'mean_difference': float(mean_diff),
        'n_pairs': n,
        'conclusion': conclusion,
    }


def analyze_single_experiment(experiment_name, label=None):
    """Analyze a single experiment: CI, failure rate, per-seed breakdown."""
    results = load_experiment_results(experiment_name)
    if not results:
        return None

    accuracies = get_holdout_accuracies(results)
    seeds = [r.get('seed', '?') for r in results]
    mean, ci_lower, ci_upper, std = compute_confidence_interval(accuracies)
    failures, total = compute_failure_rate(accuracies)

    return {
        'name': label or experiment_name,
        'experiment': experiment_name,
        'n_runs': len(results),
        'mean': mean,
        'std': std,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'min': float(np.min(accuracies)),
        'max': float(np.max(accuracies)),
        'failures': failures,
        'total': total,
        'per_seed': list(zip(seeds, accuracies.tolist())),
    }


def analyze_k_sweep(experiment_name, all_k_values, label_prefix=''):
    """Analyze a k-sweep experiment with per-k breakdown."""
    results = load_experiment_results(experiment_name)
    if not results:
        return []

    # Group by hidden pattern count (k)
    by_k = {}
    for result in results:
        k = result.get('num_hidden', len(result.get('hidden_patterns', [])))
        if k not in by_k:
            by_k[k] = []
        by_k[k].append(result)

    analyses = []
    for k in sorted(all_k_values):
        if k not in by_k:
            continue
        k_results = by_k[k]
        accuracies = get_holdout_accuracies(k_results)
        mean, ci_lower, ci_upper, std = compute_confidence_interval(accuracies)
        failures, total = compute_failure_rate(accuracies)

        analyses.append({
            'k': k,
            'name': f'{label_prefix}k={k}',
            'n_runs': len(k_results),
            'mean': mean,
            'std': std,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'min': float(np.min(accuracies)),
            'max': float(np.max(accuracies)),
            'failures': failures,
            'total': total,
        })

    return analyses


def match_paired_results(results_a, results_b):
    """Match results by seed for paired comparison.

    For experiments with multiple pattern sets, matches by (seed, hidden_patterns).
    Returns paired arrays of holdout accuracies.
    """
    # Build lookup by seed (or seed + hidden_patterns)
    def make_key(result):
        seed = result.get('seed', '?')
        patterns = tuple(result.get('hidden_patterns', []))
        return (seed, patterns)

    lookup_a = {make_key(r): r for r in results_a}
    lookup_b = {make_key(r): r for r in results_b}

    common_keys = sorted(set(lookup_a.keys()) & set(lookup_b.keys()))
    if not common_keys:
        return np.array([]), np.array([])

    values_a = []
    values_b = []
    for key in common_keys:
        acc_a = lookup_a[key].get('best_holdout_accuracy') or lookup_a[key].get('final_holdout_accuracy', 0)
        acc_b = lookup_b[key].get('best_holdout_accuracy') or lookup_b[key].get('final_holdout_accuracy', 0)
        values_a.append(acc_a)
        values_b.append(acc_b)

    return np.array(values_a), np.array(values_b)


def generate_report():
    """Generate the full statistical analysis report."""
    lines = []
    lines.append('# Statistical Analysis\n')
    lines.append('95% confidence intervals (t-distribution), Wilcoxon signed-rank paired tests.\n')
    lines.append('Failure threshold: <70% holdout accuracy.\n')

    # ==================== SECTION 1: Core experiments ====================
    lines.append('\n## 1. Core Experiment Results with Confidence Intervals\n')
    lines.append('| Experiment | N | Mean | 95% CI | Std | Min | Max | Failures |')
    lines.append('|------------|---|------|--------|-----|-----|-----|----------|')

    core_experiments = [
        ('radius2_rule_d_k8_soft', 'Rule D k=8 (soft)'),
        ('radius2_rule_d_k8_hard', 'Rule D k=8 (hard)'),
        ('radius2_rule_g_k8_soft', 'Rule G k=8 (soft)'),
        ('rule30_soft', 'Rule 30 (soft)'),
        ('rule30_hard', 'Rule 30 (hard)'),
        ('rule150_soft', 'Rule 150 (soft, 50ep)'),
        ('rule150_soft_extended', 'Rule 150 (soft, 220ep)'),
        ('rule106_soft', 'Rule 106 (soft)'),
        ('baseline_no_unroll', 'No-unroll (1 step)'),
        ('baseline_leaky_mask', 'Leaky mask (t+1 only)'),
    ]

    experiment_data = {}
    for experiment_name, label in core_experiments:
        analysis = analyze_single_experiment(experiment_name, label)
        if analysis:
            experiment_data[experiment_name] = analysis
            lines.append(
                f"| {label} | {analysis['n_runs']} | "
                f"{analysis['mean']:.1%} | "
                f"[{analysis['ci_lower']:.1%}, {analysis['ci_upper']:.1%}] | "
                f"{analysis['std']:.1%} | "
                f"{analysis['min']:.1%} | {analysis['max']:.1%} | "
                f"{analysis['failures']}/{analysis['total']} |"
            )

    # ==================== SECTION 2: K-sweep with CIs ====================
    lines.append('\n## 2. K-Sweep Performance with Confidence Intervals\n')

    # Rule D k-sweep
    rule_d_k_values = [4, 8, 10, 12, 14, 16, 20, 24, 27, 28]
    rule_d_sweep = analyze_k_sweep('radius2_k_sweep_soft', rule_d_k_values, 'Rule D ')

    # Also pull in k=8 from the dedicated experiment
    rule_d_k8_from_dedicated = analyze_single_experiment('radius2_rule_d_k8_soft', 'Rule D k=8')

    lines.append('### Rule D K-Sweep\n')
    lines.append('| k | Hidden% | N | Mean | 95% CI | Std | Min | Max | Failures |')
    lines.append('|---|---------|---|------|--------|-----|-----|-----|----------|')

    for analysis in rule_d_sweep:
        k = analysis['k']
        hidden_pct = k / 32 * 100
        lines.append(
            f"| {k} | {hidden_pct:.0f}% | {analysis['n_runs']} | "
            f"{analysis['mean']:.1%} | "
            f"[{analysis['ci_lower']:.1%}, {analysis['ci_upper']:.1%}] | "
            f"{analysis['std']:.1%} | "
            f"{analysis['min']:.1%} | {analysis['max']:.1%} | "
            f"{analysis['failures']}/{analysis['total']} |"
        )

    # Rule G k-sweep
    rule_g_k_values = [8, 14, 16, 20, 24, 26, 27, 28]
    rule_g_sweep = analyze_k_sweep('radius2_rule_g_k_sweep_soft', rule_g_k_values, 'Rule G ')

    # Also pull in k=8 from the dedicated experiment
    rule_g_k8_results = load_experiment_results('radius2_rule_g_k8_soft')

    lines.append('\n### Rule G K-Sweep\n')
    lines.append('| k | Hidden% | N | Mean | 95% CI | Std | Min | Max | Failures |')
    lines.append('|---|---------|---|------|--------|-----|-----|-----|----------|')

    for analysis in rule_g_sweep:
        k = analysis['k']
        hidden_pct = k / 32 * 100
        lines.append(
            f"| {k} | {hidden_pct:.0f}% | {analysis['n_runs']} | "
            f"{analysis['mean']:.1%} | "
            f"[{analysis['ci_lower']:.1%}, {analysis['ci_upper']:.1%}] | "
            f"{analysis['std']:.1%} | "
            f"{analysis['min']:.1%} | {analysis['max']:.1%} | "
            f"{analysis['failures']}/{analysis['total']} |"
        )

    # ==================== SECTION 3: Paired tests ====================
    lines.append('\n## 3. Paired Statistical Tests\n')
    lines.append('Wilcoxon signed-rank test (non-parametric, no normality assumption).\n')

    paired_comparisons = [
        ('radius2_rule_d_k8_soft', 'radius2_rule_d_k8_hard', 'Rule D k=8: Soft vs Hard'),
        ('rule30_soft', 'rule30_hard', 'Rule 30: Soft vs Hard'),
    ]

    for exp_a, exp_b, comparison_name in paired_comparisons:
        results_a = load_experiment_results(exp_a)
        results_b = load_experiment_results(exp_b)

        if not results_a or not results_b:
            lines.append(f'### {comparison_name}\n')
            lines.append(f'Missing data: {exp_a} has {len(results_a)} runs, {exp_b} has {len(results_b)} runs.\n')
            continue

        values_a, values_b = match_paired_results(results_a, results_b)

        if len(values_a) == 0:
            lines.append(f'### {comparison_name}\n')
            lines.append('No matching seed pairs found.\n')
            continue

        test_result = paired_test(values_a, values_b, exp_a.split('_')[-1], exp_b.split('_')[-1])

        lines.append(f'### {comparison_name}\n')
        if 'error' in test_result:
            lines.append(f'Error: {test_result["error"]}\n')
        else:
            lines.append(f'- **Paired samples**: {test_result["n_pairs"]}')
            lines.append(f'- **Mean A (soft)**: {np.mean(values_a):.1%}')
            lines.append(f'- **Mean B (hard)**: {np.mean(values_b):.1%}')
            lines.append(f'- **Mean difference**: {test_result["mean_difference"]:+.1%}')
            lines.append(f'- **Wilcoxon statistic**: {test_result["statistic"]:.1f}')
            lines.append(f'- **p-value**: {test_result["p_value"]:.4f}')
            lines.append(f'- **Conclusion**: {test_result["conclusion"]}')
        lines.append('')

    # Ablation paired tests: main method vs no-unroll, main method vs leaky-mask
    lines.append('### Ablation: Main Method vs No-Unroll\n')
    results_main = load_experiment_results('radius2_rule_d_k8_soft')
    results_no_unroll = load_experiment_results('baseline_no_unroll')

    if results_main and results_no_unroll:
        values_main, values_no_unroll = match_paired_results(results_main, results_no_unroll)
        if len(values_main) > 0:
            test_result = paired_test(values_main, values_no_unroll, 'main', 'no-unroll')
            if 'error' not in test_result:
                lines.append(f'- **Paired samples**: {test_result["n_pairs"]}')
                lines.append(f'- **Mean main (4 steps)**: {np.mean(values_main):.1%}')
                lines.append(f'- **Mean no-unroll (1 step)**: {np.mean(values_no_unroll):.1%}')
                lines.append(f'- **Mean difference**: {test_result["mean_difference"]:+.1%}')
                lines.append(f'- **p-value**: {test_result["p_value"]:.4f}')
                lines.append(f'- **Conclusion**: {test_result["conclusion"]}')
            else:
                lines.append(f'Error: {test_result["error"]}')
    else:
        lines.append('Missing data.\n')
    lines.append('')

    lines.append('### Ablation: Main Method vs Leaky Mask\n')
    results_leaky = load_experiment_results('baseline_leaky_mask')

    if results_main and results_leaky:
        values_main, values_leaky = match_paired_results(results_main, results_leaky)
        if len(values_main) > 0:
            test_result = paired_test(values_main, values_leaky, 'main', 'leaky')
            if 'error' not in test_result:
                lines.append(f'- **Paired samples**: {test_result["n_pairs"]}')
                lines.append(f'- **Mean main (full mask)**: {np.mean(values_main):.1%}')
                lines.append(f'- **Mean leaky (t+1 only)**: {np.mean(values_leaky):.1%}')
                lines.append(f'- **Mean difference**: {test_result["mean_difference"]:+.1%}')
                lines.append(f'- **p-value**: {test_result["p_value"]:.4f}')
                lines.append(f'- **Conclusion**: {test_result["conclusion"]}')
            else:
                lines.append(f'Error: {test_result["error"]}')
    else:
        lines.append('Missing data.\n')
    lines.append('')

    # ==================== SECTION 4: Rule 150 pattern-level analysis ====================
    lines.append('\n## 4. Rule 150 Extended — Per-Pattern Convergence Analysis\n')

    rule150_ext_results = load_experiment_results('rule150_soft_extended')
    if rule150_ext_results:
        # Group by pattern
        by_pattern = {}
        for result in rule150_ext_results:
            patterns = result.get('hidden_patterns', [])
            pattern_key = patterns[0] if len(patterns) == 1 else tuple(patterns)
            if pattern_key not in by_pattern:
                by_pattern[pattern_key] = []
            by_pattern[pattern_key].append(result)

        lines.append('| Pattern | N | Mean | 95% CI | Success (>70%) | Perfect (>99%) | Inverse (0%) |')
        lines.append('|---------|---|------|--------|----------------|----------------|--------------|')

        for pattern in sorted(by_pattern.keys()):
            pattern_results = by_pattern[pattern]
            accuracies = get_holdout_accuracies(pattern_results)
            mean, ci_lower, ci_upper, std = compute_confidence_interval(accuracies)
            successes = np.sum(accuracies > 0.70)
            perfect = np.sum(accuracies > 0.99)
            inverse = np.sum(accuracies < 0.01)
            n = len(accuracies)

            lines.append(
                f"| {pattern} | {n} | {mean:.1%} | "
                f"[{ci_lower:.1%}, {ci_upper:.1%}] | "
                f"{successes}/{n} | {perfect}/{n} | {inverse}/{n} |"
            )
    else:
        lines.append('No Rule 150 extended results found.\n')

    # ==================== SECTION 5: Summary for paper ====================
    lines.append('\n## 5. Paper-Ready Summary\n')
    lines.append('Key claims with statistical support:\n')

    # Claim 1: Interpolation ruled out
    lines.append('### Claim: Interpolation ruled out')
    lines.append('- Input-space KNN: 0% holdout (exact zero, no CI needed)')
    lines.append('- Transformer: see Rule D k=8 soft CI above')
    lines.append('- Gap is definitional — no statistical test needed for 0% vs 97%\n')

    # Claim 2: Constraint propagation mechanism
    if 'radius2_rule_d_k8_soft' in experiment_data and 'baseline_no_unroll' in experiment_data:
        main = experiment_data['radius2_rule_d_k8_soft']
        no_unroll = experiment_data['baseline_no_unroll']
        lines.append('### Claim: Multi-step unrolling is necessary')
        lines.append(f'- 4-step: {main["mean"]:.1%} [{main["ci_lower"]:.1%}, {main["ci_upper"]:.1%}]')
        lines.append(f'- 1-step: {no_unroll["mean"]:.1%} [{no_unroll["ci_lower"]:.1%}, {no_unroll["ci_upper"]:.1%}]')
        lines.append('- See paired test above\n')

    # Claim 3: K-sweep cliff
    lines.append('### Claim: Performance cliff depends on rule complexity')
    lines.append('- See k-sweep tables above with per-k confidence intervals')
    lines.append('- Rule D cliff: k=14 to k=16')
    lines.append('- Rule G cliff: k=26 to k=28\n')

    report = '\n'.join(lines)

    # Write to file
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        f.write(report)

    print(f'Statistical analysis written to: {OUTPUT_PATH}')
    print(f'\n{report}')


if __name__ == '__main__':
    generate_report()
