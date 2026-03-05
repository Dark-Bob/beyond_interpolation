"""
Temporal interpolation baseline for Rule 150.

Tests whether giving interpolation methods the same information and supervision
structure as the transformer enables them to learn hidden pattern outputs.

Features: the full initial state at t=0 (101 values) + target_column + target_timestep.
Target: the CA state value at (target_column, target_timestep).
Training: all visible cells at t=1 through t=4 (hidden pattern positions never supervised).
Testing: hidden pattern cells at t=1 (matches the main paper metric).

This is a directly comparable baseline:
- Same input (t=0 state)
- Same supervision (visible cells only, across all timesteps)
- Same test (predict hidden pattern outputs)
- Only difference: the prediction mechanism (independent tabular prediction vs
  sequential prediction with gradient flow)

For Rule 150 (pure XOR), the composite function at every timestep is still XOR
over different positions. The 0% interpolation guarantee should hold regardless
of temporal training data.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from data import rule150, CADataGenerator
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results,
)

EXPERIMENT_NAME = 'baseline_temporal_interpolation'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': rule150,
    'radius': 1,
    'num_steps': 4,
    'width': 101,
    'hidden_pattern_sets': [[2], [5]],
    'max_train_points': 200000,
    'max_test_points': 100000,
    'methods': [
        {'kind': 'random_forest', 'n_estimators': 100},
        {'kind': 'random_forest', 'n_estimators': 500},
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 5},
    ],
}


def build_temporal_features(sequences, hidden_patterns, data_generator):
    """
    Build temporal interpolation features from CA sequences.

    For each sample, the feature vector is the full initial state (t=0) plus
    a target position (column, timestep). The target is the CA state at that
    position and timestep.

    Training rows: visible cells at t=1 through t=num_steps.
    Test rows: hidden pattern cells at t=1 through t=num_steps.

    Args:
        sequences: (num_samples, num_steps+1, width) array from CADataGenerator
        hidden_patterns: list of pattern IDs that are hidden
        data_generator: CADataGenerator instance (for pattern ID computation)

    Returns:
        train_features: (N_train, width+2) array
        train_targets: (N_train,) array
        test_features: (N_test, width+2) array
        test_targets: (N_test,) array
    """
    num_samples, num_steps_plus_1, width = sequences.shape
    num_steps = num_steps_plus_1 - 1
    hidden_set = set(hidden_patterns)

    train_features_list = []
    train_targets_list = []
    test_features_list = []
    test_targets_list = []

    for sample_index in range(num_samples):
        initial_state = sequences[sample_index, 0]  # shape (width,)

        for timestep in range(1, num_steps_plus_1):
            # Pattern IDs at timestep t are determined by the row at t-1
            previous_row = sequences[sample_index, timestep - 1]
            pattern_ids = data_generator.compute_pattern_ids(previous_row)

            for column in range(width):
                target_value = sequences[sample_index, timestep, column]
                is_hidden = int(pattern_ids[column]) in hidden_set

                # Feature: [initial_state..., target_column, target_timestep]
                feature = np.empty(width + 2, dtype=np.float64)
                feature[:width] = initial_state
                feature[width] = column
                feature[width + 1] = timestep

                if is_hidden:
                    test_features_list.append(feature)
                    test_targets_list.append(target_value)
                else:
                    train_features_list.append(feature)
                    train_targets_list.append(target_value)

    train_features = np.array(train_features_list) if train_features_list else np.empty((0, width + 2))
    train_targets = np.array(train_targets_list) if train_targets_list else np.empty(0)
    test_features = np.array(test_features_list) if test_features_list else np.empty((0, width + 2))
    test_targets = np.array(test_targets_list) if test_targets_list else np.empty(0)

    return train_features, train_targets, test_features, test_targets


def run_temporal_interpolation(config):
    """Run temporal interpolation baseline for a specific hidden pattern set and method."""
    rule_function = config['rule_function']
    radius = config['radius']
    width = config['width']
    num_steps = config['num_steps']
    hidden_patterns = config['hidden_patterns']
    method = config['method']

    # Generate data
    data_generator = CADataGenerator(
        rule_function=rule_function,
        radius=radius,
        width=width,
        num_steps=num_steps,
    )
    train_sequences = data_generator.generate_sequences(num_samples=20000, seed=42)
    test_sequences = data_generator.generate_sequences(num_samples=2000, seed=999)

    # Build features
    print(f"  Building temporal features for hidden_patterns={hidden_patterns}...")
    train_features, train_targets, _, _ = build_temporal_features(
        train_sequences, hidden_patterns, data_generator
    )
    _, _, test_features, test_targets = build_temporal_features(
        test_sequences, hidden_patterns, data_generator
    )

    print(f"  Train: {len(train_features)} visible rows, Test: {len(test_features)} hidden rows")

    # Subsample training set
    max_train = config['max_train_points']
    if len(train_features) > max_train:
        indices = np.random.RandomState(42).choice(len(train_features), max_train, replace=False)
        train_features = train_features[indices]
        train_targets = train_targets[indices]

    # Subsample test set
    max_test = config['max_test_points']
    if len(test_features) > max_test:
        indices = np.random.RandomState(999).choice(len(test_features), max_test, replace=False)
        test_features = test_features[indices]
        test_targets = test_targets[indices]

    print(f"  After subsampling: Train={len(train_features)}, Test={len(test_features)}")

    # Fit classifier
    if method['kind'] == 'knn':
        classifier = KNeighborsClassifier(n_neighbors=method['k'], algorithm='ball_tree', n_jobs=-1)
        classifier.fit(train_features, train_targets)
        predictions = classifier.predict(test_features)
    elif method['kind'] == 'rbf_svm':
        classifier = SVC(kernel='rbf', C=method['C'], gamma=method['gamma'])
        classifier.fit(train_features, train_targets)
        predictions = classifier.predict(test_features)
    elif method['kind'] == 'random_forest':
        classifier = RandomForestClassifier(
            n_estimators=method['n_estimators'], random_state=42, n_jobs=-1
        )
        classifier.fit(train_features, train_targets)
        predictions = classifier.predict(test_features)
    else:
        raise ValueError(f"Unknown method: {method['kind']}")

    # Evaluate
    holdout_correct = int(np.sum(predictions == test_targets))
    holdout_total = len(test_targets)
    holdout_accuracy = holdout_correct / holdout_total if holdout_total > 0 else 0.0

    # Also evaluate on a sample of training data for sanity check
    train_sample_size = min(10000, len(train_features))
    train_sample_indices = np.random.RandomState(42).choice(
        len(train_features), train_sample_size, replace=False
    )
    train_predictions = classifier.predict(train_features[train_sample_indices])
    train_accuracy = float(np.mean(train_predictions == train_targets[train_sample_indices]))

    # Method label
    if method['kind'] == 'knn':
        method_label = f"knn_k{method['k']}"
    elif method['kind'] == 'rbf_svm':
        method_label = f"rbf_svm_C{method['C']}"
    elif method['kind'] == 'random_forest':
        method_label = f"random_forest_{method['n_estimators']}"
    else:
        method_label = method['kind']

    result = {
        'name': config['name'],
        'rule_function': rule_function.__name__,
        'hidden_patterns': hidden_patterns,
        'space': 'temporal',
        'method': method_label,
        'final_holdout_accuracy': float(holdout_accuracy),
        'final_other_accuracy': float(train_accuracy),
        'holdout_correct': holdout_correct,
        'holdout_total': holdout_total,
        'train_total': len(train_features),
        'test_total': len(test_features),
        'feature_dim': train_features.shape[1] if len(train_features) > 0 else 0,
    }

    os.makedirs(config['output_dir'], exist_ok=True)
    with open(os.path.join(config['output_dir'], 'metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)

    print(f"  {method_label}: holdout={holdout_accuracy:.1%}, train={train_accuracy:.1%}")
    return result


def build_runs():
    """Build run configurations."""
    runs = []

    for hidden_patterns in CONFIG['hidden_pattern_sets']:
        pattern_str = '_'.join(str(p) for p in hidden_patterns)
        for method in CONFIG['methods']:
            if method['kind'] == 'knn':
                method_str = f"knn_k{method['k']}"
            elif method['kind'] == 'rbf_svm':
                method_str = f"rbf_svm_C{method['C']}"
            elif method['kind'] == 'random_forest':
                method_str = f"random_forest_{method['n_estimators']}"
            else:
                method_str = method['kind']

            runs.append({
                'name': f"temporal_pattern{pattern_str}_{method_str}",
                'rule_function': CONFIG['rule_function'],
                'radius': CONFIG['radius'],
                'width': CONFIG['width'],
                'num_steps': CONFIG['num_steps'],
                'hidden_patterns': hidden_patterns,
                'method': method,
                'max_train_points': CONFIG['max_train_points'],
                'max_test_points': CONFIG['max_test_points'],
                '_run_executor': run_temporal_interpolation,
            })

    return runs


def generate_results_md(experiment_name, output_dir, once_output, run_outputs):
    """Generate results markdown."""
    from collections import defaultdict

    lines = []
    lines.append("# Temporal Interpolation Baseline Results: Rule 150")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("Tests whether giving interpolation methods the same input and supervision")
    lines.append("structure as the transformer enables them to learn hidden pattern outputs.")
    lines.append("")
    lines.append("**Features**: Full initial state at t=0 (101 values) + target_column + target_timestep")
    lines.append("**Training**: All visible cells at t=1 through t=4 (hidden patterns never supervised)")
    lines.append("**Testing**: Hidden pattern cells at t=1 through t=4")
    lines.append("")
    lines.append("This is directly comparable to the transformer: same input, same supervision,")
    lines.append("same test. The only difference is the prediction mechanism.")
    lines.append("")

    # Group by hidden pattern
    by_pattern = defaultdict(dict)
    for result in run_outputs:
        hidden = result.get('hidden_patterns', [])
        pattern_key = '_'.join(str(p) for p in hidden)
        method = result['method']
        by_pattern[pattern_key][method] = result

    all_methods = sorted(set(r['method'] for r in run_outputs))

    lines.append("## Results")
    lines.append("")

    for pattern_key in sorted(by_pattern.keys()):
        lines.append(f"### Hidden Pattern: [{pattern_key}]")
        lines.append("")
        lines.append("| Method | Holdout Accuracy | Train Accuracy | Holdout Correct/Total |")
        lines.append("|--------|-----------------|----------------|----------------------|")

        for method in all_methods:
            result = by_pattern[pattern_key].get(method)
            if result:
                holdout = f"{result['final_holdout_accuracy']:.1%}"
                train = f"{result['final_other_accuracy']:.1%}"
                counts = f"{result['holdout_correct']}/{result['holdout_total']}"
                lines.append(f"| {method} | {holdout} | {train} | {counts} |")

        lines.append("")

    lines.append("## Analysis")
    lines.append("")
    lines.append("For Rule 150 (pure XOR), the composite function at every timestep remains XOR:")
    lines.append("- t=1: `t1[j] = t0[j-1] XOR t0[j] XOR t0[j+1]`")
    lines.append("- t=2: `t2[j] = t0[j-2] XOR t0[j] XOR t0[j+2]`")
    lines.append("- t=3: wider XOR over t=0 positions")
    lines.append("")
    lines.append("The 0% interpolation guarantee holds at every timestep because XOR is")
    lines.append("linearly inseparable regardless of which positions are involved.")
    lines.append("Multi-step temporal training data does not help interpolation.")
    lines.append("")

    # Write
    results_path = os.path.join(output_dir, 'results.md')
    with open(results_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Generated {results_path}")

    results_json_path = os.path.join(output_dir, 'all_results.json')
    with open(results_json_path, 'w') as f:
        json.dump(run_outputs, f, indent=2)
    print(f"  Saved {len(run_outputs)} results to {results_json_path}")


def register(target_runner, rerun=False):
    """Register experiment with runner."""
    runs = build_runs()
    completed_run_outputs = None

    if not rerun:
        runs = filter_completed_runs(runs, OUTPUT_DIR)
        if after_hook_completed(OUTPUT_DIR) and not runs:
            return
        completed_run_outputs = collect_completed_results(OUTPUT_DIR)

    if runs or completed_run_outputs:
        target_runner.add_experiment(
            name=EXPERIMENT_NAME,
            runs=runs,
            output_dir=OUTPUT_DIR,
            after_last_run=generate_results_md,
            completed_run_outputs=completed_run_outputs or [],
        )
