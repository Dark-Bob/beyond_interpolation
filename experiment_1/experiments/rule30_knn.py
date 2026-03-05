"""
Rule 30 KNN baseline - shows that KNN cannot generalize to holdout patterns.

KNN predicts based on nearest neighbors in the visible training data.
Since holdout patterns are never seen, KNN can only guess randomly for them.

This establishes that the transformer's success is not due to simple interpolation.
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from datetime import datetime

from constants import DEFAULT_SEEDS
from data import rule30, CADataGenerator
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results, default_after_hook,
)

EXPERIMENT_NAME = 'rule30_knn'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': rule30,
    'radius': 1,
    'num_steps': 4,
    'width': 101,
    # KNN is deterministic - data uses fixed seeds (42 train, 999 test)
    # so we only need one run per pattern/k combination
    'seeds': [42],
    'hidden_pattern_sets': [[p] for p in range(8)],
    'k_neighbors': [1, 3, 5, 7],  # Test multiple k values
}


def extract_neighborhoods_vectorized(rows, radius, width):
    """Vectorized extraction of neighborhoods from all rows at once.

    Args:
        rows: Array of shape (num_samples, width)
        radius: Neighborhood radius
        width: Width of each row

    Returns:
        Array of shape (num_samples * width, 2*radius + 1) containing all neighborhoods
    """
    num_samples = rows.shape[0]
    neighborhood_size = 2 * radius + 1

    # Create index array for circular neighborhoods
    positions = np.arange(width)
    offsets = np.arange(-radius, radius + 1)
    # Shape: (width, neighborhood_size) - indices for each position
    indices = (positions[:, np.newaxis] + offsets) % width

    # Extract all neighborhoods at once: (num_samples, width, neighborhood_size)
    all_neighborhoods = rows[:, indices]

    # Reshape to (num_samples * width, neighborhood_size)
    return all_neighborhoods.reshape(-1, neighborhood_size)


def run_knn_baseline(config):
    """Run KNN baseline experiment with vectorized operations."""
    rule_function = config['rule_function']
    radius = config['radius']
    hidden_patterns = config['hidden_patterns']
    seed = config['seed']
    k = config['k_neighbors']
    width = config['width']
    num_steps = config['num_steps']

    print(f"[KNN k={k}] pattern={hidden_patterns} seed={seed}", flush=True)
    np.random.seed(seed)

    # Generate data
    data_gen = CADataGenerator(
        rule_function=rule_function,
        radius=radius,
        width=width,
        num_steps=num_steps,
    )
    train_sequences = data_gen.get_train_data(seed=42)
    test_sequences = data_gen.get_test_data(seed=999)

    hidden_set = set(hidden_patterns)
    hidden_array = np.array(hidden_patterns)

    # Extract row_0 and row_1 from all training sequences
    train_row_0 = np.array([seq[0] for seq in train_sequences], dtype=np.int64)
    train_row_1 = np.array([seq[1] for seq in train_sequences], dtype=np.int64)

    # Compute pattern IDs for all training data (vectorized)
    # Pattern ID = left * 4 + center * 2 + right for radius=1
    all_train_neighborhoods = extract_neighborhoods_vectorized(train_row_0, radius, width)
    all_train_targets = train_row_1.reshape(-1)

    # Compute pattern IDs: for radius=1, pattern = sum(bit * 2^(radius-offset))
    pattern_ids = np.zeros(all_train_neighborhoods.shape[0], dtype=np.int64)
    for i, offset in enumerate(range(-radius, radius + 1)):
        pattern_ids += all_train_neighborhoods[:, i].astype(np.int64) * (2 ** (2 * radius - i))

    # Filter to visible patterns only
    is_hidden = np.isin(pattern_ids, hidden_array)
    train_X = all_train_neighborhoods[~is_hidden]
    train_y = all_train_targets[~is_hidden]

    # Train KNN (kd_tree is fast for low-dimensional data, n_jobs=-1 for parallel)
    knn = KNeighborsClassifier(n_neighbors=k, algorithm='kd_tree', n_jobs=-1)
    knn.fit(train_X, train_y)

    # Vectorized evaluation on all test data at once
    test_row_0 = np.array([seq[0] for seq in test_sequences], dtype=np.int64)
    test_row_1 = np.array([seq[1] for seq in test_sequences], dtype=np.int64)

    all_test_neighborhoods = extract_neighborhoods_vectorized(test_row_0, radius, width)
    all_test_targets = test_row_1.reshape(-1)

    # Compute test pattern IDs
    test_pattern_ids = np.zeros(all_test_neighborhoods.shape[0], dtype=np.int64)
    for i, offset in enumerate(range(-radius, radius + 1)):
        test_pattern_ids += all_test_neighborhoods[:, i].astype(np.int64) * (2 ** (2 * radius - i))

    # Single batch prediction for all test data
    preds = knn.predict(all_test_neighborhoods)

    # Compute accuracy by pattern type
    correct = (preds == all_test_targets)
    is_holdout = np.isin(test_pattern_ids, hidden_array)

    holdout_correct = np.sum(correct & is_holdout)
    holdout_total = np.sum(is_holdout)
    visible_correct = np.sum(correct & ~is_holdout)
    visible_total = np.sum(~is_holdout)

    holdout_acc = holdout_correct / holdout_total if holdout_total > 0 else 0
    visible_acc = visible_correct / visible_total if visible_total > 0 else 0

    print(f"  -> Holdout={holdout_acc:.1%}, Visible={visible_acc:.1%}", flush=True)

    results = {
        'name': config['name'],
        'rule_function': rule_function.__name__,
        'radius': radius,
        'hidden_patterns': hidden_patterns,
        'seed': seed,
        'k_neighbors': k,
        'final_holdout_accuracy': holdout_acc,
        'final_other_accuracy': visible_acc,
        'holdout_correct': int(holdout_correct),
        'holdout_total': int(holdout_total),
        'visible_correct': int(visible_correct),
        'visible_total': int(visible_total),
        'num_epochs': 0,  # No training epochs for KNN
        'unroll_mode': 'knn_baseline',
    }

    # Save metrics.json so filter_completed_runs knows this run is done
    os.makedirs(config['output_dir'], exist_ok=True)
    with open(os.path.join(config['output_dir'], 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return results


def create_data_report():
    """Generate data report for this experiment."""
    return ExperimentDataReport(
        rule_function=CONFIG['rule_function'],
        radius=CONFIG['radius'],
        hidden_pattern_sets=CONFIG['hidden_pattern_sets'],
        num_steps=CONFIG['num_steps'],
    )


def build_runs():
    """Build list of run configurations.

    Order: seeds -> k_values -> patterns
    This ensures we cover all patterns first before adding more seeds.
    """
    runs = []
    for seed in CONFIG['seeds']:
        for k in CONFIG['k_neighbors']:
            for hidden_patterns in CONFIG['hidden_pattern_sets']:
                pattern_str = '_'.join(map(str, hidden_patterns))
                runs.append({
                    'name': f"rule30_knn_k{k}_pattern{pattern_str}_seed{seed}",
                    'rule_function': CONFIG['rule_function'],
                    'radius': CONFIG['radius'],
                    'hidden_patterns': hidden_patterns,
                    'seed': seed,
                    'k_neighbors': k,
                    'width': CONFIG['width'],
                    'num_steps': CONFIG['num_steps'],
                    '_run_executor': run_knn_baseline,  # Custom executor
                })
    return runs


def register(target_runner, rerun=False):
    """Register experiment with runner (requires custom executor)."""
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

    if not runner.runs:
        print("Nothing to run. Use --rerun to re-run.")
    else:
        print(f"Experiment: {EXPERIMENT_NAME}")
        print(f"Patterns: {CONFIG['hidden_pattern_sets']}")
        print(f"Seeds: {CONFIG['seeds']}")
        print(f"K values: {CONFIG['k_neighbors']}")
        print(f"Total runs: {len(runner.runs)}")
        print()
        runner.run(verbose=True)
