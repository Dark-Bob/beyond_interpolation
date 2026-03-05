"""
Interpolation baselines for radius-2 Rule D (the main showcase experiment).

Rule D: left1 XOR ((center OR right1) AND (left2 OR right2))
Top-level XOR makes it linearly inseparable — interpolation cannot approximate it.

Tests input space, embedding space, and output space interpolation
on Rule D k=8 models that achieved 95%+ holdout accuracy.

Complements the Rule 150 interpolation baselines by testing the same claim
on the radius-2 architecture where the main k-sweep results are reported.
"""

import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from data import radius2_rule_d
from parallel_experiment_runner import runner
from helpers import (
    ExperimentDataReport, filter_completed_runs,
    after_hook_completed, collect_completed_results,
)
from experiments.baseline_rule150_interpolation import (
    run_interpolation,
)

EXPERIMENT_NAME = 'baseline_rule_d_interpolation'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

CONFIG = {
    'rule_function': radius2_rule_d,
    'radius': 2,
    'num_steps': 4,
    'width': 101,
    'model_glob': os.path.join('results', 'radius2_rule_d_k8_soft', 'radius2_rule_d_k8_soft_seed*', 'model.pt'),
    'min_holdout_accuracy': 0.95,
    'max_train_points': 50000,
    'max_test_points': 20000,
    'batch_size': 256,
    'embedding_dim': 64,
    'num_heads': 4,
    'num_layers': 2,
    'feedforward_dim': 128,
    'dropout': 0.1,
    'input_methods': [
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 5},
        {'kind': 'gp', 'length_scale': 1.0},
        {'kind': 'rbf_svm', 'C': 10.0, 'gamma': 'scale'},
        {'kind': 'random_forest', 'n_estimators': 100},
    ],
    'embedding_methods': [
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 3},
        {'kind': 'knn', 'k': 5},
        {'kind': 'knn', 'k': 11},
        {'kind': 'knn', 'k': 21},
        {'kind': 'gp', 'length_scale': 0.1},
        {'kind': 'gp', 'length_scale': 1.0},
        {'kind': 'gp', 'length_scale': 10.0},
        {'kind': 'rbf_svm', 'C': 1.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 10.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 100.0, 'gamma': 'scale'},
        {'kind': 'random_forest', 'n_estimators': 100},
    ],
    'hidden_states_methods': [
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 3},
        {'kind': 'knn', 'k': 5},
        {'kind': 'knn', 'k': 11},
        {'kind': 'knn', 'k': 21},
        {'kind': 'gp', 'length_scale': 0.1},
        {'kind': 'gp', 'length_scale': 1.0},
        {'kind': 'gp', 'length_scale': 10.0},
        {'kind': 'rbf_svm', 'C': 1.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 10.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 100.0, 'gamma': 'scale'},
        {'kind': 'random_forest', 'n_estimators': 100},
    ],
    'spaces': ['input', 'embedding', 'hidden_states', 'neighborhood_embedding', 'neighborhood_hidden_states'],
    'neighborhood_embedding_methods': [
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 3},
        {'kind': 'knn', 'k': 5},
        {'kind': 'knn', 'k': 11},
        {'kind': 'knn', 'k': 21},
        {'kind': 'gp', 'length_scale': 0.1},
        {'kind': 'gp', 'length_scale': 1.0},
        {'kind': 'gp', 'length_scale': 10.0},
        {'kind': 'rbf_svm', 'C': 1.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 10.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 100.0, 'gamma': 'scale'},
        {'kind': 'random_forest', 'n_estimators': 100},
    ],
    'neighborhood_hidden_states_methods': [
        {'kind': 'knn', 'k': 1},
        {'kind': 'knn', 'k': 3},
        {'kind': 'knn', 'k': 5},
        {'kind': 'knn', 'k': 11},
        {'kind': 'knn', 'k': 21},
        {'kind': 'gp', 'length_scale': 0.1},
        {'kind': 'gp', 'length_scale': 1.0},
        {'kind': 'gp', 'length_scale': 10.0},
        {'kind': 'rbf_svm', 'C': 1.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 10.0, 'gamma': 'scale'},
        {'kind': 'rbf_svm', 'C': 100.0, 'gamma': 'scale'},
        {'kind': 'random_forest', 'n_estimators': 100},
    ],
}


def collect_successful_models():
    """Collect Rule D k=8 models that achieved 95%+ holdout accuracy."""
    model_paths = glob.glob(CONFIG['model_glob'])
    models = []

    for model_path in model_paths:
        run_dir = os.path.dirname(model_path)
        metrics_path = os.path.join(run_dir, 'metrics.json')

        if not os.path.exists(metrics_path):
            continue

        with open(metrics_path) as f:
            metrics = json.load(f)

        holdout = metrics.get('final_holdout_accuracy', 0)
        if holdout >= CONFIG['min_holdout_accuracy']:
            models.append({
                'model_path': model_path,
                'model_run': os.path.basename(run_dir),
                'hidden_patterns': metrics.get('hidden_patterns'),
                'seed': metrics.get('seed'),
                'holdout': holdout,
            })

    return models


def create_data_report():
    """Generate data report."""
    models = collect_successful_models()
    hidden_sets = [m['hidden_patterns'] for m in models]

    return ExperimentDataReport(
        rule_function=CONFIG['rule_function'],
        radius=CONFIG['radius'],
        hidden_pattern_sets=hidden_sets,
        num_steps=CONFIG['num_steps'],
    )


def build_runs():
    """Build run configurations."""
    runs = []
    models = collect_successful_models()

    if not models:
        print(f"  WARNING: No Rule D models found with {CONFIG['min_holdout_accuracy']*100}%+ accuracy")
        return runs

    for model_info in models:
        for space in CONFIG['spaces']:
            methods_key = f"{space}_methods"
            for method in CONFIG[methods_key]:
                if method['kind'] == 'knn':
                    method_str = f"knn_k{method['k']}"
                elif method['kind'] == 'gp':
                    method_str = f"gp_ls{method['length_scale']}"
                elif method['kind'] == 'rbf_svm':
                    method_str = f"rbf_svm_C{method['C']}"
                elif method['kind'] == 'random_forest':
                    method_str = f"random_forest_{method['n_estimators']}"
                else:
                    method_str = method['kind']

                runs.append({
                    'name': f"rd_{model_info['model_run']}_{space}_{method_str}",
                    'rule_function': CONFIG['rule_function'],
                    'radius': CONFIG['radius'],
                    'hidden_patterns': model_info['hidden_patterns'],
                    'seed': model_info['seed'],
                    'space': space,
                    'method': method,
                    'model_path': model_info['model_path'] if space != 'input' else None,
                    'transformer_holdout': model_info['holdout'],
                    'width': CONFIG['width'],
                    'num_steps': CONFIG['num_steps'],
                    'max_train_points': CONFIG['max_train_points'],
                    'max_test_points': CONFIG['max_test_points'],
                    'batch_size': CONFIG['batch_size'],
                    'embedding_dim': CONFIG['embedding_dim'],
                    'num_heads': CONFIG['num_heads'],
                    'num_layers': CONFIG['num_layers'],
                    'feedforward_dim': CONFIG['feedforward_dim'],
                    'dropout': CONFIG['dropout'],
                    '_run_executor': run_interpolation,
                })

    return runs


def generate_results_md(experiment_name, output_dir, once_output, run_outputs):
    """Generate results markdown for Rule D interpolation baselines."""
    lines = []
    lines.append("# Interpolation Baseline Results: Radius-2 Rule D")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("Rule D: `left1 XOR ((center OR right1) AND (left2 OR right2))`")
    lines.append("Top-level XOR makes it linearly inseparable.")
    lines.append("5-bit neighborhoods (radius=2), 32 total patterns, 8 hidden (k=8).")
    lines.append("")
    lines.append("Tests interpolation on models from `radius2_rule_d_k8_soft` that achieved 95%+ holdout.")
    lines.append("")

    # Group results by model
    by_model = defaultdict(lambda: defaultdict(dict))
    for r in run_outputs:
        seed_match = re.search(r'seed(\d+)', r['name'])
        if not seed_match:
            continue
        seed = seed_match.group(1)
        model_key = f"seed{seed}"
        space = r['space']
        method = r['method']
        by_model[model_key][(space, method)] = {
            'holdout': r['final_holdout_accuracy'],
            'visible': r['final_other_accuracy'],
            'transformer': r['transformer_holdout_accuracy'],
        }

    # Collect all unique methods across results
    all_methods = sorted(set(
        r['method'] for r in run_outputs
    ))

    def fmt(v):
        return f"{v:.1%}" if isinstance(v, float) else v

    def render_space_table(space, space_label):
        """Render a markdown table for one feature space."""
        header_cols = ['Model'] + all_methods + ['Transformer']
        lines.append(f"## {space_label}")
        lines.append("")
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("|" + "|".join(["-------"] * len(header_cols)) + "|")

        for model in sorted(by_model.keys()):
            data = by_model[model]
            # Find transformer accuracy from any result for this model/space
            transformer = '-'
            for method in all_methods:
                t = data.get((space, method), {}).get('transformer')
                if t is not None:
                    transformer = t
                    break

            row = [model]
            for method in all_methods:
                holdout = data.get((space, method), {}).get('holdout', '-')
                row.append(fmt(holdout))
            row.append(fmt(transformer))
            lines.append("| " + " | ".join(row) + " |")

        lines.append("")

    render_space_table('input', 'Input Space (The Critical Test)')
    lines.append("Rule D has XOR at its top level but is not pure parity — the internal OR/AND structure")
    lines.append("makes it partially decomposable. Unlike pure XOR (Rule 150) where every neighbor has")
    lines.append("opposite output guaranteeing 0%, Rule D allows some methods partial success:")
    lines.append("Random Forest reaches ~62.5%, KNN varies by k and seed (0-62%). All remain far")
    lines.append("below the transformer's 98%.")
    lines.append("")

    render_space_table('embedding', 'Embedding Space (Pre-Transformer)')
    render_space_table('hidden_states', 'Hidden States (Post-Transformer)')

    # Summary
    input_holdouts = []
    transformer_holdouts = []
    for model in by_model:
        data = by_model[model]
        # Get holdout from any input-space method
        for method in all_methods:
            h = data.get(('input', method), {}).get('holdout')
            t = data.get(('input', method), {}).get('transformer')
            if h is not None:
                input_holdouts.append(h)
            if t is not None:
                transformer_holdouts.append(t)
            if h is not None:
                break

    # Collect ALL input holdouts across all methods and models for accurate best
    all_input_holdouts = []
    for model in by_model:
        data = by_model[model]
        for method in all_methods:
            h = data.get(('input', method), {}).get('holdout')
            if h is not None:
                all_input_holdouts.append(h)

    if all_input_holdouts and transformer_holdouts:
        lines.append("## Summary")
        lines.append("")
        lines.append(f"- **Best input-space interpolation on holdout**: {max(all_input_holdouts):.1%}")
        lines.append(f"- **Transformer mean holdout**: {np.mean(transformer_holdouts):.1%}")
        lines.append(f"- **Models tested**: {len(by_model)} (all with 95%+ transformer holdout)")
        lines.append(f"- **Methods tested**: {len(all_methods)} ({', '.join(all_methods)})")
        lines.append("")
        lines.append("Rule D has XOR at its top level but is less complex than pure parity — its internal")
        lines.append("OR/AND structure allows partial interpolation success. The transformer's")
        lines.append(f"{np.mean(transformer_holdouts):.1%} still far exceeds the best input-space baseline. For pure XOR (Rule 150), all")
        lines.append("methods achieve exactly 0% — the maximally hard case for interpolation.")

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
        if not runs:
            if after_hook_completed(OUTPUT_DIR):
                print(f"  {EXPERIMENT_NAME}: all runs complete, skipping")
                return
            completed_run_outputs = collect_completed_results(OUTPUT_DIR)
            if not completed_run_outputs:
                print(f"  {EXPERIMENT_NAME}: no completed runs found, skipping")
                return
            print(f"  {EXPERIMENT_NAME}: registering after hook for {len(completed_run_outputs)} completed runs")
        else:
            # Some runs are new, but also collect already-completed results
            # so the after hook gets the full picture
            completed_run_outputs = collect_completed_results(OUTPUT_DIR)
            if completed_run_outputs:
                print(f"  {EXPERIMENT_NAME}: {len(runs)} new runs + {len(completed_run_outputs)} completed")

    target_runner.add_experiment(
        name=EXPERIMENT_NAME,
        runs=runs,
        output_dir=OUTPUT_DIR,
        once_per_experiment=create_data_report,
        after_last_run=generate_results_md,
        completed_run_outputs=completed_run_outputs,
    )


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    register(runner, rerun=rerun)

    if runner.runs:
        print(f"Running {len(runner.runs)} interpolation baselines on Rule D models...")
        runner.run()
    else:
        print("Nothing to run.")
