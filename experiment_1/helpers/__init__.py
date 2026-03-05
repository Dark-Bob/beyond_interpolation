"""Helper functions for experiment data and reporting."""

import glob
import json
import os

from .truth_table import get_truth_table_string, get_rule_info
from .pattern_analysis import analyze_pattern_frequencies, get_pattern_frequency_report
from .data_report import ExperimentDataReport, create_data_report_function
from .results_collector import (
    format_results_markdown,
    collect_multi_experiment_results,
)


def default_after_hook(experiment_name, output_dir, once_output, run_outputs):
    """Default after hook that writes results.md."""
    output_path = os.path.join(output_dir, 'results.md')
    format_results_markdown(experiment_name, once_output, run_outputs, output_path)


def after_hook_completed(output_dir):
    """Check if the after hook has already run for this experiment.

    Checks for results.md which is created by the after hook.
    """
    results_md_path = os.path.join(output_dir, 'results.md')
    return os.path.exists(results_md_path)


def collect_completed_results(output_dir):
    """Collect all completed run results from metrics.json files.

    Returns:
        List of result dicts from metrics.json files
    """
    results = []
    pattern = os.path.join(output_dir, '*', 'metrics.json')
    for metrics_path in sorted(glob.glob(pattern)):
        with open(metrics_path) as f:
            result = json.load(f)
        if 'name' not in result:
            # Derive name from directory: .../experiment/run_name/metrics.json
            result['name'] = os.path.basename(os.path.dirname(metrics_path))
        results.append(result)
    return results


def filter_completed_runs(runs, output_dir):
    """Filter out runs that already have results.

    A run is considered complete if metrics.json exists in its output directory.

    Args:
        runs: List of run configurations
        output_dir: Base output directory for the experiment

    Returns:
        List of runs that don't have existing results
    """
    pending = []
    for run in runs:
        metrics_path = os.path.join(output_dir, run['name'], 'metrics.json')
        if not os.path.exists(metrics_path):
            pending.append(run)
    return pending
