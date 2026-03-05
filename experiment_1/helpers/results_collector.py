"""
Results collector for formatting experiment results to markdown.

Used with after_last_run hook to generate comprehensive results documents
that include data reports and training results.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from .data_report import ExperimentDataReport


def format_results_markdown(
    experiment_name: str,
    data_report: Optional[ExperimentDataReport],
    run_results: List[Dict],
    output_path: str,
) -> str:
    """
    Format experiment results as a comprehensive markdown document.

    Args:
        experiment_name: Name of the experiment
        data_report: ExperimentDataReport from once_per_experiment hook (optional)
        run_results: List of result dicts from training runs
        output_path: Path to write the markdown file

    Returns:
        Path to the written file
    """
    lines = [
        f"# {experiment_name} Results",
        "",
        f"Generated: {datetime.now().isoformat()}",
        "",
    ]

    summary = None

    # Data report section
    if data_report:
        lines.append("## Experiment Configuration")
        lines.append("")
        summary = data_report.get_summary()

        # Rule info
        lines.append("### Rule Information")
        lines.append(f"- **Name**: {summary['rule']['name']}")
        lines.append(f"- **Formula**: `{summary['rule']['formula']}`")
        lines.append(f"- **Radius**: {summary['rule']['radius']}")
        lines.append(f"- **Total patterns**: {summary['rule']['num_patterns']}")
        lines.append("")

        if 'hidden_pattern_sets' in summary:
            lines.append("### Hidden Pattern Sets")
            lines.append("")
            lines.append("| Set | Hidden Count | Outputs | Best Constant | Random | Search Space |")
            lines.append("|-----|--------------|---------|---------------|--------|-------------|")
            for detail in summary['hidden_pattern_sets']['details']:
                outputs = ", ".join(
                    f"{pid}:{out}" for pid, out in sorted(detail['outputs'].items())
                )
                best_constant = detail['baselines']['constant_best']
                random_baseline = detail['baselines']['random']
                search_space = detail['search_space_size']
                lines.append(
                    f"| {detail['ids']} | {detail['count']} | {outputs} | {best_constant:.1%} | {random_baseline:.1%} | 2^{detail['count']} = {search_space:,} |"
                )
            lines.append("")
        else:
            # Hidden patterns
            lines.append("### Hidden Patterns")
            lines.append(f"- **Hidden**: {summary['hidden_patterns']['ids']}")
            lines.append(f"- **Count**: {summary['hidden_patterns']['count']}")
            lines.append(f"- **Search space**: 2^{summary['search_space']['log2']} = {summary['search_space']['size']:,} completions")
            lines.append("")

            # Baselines
            lines.append("### Baselines")
            baselines = summary['baselines']
            lines.append(f"- **Random guessing**: {baselines['random']:.1%}")
            lines.append(f"- **Best constant ({baselines['constant_guess']})**: {baselines['constant_best']:.1%}")
            lines.append("")

        # Truth table
        lines.append("### Truth Table")
        lines.append("```")
        lines.append(data_report.get_truth_table())
        lines.append("```")
        lines.append("")

    # Training configuration (from first successful run)
    if run_results and 'error' not in run_results[0]:
        first_run = run_results[0]
        lines.append("### Training Configuration")
        lines.append("")
        lines.append(f"- **Unroll mode**: {first_run.get('unroll_mode', 'unknown')}")
        lines.append(f"- **Timesteps**: {first_run.get('num_steps', '?')}")
        lines.append(f"- **Epochs**: {first_run.get('num_epochs', '?')}")
        if summary and 'hidden_pattern_sets' in summary:
            lines.append(f"- **Hidden patterns**: {summary['hidden_pattern_sets']['count']} sets")
        else:
            lines.append(f"- **Hidden patterns**: {first_run.get('hidden_patterns', '?')}")
        lines.append("")

    # Results section
    lines.append("## Training Results")
    lines.append("")

    # Summary table
    lines.append("### Summary")
    lines.append("")
    lines.append("| Run | Seed | Holdout Acc | Visible Acc | Status |")
    lines.append("|-----|------|-------------|-------------|--------|")

    successful_runs = []
    failed_runs = []

    for result in run_results:
        if 'error' in result:
            failed_runs.append(result)
            lines.append(f"| {result['name']} | - | - | - | ERROR |")
        else:
            successful_runs.append(result)
            holdout = result.get('best_holdout_accuracy', 0)
            visible = result.get('final_other_accuracy', 0)
            seed = result.get('seed', '?')
            lines.append(f"| {result['name']} | {seed} | {holdout:.1%} | {visible:.1%} | OK |")

    lines.append("")

    # Run configuration
    if successful_runs:
        lines.append("### Run Configuration")
        lines.append("")
        lines.append("| Run | Hidden Patterns | Mode | Steps | Epochs | Width | Batch | LR | Gumbel Temps |")
        lines.append("|-----|----------------|------|-------|--------|-------|-------|----|--------------|")
        for result in successful_runs:
            hidden_patterns = result.get('hidden_patterns', [])
            hidden_str = str(hidden_patterns)
            unroll_mode = result.get('unroll_mode', '-')
            num_steps = result.get('num_steps', '-')
            num_epochs = result.get('num_epochs', '-')
            width = result.get('width', '-')
            batch_size = result.get('batch_size', '-')
            learning_rate = result.get('learning_rate', '-')
            gumbel_start = result.get('gumbel_start_temp', None)
            gumbel_end = result.get('gumbel_end_temp', None)
            if gumbel_start is not None and gumbel_end is not None:
                gumbel_str = f"{gumbel_start}→{gumbel_end}"
            else:
                gumbel_str = "-"
            lines.append(
                f"| {result['name']} | {hidden_str} | {unroll_mode} | {num_steps} | {num_epochs} | {width} | {batch_size} | {learning_rate} | {gumbel_str} |"
            )
        lines.append("")

    # Statistics
    if successful_runs:
        lines.append("### Statistics")
        lines.append("")

        holdout_accuracies = [r.get('best_holdout_accuracy', 0) for r in successful_runs]

        mean_holdout = sum(holdout_accuracies) / len(holdout_accuracies)

        lines.append(f"- **Runs**: {len(successful_runs)} successful, {len(failed_runs)} failed")
        lines.append(f"- **Mean holdout accuracy**: {mean_holdout:.1%}")

        if len(holdout_accuracies) > 1:
            import statistics
            std_holdout = statistics.stdev(holdout_accuracies)
            lines.append(f"- **Holdout std dev**: {std_holdout:.1%}")

            min_holdout = min(holdout_accuracies)
            max_holdout = max(holdout_accuracies)
            lines.append(f"- **Holdout range**: {min_holdout:.1%} - {max_holdout:.1%}")

        # Perfect accuracy count
        perfect_count = sum(1 for h in holdout_accuracies if h >= 0.999)
        lines.append(f"- **Perfect accuracy (100%)**: {perfect_count}/{len(successful_runs)} runs")

        lines.append("")

    # Mask coverage audit
    mask_runs = [r for r in successful_runs if r.get('mask_coverage')]
    if mask_runs:
        lines.append("### Mask Coverage Audit")
        lines.append("")
        lines.append("Final-epoch mask coverage from training loop.")
        lines.append("")

        step_keys = []
        for result in mask_runs:
            last_entry = result['mask_coverage'][-1] if result['mask_coverage'] else {}
            steps = last_entry.get('steps', {})
            for step_key in steps.keys():
                if step_key not in step_keys:
                    step_keys.append(step_key)

        step_keys = sorted(step_keys, key=lambda k: int(k[1:]))
        header = "| Run | " + " | ".join(f"{key} masked" for key in step_keys) + " |"
        lines.append(header)
        lines.append("|" + "|".join(["-----"] * (len(step_keys) + 1)) + "|")

        for result in mask_runs:
            last_entry = result['mask_coverage'][-1] if result['mask_coverage'] else {}
            steps = last_entry.get('steps', {})
            row_values = []
            for step_key in step_keys:
                pct_hidden = steps.get(step_key, {}).get('pct_hidden')
                row_values.append(f"{pct_hidden:.1%}" if pct_hidden is not None else "-")
            lines.append(f"| {result['name']} | " + " | ".join(row_values) + " |")

        lines.append("")

    # Per-timestep accuracy
    if successful_runs and 'step_accuracies' in successful_runs[0]:
        lines.append("### Per-Timestep Accuracy")
        lines.append("")
        lines.append("| Run | t+1 | t+2 | t+3 | t+4 |")
        lines.append("|-----|-----|-----|-----|-----|")
        for result in successful_runs:
            step_acc = result.get('step_accuracies', {})
            t1 = step_acc.get('t1', 0)
            t2 = step_acc.get('t2', 0)
            t3 = step_acc.get('t3', 0)
            t4 = step_acc.get('t4', 0)
            lines.append(f"| {result['name']} | {t1:.1%} | {t2:.1%} | {t3:.1%} | {t4:.1%} |")
        lines.append("")

    # Training dynamics - per run
    if successful_runs:
        lines.append("## Training Dynamics")
        lines.append("")

        for result in successful_runs:
            lines.append(f"### {result['name']}")
            lines.append("")

            epoch_losses = result.get('epoch_losses', [])
            holdout_history = result.get('holdout_history', [])

            # Build lookup for holdout by epoch
            holdout_by_epoch = {}
            for entry in holdout_history:
                holdout_by_epoch[entry['epoch']] = entry

            # When did holdout accuracy emerge?
            if holdout_history:
                first_perfect = None
                for entry in holdout_history:
                    if entry.get('holdout', 0) >= 0.999:
                        first_perfect = entry['epoch']
                        break

                if first_perfect:
                    lines.append(f"- **First 100% holdout**: Epoch {first_perfect}")
                else:
                    final_holdout = holdout_history[-1].get('holdout', 0) if holdout_history else 0
                    lines.append(f"- **Final holdout**: {final_holdout:.1%} (never reached 100%)")

            # Loss curve summary
            if epoch_losses:
                lines.append(f"- **Initial loss**: {epoch_losses[0]:.4f}")
                lines.append(f"- **Final loss**: {epoch_losses[-1]:.4f}")
                lines.append(f"- **Loss reduction**: {(epoch_losses[0] - epoch_losses[-1]) / epoch_losses[0]:.1%}")

            lines.append("")

            # Combined epoch table: loss every epoch, holdout where available
            if epoch_losses:
                lines.append("#### Training Progress (Loss every epoch, Holdout every 5)")
                lines.append("")
                lines.append("| Epoch | Loss | Holdout | Visible |")
                lines.append("|-------|------|---------|---------|")

                for epoch_idx, loss in enumerate(epoch_losses):
                    epoch = epoch_idx + 1
                    if epoch in holdout_by_epoch:
                        entry = holdout_by_epoch[epoch]
                        holdout = f"{entry.get('holdout', 0):.1%}"
                        visible = f"{entry.get('other', 0):.1%}"
                    else:
                        holdout = "-"
                        visible = "-"
                    lines.append(f"| {epoch} | {loss:.4f} | {holdout} | {visible} |")

                lines.append("")

    # Errors section
    if failed_runs:
        lines.append("## Errors")
        lines.append("")
        for result in failed_runs:
            lines.append(f"**{result['name']}**: {result.get('error', 'Unknown error')}")
            lines.append("")

    # Save full results JSON
    output_dir = os.path.dirname(output_path)
    json_path = os.path.join(output_dir, 'results.json')
    os.makedirs(output_dir, exist_ok=True)

    # Convert results to JSON-serializable format
    json_results = []
    for result in run_results:
        json_result = {k: v for k, v in result.items() if k != 'rule_function'}
        json_results.append(json_result)

    with open(json_path, 'w') as f:
        json.dump({
            'experiment_name': experiment_name,
            'generated': datetime.now().isoformat(),
            'runs': json_results,
        }, f, indent=2)

    lines.append("---")
    lines.append(f"*Full results saved to `results.json`*")

    # Write the markdown file
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    return output_path


def create_after_hook(
    experiment_name: str,
    output_dir: str,
    filename: str = "results.md",
):
    """
    Create an after_last_run hook that writes results markdown.

    Usage:
        runner.add_experiment(
            name='rule30_soft',
            runs=[...],
            once_per_experiment=lambda: ExperimentDataReport(...),
            after_last_run=create_after_hook('rule30_soft', 'results/rule30'),
        )

    Args:
        experiment_name: Name for the results document
        output_dir: Directory to write results to
        filename: Name of the markdown file

    Returns:
        Callable that can be used as after_last_run hook
    """
    def after_hook(once_output: Any, run_outputs: List[Dict]):
        data_report = once_output if isinstance(once_output, ExperimentDataReport) else None
        output_path = os.path.join(output_dir, filename)
        format_results_markdown(experiment_name, data_report, run_outputs, output_path)

    return after_hook


def collect_multi_experiment_results(
    experiment_results: Dict[str, List[Dict]],
    output_path: str,
) -> str:
    """
    Collect results from multiple experiments into a single document.

    Args:
        experiment_results: Dict mapping experiment name to list of results
        output_path: Path to write the combined markdown file

    Returns:
        Path to the written file
    """
    lines = [
        "# Multi-Experiment Results Summary",
        "",
        f"Generated: {datetime.now().isoformat()}",
        "",
    ]

    # Overview table
    lines.append("## Overview")
    lines.append("")
    lines.append("| Experiment | Runs | Mean Holdout | Std | Perfect |")
    lines.append("|------------|------|--------------|-----|---------|")

    for name, results in experiment_results.items():
        successful = [r for r in results if 'error' not in r]
        if successful:
            holdouts = [r.get('best_holdout_accuracy', 0) for r in successful]
            mean = sum(holdouts) / len(holdouts)
            perfect = sum(1 for h in holdouts if h >= 0.999)

            if len(holdouts) > 1:
                import statistics
                std = statistics.stdev(holdouts)
                std_str = f"{std:.1%}"
            else:
                std_str = "-"

            lines.append(f"| {name} | {len(successful)} | {mean:.1%} | {std_str} | {perfect}/{len(successful)} |")
        else:
            lines.append(f"| {name} | 0 | - | - | - |")

    lines.append("")

    # Detailed sections
    for name, results in experiment_results.items():
        lines.append(f"## {name}")
        lines.append("")

        successful = [r for r in results if 'error' not in r]
        failed = [r for r in results if 'error' in r]

        if successful:
            lines.append("| Run | Seed | Holdout | Visible |")
            lines.append("|-----|------|---------|---------|")
            for r in successful:
                lines.append(f"| {r['name']} | {r.get('seed', '?')} | {r.get('best_holdout_accuracy', 0):.1%} | {r.get('final_visible_accuracy', 0):.1%} |")
            lines.append("")

        if failed:
            lines.append(f"**Failed runs**: {len(failed)}")
            for r in failed:
                lines.append(f"- {r['name']}: {r.get('error', 'Unknown')}")
            lines.append("")

    # Write file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    return output_path
