"""
Comprehensive data report for experiments.

Each experiment can register a data report function that provides
all relevant information about the experiment configuration and data.
"""

import json
import os
from typing import Callable, List, Dict, Any
from datetime import datetime

from .truth_table import get_truth_table_string, get_rule_info
from .pattern_analysis import (
    analyze_pattern_frequencies,
    get_pattern_frequency_report,
    get_hidden_pattern_info,
)


class ExperimentDataReport:
    """
    Generates comprehensive data reports for an experiment configuration.

    Includes:
    - Rule information (formula, truth table)
    - Hidden pattern details
    - Pattern frequency analysis
    - Baseline accuracy estimates
    - Training data statistics
    """

    def __init__(
        self,
        rule_function: Callable,
        radius: int,
        hidden_patterns: List[int] = None,
        hidden_pattern_sets: List[List[int]] = None,
        num_steps: int = 4,
        width: int = 101,
        num_train_samples: int = 20000,
        num_test_samples: int = 2000,
    ):
        self.rule_function = rule_function
        self.radius = radius
        self.hidden_patterns = hidden_patterns
        self.hidden_pattern_sets = hidden_pattern_sets
        self.num_steps = num_steps
        self.width = width
        self.num_train_samples = num_train_samples
        self.num_test_samples = num_test_samples

        # Compute derived info
        self.rule_info = get_rule_info(rule_function, radius)
        self.hidden_info = None
        self.hidden_set_summaries = None

        if hidden_pattern_sets is not None:
            self.hidden_set_summaries = []
            for hidden_set in hidden_pattern_sets:
                hidden_info = get_hidden_pattern_info(rule_function, radius, hidden_set)
                self.hidden_set_summaries.append({
                    "ids": hidden_set,
                    "count": len(hidden_set),
                    "outputs": hidden_info["hidden_outputs"],
                    "ones": hidden_info["hidden_ones"],
                    "zeros": hidden_info["hidden_zeros"],
                    "baselines": hidden_info["baselines"],
                    "search_space_size": hidden_info["search_space_size"],
                })
        elif hidden_patterns is not None:
            self.hidden_info = get_hidden_pattern_info(rule_function, radius, hidden_patterns)

    def get_truth_table(self) -> str:
        """Get formatted truth table string."""
        if self.hidden_pattern_sets is not None:
            # Union of all hidden pattern sets so every hidden pattern is marked
            all_hidden = sorted(set(
                pattern_id
                for hidden_set in self.hidden_pattern_sets
                for pattern_id in hidden_set
            ))
            hidden_patterns = all_hidden if all_hidden else None
        else:
            hidden_patterns = self.hidden_patterns
        return get_truth_table_string(
            self.rule_function, self.radius, hidden_patterns
        )

    def get_pattern_frequencies(self, num_samples: int = 1000, seed: int = 42) -> str:
        """Get formatted pattern frequency report."""
        if self.hidden_pattern_sets is not None:
            raise ValueError("Pattern frequency report requires a single hidden pattern set")
        return get_pattern_frequency_report(
            self.rule_function,
            self.radius,
            self.hidden_patterns,
            num_samples=num_samples,
            num_steps=self.num_steps,
            width=self.width,
            seed=seed,
        )

    def get_summary(self) -> Dict[str, Any]:
        """Get structured summary of experiment configuration."""
        base_summary = {
            "rule": {
                "name": self.rule_info["name"],
                "formula": self.rule_info["formula"],
                "radius": self.radius,
                "num_patterns": self.rule_info["num_patterns"],
            },
            "training": {
                "num_steps": self.num_steps,
                "width": self.width,
                "train_samples": self.num_train_samples,
                "test_samples": self.num_test_samples,
            },
        }

        if self.hidden_pattern_sets is not None:
            base_summary["hidden_pattern_sets"] = {
                "sets": self.hidden_pattern_sets,
                "count": len(self.hidden_pattern_sets),
                "details": self.hidden_set_summaries,
            }
            return base_summary

        if self.hidden_info is None or self.hidden_patterns is None:
            return base_summary

        base_summary.update({
            "hidden_patterns": {
                "ids": self.hidden_patterns,
                "count": len(self.hidden_patterns),
                "outputs": self.hidden_info["hidden_outputs"],
                "ones": self.hidden_info["hidden_ones"],
                "zeros": self.hidden_info["hidden_zeros"],
            },
            "visible_patterns": {
                "ids": self.hidden_info["visible_patterns"],
                "count": self.hidden_info["num_visible"],
                "outputs": self.hidden_info["visible_outputs"],
            },
            "baselines": self.hidden_info["baselines"],
            "search_space": {
                "size": self.hidden_info["search_space_size"],
                "log2": len(self.hidden_patterns),
            },
        })
        return base_summary

    def generate_full_report(self, include_frequencies: bool = True) -> str:
        """
        Generate a complete human-readable report.

        Args:
            include_frequencies: Whether to include pattern frequency analysis

        Returns:
            Complete formatted report string
        """
        lines = [
            "=" * 70,
            "EXPERIMENT DATA REPORT",
            f"Generated: {datetime.now().isoformat()}",
            "=" * 70,
            "",
        ]

        # Rule information
        lines.append("RULE INFORMATION")
        lines.append("-" * 40)
        lines.append(f"Name: {self.rule_info['name']}")
        lines.append(f"Formula: {self.rule_info['formula']}")
        lines.append(f"Radius: {self.radius}")
        lines.append(f"Total patterns: {self.rule_info['num_patterns']}")
        lines.append("")

        # Truth table
        lines.append(self.get_truth_table())
        lines.append("")

        if self.hidden_pattern_sets is not None:
            lines.append("HIDDEN PATTERN SETS SUMMARY")
            lines.append("-" * 40)
            lines.append("Set | Hidden Count | Outputs | Best Constant | Random | Search Space")
            lines.append("----|--------------|---------|---------------|--------|-------------")
            for summary in self.hidden_set_summaries:
                outputs = ", ".join(
                    f"{pid}:{out}" for pid, out in sorted(summary["outputs"].items())
                )
                best_constant = summary["baselines"]["constant_best"]
                random_baseline = summary["baselines"]["random"]
                search_space = summary["search_space_size"]
                lines.append(
                    f"{summary['ids']} | {summary['count']} | {outputs} | "
                    f"{best_constant:.1%} | {random_baseline:.1%} | 2^{summary['count']} = {search_space:,}"
                )
            lines.append("")
        else:
            # Hidden pattern analysis
            lines.append("HIDDEN PATTERN ANALYSIS")
            lines.append("-" * 40)
            lines.append(f"Hidden patterns: {self.hidden_patterns}")
            lines.append(f"Hidden count: {len(self.hidden_patterns)}")
            lines.append(f"Visible count: {self.hidden_info['num_visible']}")
            lines.append(f"Search space: 2^{len(self.hidden_patterns)} = {self.hidden_info['search_space_size']:,} completions")
            lines.append("")

            lines.append("Hidden pattern outputs (what model must infer):")
            for pid, output in sorted(self.hidden_info["hidden_outputs"].items()):
                lines.append(f"  Pattern {pid}: {output}")
            lines.append("")

            # Baselines
            lines.append("BASELINE ACCURACIES")
            lines.append("-" * 40)
            baselines = self.hidden_info["baselines"]
            lines.append(f"Random guessing: {baselines['random']:.1%}")
            lines.append(f"Best constant ({baselines['constant_guess']}): {baselines['constant_best']:.1%}")
            lines.append("")

        # Training configuration
        lines.append("TRAINING CONFIGURATION")
        lines.append("-" * 40)
        lines.append(f"Timesteps: {self.num_steps} (t+1 through t+{self.num_steps})")
        lines.append(f"Width: {self.width}")
        lines.append(f"Training samples: {self.num_train_samples:,}")
        lines.append(f"Test samples: {self.num_test_samples:,}")
        lines.append("")

        # Pattern frequencies
        if include_frequencies and self.hidden_pattern_sets is None:
            lines.append("PATTERN FREQUENCY ANALYSIS")
            lines.append("-" * 40)
            lines.append(self.get_pattern_frequencies())
            lines.append("")

        return "\n".join(lines)

    def save_report(self, output_dir: str, include_frequencies: bool = True):
        """
        Save report to files in output directory.

        Creates:
        - data_report.txt: Human-readable full report
        - data_summary.json: Structured summary data
        """
        os.makedirs(output_dir, exist_ok=True)

        # Save text report
        report_path = os.path.join(output_dir, "data_report.txt")
        with open(report_path, "w") as f:
            f.write(self.generate_full_report(include_frequencies))

        # Save JSON summary
        summary_path = os.path.join(output_dir, "data_summary.json")
        summary = self.get_summary()
        summary["generated"] = datetime.now().isoformat()

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        return report_path, summary_path


def create_data_report_function(
    rule_function: Callable,
    radius: int,
    hidden_patterns: List[int],
    num_steps: int = 4,
    width: int = 101,
) -> Callable:
    """
    Create a data report function for an experiment.

    This can be registered with the experiment runner to generate
    reports before/after training.

    Returns:
        A callable that generates/saves reports
    """
    def report_function(output_dir: str = None) -> ExperimentDataReport:
        report = ExperimentDataReport(
            rule_function=rule_function,
            radius=radius,
            hidden_patterns=hidden_patterns,
            num_steps=num_steps,
            width=width,
        )

        if output_dir:
            report.save_report(output_dir)

        return report

    return report_function

