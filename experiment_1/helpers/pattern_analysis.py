"""
Pattern frequency analysis across timesteps.
"""

from typing import Callable, List, Dict, Any
from collections import Counter
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import (
    CADataGenerator,
    compute_pattern_ids_radius1,
    compute_pattern_ids_radius2,
)


def analyze_pattern_frequencies(
    rule_function: Callable,
    radius: int,
    num_samples: int = 1000,
    num_steps: int = 4,
    width: int = 101,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Analyze pattern frequencies at each timestep.

    Args:
        rule_function: The CA rule function
        radius: 1 or 2
        num_samples: Number of sequences to analyze
        num_steps: Number of timesteps
        width: Grid width
        seed: Random seed

    Returns:
        Dict with frequency data for each timestep
    """
    data_generator = CADataGenerator(
        rule_function=rule_function,
        radius=radius,
        width=width,
        num_steps=num_steps,
    )

    sequences = data_generator.generate_sequences(num_samples, seed=seed)

    if radius == 1:
        compute_pattern_ids = compute_pattern_ids_radius1
        num_patterns = 8
    else:
        compute_pattern_ids = compute_pattern_ids_radius2
        num_patterns = 32

    timestep_frequencies = {}

    for t in range(num_steps + 1):
        all_pattern_ids = []

        for sample_idx in range(num_samples):
            row = sequences[sample_idx, t].astype(np.int64)
            pattern_ids = compute_pattern_ids(row)
            all_pattern_ids.extend(pattern_ids.tolist())

        # Count frequencies
        counter = Counter(all_pattern_ids)
        total = len(all_pattern_ids)

        frequencies = {}
        for pattern_id in range(num_patterns):
            count = counter.get(pattern_id, 0)
            frequencies[pattern_id] = {
                "count": count,
                "frequency": count / total if total > 0 else 0,
            }

        timestep_frequencies[f"t{t}"] = {
            "total_positions": total,
            "pattern_frequencies": frequencies,
        }

    return {
        "rule_name": rule_function.__name__,
        "radius": radius,
        "num_samples": num_samples,
        "num_steps": num_steps,
        "width": width,
        "timestep_data": timestep_frequencies,
    }


def get_pattern_frequency_report(
    rule_function: Callable,
    radius: int,
    hidden_patterns: List[int] = None,
    num_samples: int = 1000,
    num_steps: int = 4,
    width: int = 101,
    seed: int = 42,
) -> str:
    """
    Generate a formatted report of pattern frequencies across timesteps.

    Args:
        rule_function: The CA rule function
        radius: 1 or 2
        hidden_patterns: List of pattern IDs that are hidden
        num_samples: Number of sequences to analyze
        num_steps: Number of timesteps
        width: Grid width
        seed: Random seed

    Returns:
        Formatted string report
    """
    analysis = analyze_pattern_frequencies(
        rule_function, radius, num_samples, num_steps, width, seed
    )

    hidden_set = set(hidden_patterns) if hidden_patterns else set()
    num_patterns = 8 if radius == 1 else 32

    lines = [
        f"Pattern Frequency Analysis: {rule_function.__name__}",
        "=" * 60,
        f"Samples: {num_samples}, Width: {width}, Steps: {num_steps}",
        f"Hidden patterns: {sorted(hidden_set) if hidden_set else 'None'}",
        "",
    ]

    # Table header
    header_parts = ["Pattern"]
    for t in range(num_steps + 1):
        header_parts.append(f"t={t}")
    header_parts.append("Status")
    header = " | ".join(f"{p:>7}" for p in header_parts)
    lines.append(header)
    lines.append("-" * len(header))

    # Data rows
    for pattern_id in range(num_patterns):
        row_parts = [f"{pattern_id:>7}"]

        for t in range(num_steps + 1):
            freq = analysis["timestep_data"][f"t{t}"]["pattern_frequencies"][pattern_id]["frequency"]
            row_parts.append(f"{freq:>6.1%}")

        status = "HIDDEN" if pattern_id in hidden_set else ""
        row_parts.append(f"{status:>7}")

        lines.append(" | ".join(row_parts))

    # Summary statistics
    lines.append("")
    lines.append("Hidden Pattern Coverage:")
    lines.append("-" * 40)

    if hidden_set:
        for t in range(num_steps + 1):
            hidden_total = 0
            for pid in hidden_set:
                hidden_total += analysis["timestep_data"][f"t{t}"]["pattern_frequencies"][pid]["count"]

            total_positions = analysis["timestep_data"][f"t{t}"]["total_positions"]
            coverage = hidden_total / total_positions if total_positions > 0 else 0

            lines.append(f"  t={t}: {hidden_total:,} / {total_positions:,} positions ({coverage:.1%} are hidden)")

        # Estimate supervision coverage
        lines.append("")
        lines.append("Supervision Coverage (positions NOT masked):")
        for t in range(1, num_steps + 1):
            # At t, we mask based on t-1 patterns
            prev_t = t - 1
            visible_count = 0
            for pid in range(num_patterns):
                if pid not in hidden_set:
                    visible_count += analysis["timestep_data"][f"t{prev_t}"]["pattern_frequencies"][pid]["count"]

            total_positions = analysis["timestep_data"][f"t{prev_t}"]["total_positions"]
            coverage = visible_count / total_positions if total_positions > 0 else 0
            lines.append(f"  t={t}: {coverage:.1%} of positions receive supervision")

    return "\n".join(lines)


def get_hidden_pattern_info(
    rule_function: Callable,
    radius: int,
    hidden_patterns: List[int],
) -> Dict[str, Any]:
    """
    Get detailed information about hidden patterns.

    Returns:
        Dict with hidden pattern details and learning challenge metrics
    """
    from data import build_rule_table_radius1, build_rule_table_radius2

    if radius == 1:
        rule_table = build_rule_table_radius1(rule_function)
        num_patterns = 8
    else:
        rule_table = build_rule_table_radius2(rule_function)
        num_patterns = 32

    hidden_set = set(hidden_patterns)
    visible_patterns = [p for p in range(num_patterns) if p not in hidden_set]

    hidden_outputs = {p: rule_table[p] for p in hidden_patterns}
    visible_outputs = {p: rule_table[p] for p in visible_patterns}

    # Calculate baseline accuracies
    hidden_ones = sum(hidden_outputs.values())
    hidden_zeros = len(hidden_patterns) - hidden_ones

    # Best constant guess
    if hidden_ones >= hidden_zeros:
        constant_baseline = hidden_ones / len(hidden_patterns)
        constant_guess = 1
    else:
        constant_baseline = hidden_zeros / len(hidden_patterns)
        constant_guess = 0

    # Random guess
    random_baseline = 0.5

    return {
        "hidden_patterns": hidden_patterns,
        "visible_patterns": visible_patterns,
        "hidden_outputs": hidden_outputs,
        "visible_outputs": visible_outputs,
        "num_hidden": len(hidden_patterns),
        "num_visible": len(visible_patterns),
        "hidden_ones": hidden_ones,
        "hidden_zeros": hidden_zeros,
        "baselines": {
            "random": random_baseline,
            "constant_best": constant_baseline,
            "constant_guess": constant_guess,
        },
        "search_space_size": 2 ** len(hidden_patterns),
    }
