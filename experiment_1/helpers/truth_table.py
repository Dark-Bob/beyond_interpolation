"""
Truth table generation and rule information helpers.
"""

from typing import Callable, List, Dict, Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import build_rule_table_radius1, build_rule_table_radius2


def pattern_to_bits_radius1(pattern_id: int) -> str:
    """Convert radius-1 pattern ID to bit string (L, C, R)."""
    left = (pattern_id >> 2) & 1
    center = (pattern_id >> 1) & 1
    right = pattern_id & 1
    return f"{left}{center}{right}"


def pattern_to_bits_radius2(pattern_id: int) -> str:
    """Convert radius-2 pattern ID to bit string (L2, L1, C, R1, R2)."""
    left2 = (pattern_id >> 4) & 1
    left1 = (pattern_id >> 3) & 1
    center = (pattern_id >> 2) & 1
    right1 = (pattern_id >> 1) & 1
    right2 = pattern_id & 1
    return f"{left2}{left1}{center}{right1}{right2}"


def get_truth_table_string(
    rule_function: Callable,
    radius: int,
    hidden_patterns: List[int] = None
) -> str:
    """
    Generate a formatted truth table string for a rule.

    Args:
        rule_function: The CA rule function
        radius: 1 or 2
        hidden_patterns: List of pattern IDs to mark as hidden (optional)

    Returns:
        Formatted string showing all patterns and outputs
    """
    if radius == 1:
        rule_table = build_rule_table_radius1(rule_function)
        num_patterns = 8
        pattern_to_bits = pattern_to_bits_radius1
        header = "Pattern | L C R | Output | Status"
        separator = "--------|-------|--------|-------"
    else:
        rule_table = build_rule_table_radius2(rule_function)
        num_patterns = 32
        pattern_to_bits = pattern_to_bits_radius2
        header = "Pattern | L2 L1 C R1 R2 | Output | Status"
        separator = "--------|---------------|--------|-------"

    hidden_set = set(hidden_patterns) if hidden_patterns else set()

    lines = [
        f"Truth Table for {rule_function.__name__} (radius={radius})",
        "=" * len(header),
        header,
        separator,
    ]

    for pattern_id in range(num_patterns):
        bits = pattern_to_bits(pattern_id)
        output = rule_table[pattern_id]
        status = "HIDDEN" if pattern_id in hidden_set else "visible"

        if radius == 1:
            bits_spaced = " ".join(bits)
            lines.append(f"   {pattern_id:3d}  | {bits_spaced} |   {output}    | {status}")
        else:
            bits_spaced = " ".join(bits)
            lines.append(f"   {pattern_id:3d}  |  {bits_spaced}  |   {output}    | {status}")

    # Summary
    lines.append(separator)
    hidden_outputs = [rule_table[p] for p in hidden_set]
    visible_outputs = [rule_table[p] for p in range(num_patterns) if p not in hidden_set]

    lines.append(f"\nSummary:")
    lines.append(f"  Total patterns: {num_patterns}")
    lines.append(f"  Hidden patterns: {len(hidden_set)}")
    lines.append(f"  Visible patterns: {num_patterns - len(hidden_set)}")

    if hidden_set:
        lines.append(f"  Hidden outputs: {hidden_outputs} (model must infer these)")
        lines.append(f"  Visible outputs: {visible_outputs}")

        # Output distribution
        hidden_ones = sum(hidden_outputs)
        visible_ones = sum(visible_outputs)
        lines.append(f"  Hidden output distribution: {hidden_ones}/{len(hidden_outputs)} are 1")
        lines.append(f"  Visible output distribution: {visible_ones}/{len(visible_outputs)} are 1")

        # Random baseline
        if hidden_outputs:
            # Best constant guess baseline
            if hidden_ones > len(hidden_outputs) / 2:
                baseline = hidden_ones / len(hidden_outputs)
            else:
                baseline = (len(hidden_outputs) - hidden_ones) / len(hidden_outputs)
            lines.append(f"  Random baseline (best constant): {baseline:.1%}")

    return "\n".join(lines)


def get_rule_info(rule_function: Callable, radius: int) -> Dict[str, Any]:
    """
    Get structured information about a rule.

    Returns:
        Dict with rule name, formula (from docstring), radius, and full truth table
    """
    if radius == 1:
        rule_table = build_rule_table_radius1(rule_function)
        num_patterns = 8
    else:
        rule_table = build_rule_table_radius2(rule_function)
        num_patterns = 32

    # Extract formula from docstring
    docstring = rule_function.__doc__ or ""
    formula = docstring.split("\n")[0].strip() if docstring else "No formula available"

    return {
        "name": rule_function.__name__,
        "radius": radius,
        "num_patterns": num_patterns,
        "formula": formula,
        "truth_table": rule_table,
        "output_distribution": {
            "ones": sum(rule_table.values()),
            "zeros": num_patterns - sum(rule_table.values()),
        },
    }
