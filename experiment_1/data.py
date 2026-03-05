"""
CA data generation for any radius and rule function.

Supports:
- Radius-1: 3-bit neighborhoods (8 patterns) - Rules 30, 150, 106
- Radius-2: 5-bit neighborhoods (32 patterns) - Rules R2-D, R2-E, R2-F
"""

import numpy as np
import torch


# =============================================================================
# Radius-1 Rule Definitions (3-bit neighborhoods)
# =============================================================================

def rule30(left, center, right):
    """Rule 30: left XOR (center OR right)"""
    return left ^ (center | right)


def rule150(left, center, right):
    """Rule 150: left XOR center XOR right (pure 3-way XOR)"""
    return left ^ (center ^ right)


def rule106(left, center, right):
    """
    Rule 106: NOT(right XOR NAND(left, center))
    One-XOR form: ~(R XOR NAND(L, C))
    """
    nand_lc = 1 - (left & center)  # NAND(L, C)
    return 1 - (right ^ nand_lc)   # NOT(R XOR NAND(L,C))


# =============================================================================
# Radius-2 Rule Definitions (5-bit neighborhoods)
# =============================================================================

def radius2_rule_d(left2, left1, center, right1, right2):
    """
    R2-D (Wolfram code 0x03FC57A8 = 66,869,160)
    Formula: left1 XOR ((center OR right1) AND (left2 OR right2))
    """
    return left1 ^ ((center | right1) & (left2 | right2))


def radius2_rule_e(left2, left1, center, right1, right2):
    """
    R2-E (Wolfram code 0x15EA3FC0 = 367,673,280)
    Formula: left1 XOR ((center AND right1) OR (left2 AND right2))
    """
    return left1 ^ ((center & right1) | (left2 & right2))


def radius2_rule_f(left2, left1, center, right1, right2):
    """
    R2-F (Wolfram code 0x333C666C = 859,596,396)
    Formula: right1 XOR ((left1 OR center) AND (left2 OR right2))
    """
    return right1 ^ ((left1 | center) & (left2 | right2))


def radius2_rule_g(left2, left1, center, right1, right2):
    """
    R2-G: (left1 XOR (center OR right1)) OR (left2 AND right2)

    Output bias: 62.5% (20/32 patterns output 1) — biased toward 1.
    Structure: top-level OR makes it decomposable — the (left2 AND right2)
    term operates independently from the XOR part. This structural property
    allows learning at much higher k values than the pure-XOR rules (D/E/F).
    Succeeds up to k=28 in prior testing vs k=14 for Rule D.
    """
    return (left1 ^ (center | right1)) | (left2 & right2)


# =============================================================================
# Rule Tables
# =============================================================================

def build_rule_table_radius1(rule_function):
    """Build lookup table for radius-1 (3-bit) rule."""
    table = {}
    for pattern_id in range(8):
        left = (pattern_id >> 2) & 1
        center = (pattern_id >> 1) & 1
        right = pattern_id & 1
        table[pattern_id] = rule_function(left, center, right)
    return table


def build_rule_table_radius2(rule_function):
    """Build lookup table for radius-2 (5-bit) rule."""
    table = {}
    for pattern_id in range(32):
        left2 = (pattern_id >> 4) & 1
        left1 = (pattern_id >> 3) & 1
        center = (pattern_id >> 2) & 1
        right1 = (pattern_id >> 1) & 1
        right2 = pattern_id & 1
        table[pattern_id] = rule_function(left2, left1, center, right1, right2)
    return table


# =============================================================================
# Pattern ID Computation
# =============================================================================

def compute_pattern_ids_radius1(row):
    """Compute pattern IDs for radius-1 (3-bit neighborhoods)."""
    left = np.roll(row, 1)
    center = row
    right = np.roll(row, -1)
    return (4 * left + 2 * center + right).astype(np.int64)


def compute_pattern_ids_radius2(row):
    """Compute pattern IDs for radius-2 (5-bit neighborhoods)."""
    left2 = np.roll(row, 2)
    left1 = np.roll(row, 1)
    center = row
    right1 = np.roll(row, -1)
    right2 = np.roll(row, -2)
    return (16 * left2 + 8 * left1 + 4 * center + 2 * right1 + right2).astype(np.int64)


def compute_pattern_ids_torch_radius1(row):
    """Compute pattern IDs for radius-1 using torch (for GPU)."""
    left = torch.roll(row, 1, dims=-1)
    center = row
    right = torch.roll(row, -1, dims=-1)
    return (4 * left + 2 * center + right).long()


def compute_pattern_ids_torch_radius2(row):
    """Compute pattern IDs for radius-2 using torch (for GPU)."""
    left2 = torch.roll(row, 2, dims=-1)
    left1 = torch.roll(row, 1, dims=-1)
    center = row
    right1 = torch.roll(row, -1, dims=-1)
    right2 = torch.roll(row, -2, dims=-1)
    return (16 * left2 + 8 * left1 + 4 * center + 2 * right1 + right2).long()


# =============================================================================
# CA Step Functions
# =============================================================================

def apply_rule(row, rule_table, radius):
    """Apply CA rule to get next row."""
    if radius == 1:
        pattern_ids = compute_pattern_ids_radius1(row)
    elif radius == 2:
        pattern_ids = compute_pattern_ids_radius2(row)
    else:
        raise ValueError(f"Unsupported radius: {radius}")

    return np.array([rule_table[pid] for pid in pattern_ids], dtype=np.int64)


# =============================================================================
# Data Generation
# =============================================================================

class CADataGenerator:
    """
    Generates cellular automata sequences for training and testing.

    Args:
        rule_function: The rule function to apply (e.g., rule30, radius2_rule_d)
        radius: Neighborhood radius (1 for 3-bit, 2 for 5-bit neighborhoods)
        width: Grid width (default 101)
        num_steps: Number of timesteps to generate (default 4)
    """

    def __init__(self, rule_function, radius, width=101, num_steps=4):
        self.rule_function = rule_function
        self.radius = radius
        self.width = width
        self.num_steps = num_steps

        # Build rule table from function
        if radius == 1:
            self.rule_table = build_rule_table_radius1(rule_function)
            self.num_patterns = 8
            self.compute_pattern_ids = compute_pattern_ids_radius1
            self.compute_pattern_ids_torch = compute_pattern_ids_torch_radius1
        elif radius == 2:
            self.rule_table = build_rule_table_radius2(rule_function)
            self.num_patterns = 32
            self.compute_pattern_ids = compute_pattern_ids_radius2
            self.compute_pattern_ids_torch = compute_pattern_ids_torch_radius2
        else:
            raise ValueError(f"Unsupported radius: {radius}. Use 1 or 2.")

    def generate_sequences(self, num_samples, seed=42):
        """
        Generate CA sequences.

        Returns:
            sequences: (num_samples, num_steps+1, width) array
        """
        np.random.seed(seed)
        sequences = []

        for _ in range(num_samples):
            row = np.random.randint(0, 2, self.width, dtype=np.int64)
            sequence = [row.copy()]

            for _ in range(self.num_steps):
                row = apply_rule(row, self.rule_table, self.radius)
                sequence.append(row.copy())

            sequences.append(np.stack(sequence))

        return np.array(sequences)

    def get_train_data(self, num_samples=20000, seed=42):
        """Generate training data."""
        return self.generate_sequences(num_samples, seed)

    def get_test_data(self, num_samples=2000, seed=999):
        """Generate test data (different seed)."""
        return self.generate_sequences(num_samples, seed)

    def pattern_to_bits(self, pattern_id):
        """Convert pattern ID to bit array."""
        if self.radius == 1:
            return np.array([(pattern_id >> (2-i)) & 1 for i in range(3)])
        else:
            return np.array([(pattern_id >> (4-i)) & 1 for i in range(5)])

    def get_pattern_output(self, pattern_id):
        """Get the rule output for a pattern."""
        return self.rule_table[pattern_id]
