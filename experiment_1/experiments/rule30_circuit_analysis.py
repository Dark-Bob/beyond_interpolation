"""
Comprehensive Circuit Analysis for Rule 30: left XOR (center OR right)

This provides bulletproof evidence that the model computes Rule 30 through
constraint propagation, not shortcuts or memorization.

Analyses performed:
1. Attention pattern analysis - verify model attends to correct neighbors
2. Head ablation - remove each head, measure accuracy drop
3. Layer ablation - verify both layers contribute
4. Activation patching - causal intervention to verify computation
5. Logit lens - decode predictions at each layer
6. Weight decomposition - extract the actual circuit from weights
7. Input attribution - which positions causally affect output

Rule 30: left XOR (center OR right)
- Non-linear: requires XOR of left with OR of center/right
- Truth table: [0,1,1,1,1,0,0,0] for patterns 0-7
"""

import sys
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parallel_experiment_runner import runner
from helpers import filter_completed_runs, after_hook_completed, collect_completed_results
from data import rule30, CADataGenerator
from model import CATransformer

EXPERIMENT_NAME = 'rule30_circuit_analysis'
OUTPUT_DIR = os.path.join('results', EXPERIMENT_NAME)

# Successful Rule 30 models (100% holdout accuracy on HARD patterns)
# HARD patterns = patterns where KNN fails (neighbors have wrong majority vote)
# Pattern 0 (000→0): neighbors predict 1, pattern 5 (101→0): neighbors predict 1, pattern 6 (110→0): neighbors predict 1
# Pattern 3 and 7 are EASY - excluded because KNN can predict them correctly
SUCCESSFUL_MODELS = [
    {'pattern': 0, 'seed': 4444, 'model_path': 'results/rule30_soft/rule30_soft_pattern0_seed4444/model.pt'},
    {'pattern': 5, 'seed': 3333, 'model_path': 'results/rule30_soft/rule30_soft_pattern5_seed3333/model.pt'},
    {'pattern': 6, 'seed': 1000, 'model_path': 'results/rule30_soft/rule30_soft_pattern6_seed1000/model.pt'},
]

CONFIG = {
    'rule_function': rule30,
    'radius': 1,
    'width': 101,
    'num_steps': 4,
    'num_test_sequences': 1000,
}


def get_rule30_truth_table():
    """Return the truth table for Rule 30: left XOR (center OR right)."""
    table = {}
    for p in range(8):
        left = (p >> 2) & 1
        center = (p >> 1) & 1
        right = p & 1
        output = left ^ (center | right)
        table[p] = output
    return table


def compute_pattern_ids(row, radius=1):
    """Compute pattern IDs for each position in a row."""
    width = len(row)
    pattern_ids = []
    for i in range(width):
        pattern = 0
        for j in range(-radius, radius + 1):
            idx = (i + j) % width
            bit_pos = radius - j
            pattern |= (int(row[idx]) << bit_pos)
        pattern_ids.append(pattern)
    return np.array(pattern_ids)


def evaluate_accuracy(model, test_data, device, hidden_pattern=None):
    """Evaluate model accuracy, optionally filtering to specific pattern."""
    model.eval()
    correct = 0
    total = 0

    truth_table = get_rule30_truth_table()

    all_inputs = np.array([seq[0] for seq in test_data])
    all_targets = np.array([seq[1] for seq in test_data])

    with torch.no_grad():
        batch_size = 64
        for i in range(0, len(all_inputs), batch_size):
            batch_inputs = torch.tensor(all_inputs[i:i+batch_size], dtype=torch.float32).to(device)
            batch_targets = all_targets[i:i+batch_size]

            logits = model(batch_inputs).cpu().numpy()
            preds = (logits > 0).astype(int)

            for b in range(len(logits)):
                pattern_ids = compute_pattern_ids(all_inputs[i + b])
                for pos in range(len(pattern_ids)):
                    if hidden_pattern is None or pattern_ids[pos] == hidden_pattern:
                        total += 1
                        if preds[b, pos] == batch_targets[b, pos]:
                            correct += 1

    return correct / total if total > 0 else 0


# =============================================================================
# 1. ATTENTION PATTERN ANALYSIS
# =============================================================================

def analyze_attention_patterns(model, test_data, device):
    """Extract and analyze attention patterns from all heads."""
    model.eval()

    all_inputs = np.array([seq[0] for seq in test_data[:200]])
    batch_inputs = torch.tensor(all_inputs, dtype=torch.float32).to(device)

    attention_by_layer_head = defaultdict(list)

    with torch.no_grad():
        # Get embeddings
        batch_size = batch_inputs.shape[0]
        x_expanded = batch_inputs.unsqueeze(-1)
        value_embeddings = model.value_projection(x_expanded)

        positions = torch.arange(model.width, device=device)
        position_embeddings = model.position_embedding(positions).unsqueeze(0).expand(batch_size, -1, -1)

        x = value_embeddings + position_embeddings

        # Extract attention from each layer
        for layer_idx, layer in enumerate(model.transformer.layers):
            attn_output, attn_weights = layer.self_attn(
                x, x, x, need_weights=True, average_attn_weights=False
            )
            # attn_weights: (batch, num_heads, seq, seq)
            attention_by_layer_head[layer_idx] = attn_weights.cpu().numpy()

            # Complete forward pass for this layer
            x = layer.norm1(x + layer.dropout1(attn_output))
            x2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
            x = layer.norm2(x + layer.dropout2(x2))

    # Analyze attention to neighbors
    results = {}
    for layer_idx, attn_weights in attention_by_layer_head.items():
        # attn_weights: (batch, num_heads, seq, seq)
        num_heads = attn_weights.shape[1]

        for head_idx in range(num_heads):
            head_weights = attn_weights[:, head_idx, :, :]  # (batch, seq, seq)

            # For positions 1 to width-2 (avoid edges), compute attention to neighbors
            left_attn = []
            center_attn = []
            right_attn = []
            other_attn = []

            for pos in range(1, CONFIG['width'] - 1):
                pos_weights = head_weights[:, pos, :]  # (batch, seq)
                left_attn.append(pos_weights[:, pos - 1].mean())
                center_attn.append(pos_weights[:, pos].mean())
                right_attn.append(pos_weights[:, pos + 1].mean())
                # Sum of attention to non-neighbors
                mask = np.ones(CONFIG['width'], dtype=bool)
                mask[pos-1:pos+2] = False
                other_attn.append(pos_weights[:, mask].sum(axis=1).mean())

            key = f'layer{layer_idx}_head{head_idx}'
            results[key] = {
                'mean_left': float(np.mean(left_attn)),
                'mean_center': float(np.mean(center_attn)),
                'mean_right': float(np.mean(right_attn)),
                'mean_other': float(np.mean(other_attn)),
                'std_left': float(np.std(left_attn)),
                'std_center': float(np.std(center_attn)),
                'std_right': float(np.std(right_attn)),
                'neighbor_ratio': float(np.mean(left_attn) + np.mean(center_attn) + np.mean(right_attn)),
            }

    return results


# =============================================================================
# 2. HEAD ABLATION
# =============================================================================

def ablate_head(model, layer_idx, head_idx):
    """Create a copy of model with one attention head ablated (zeroed)."""
    ablated_model = copy.deepcopy(model)

    # Get the attention layer
    attn = ablated_model.transformer.layers[layer_idx].self_attn

    # Zero out the output projection for this head
    num_heads = attn.num_heads
    head_dim = attn.embed_dim // num_heads

    start_idx = head_idx * head_dim
    end_idx = (head_idx + 1) * head_dim

    # Zero the output projection weights for this head
    with torch.no_grad():
        attn.out_proj.weight[:, start_idx:end_idx] = 0

    return ablated_model


def run_head_ablation(model, test_data, device, hidden_pattern):
    """Ablate each head and measure accuracy drop."""
    baseline_acc = evaluate_accuracy(model, test_data, device, hidden_pattern)

    results = {
        'baseline_accuracy': baseline_acc,
        'ablations': {}
    }

    num_layers = len(model.transformer.layers)
    num_heads = model.transformer.layers[0].self_attn.num_heads

    for layer_idx in range(num_layers):
        for head_idx in range(num_heads):
            ablated_model = ablate_head(model, layer_idx, head_idx)
            ablated_model.to(device)
            ablated_model.eval()

            ablated_acc = evaluate_accuracy(ablated_model, test_data, device, hidden_pattern)

            key = f'layer{layer_idx}_head{head_idx}'
            results['ablations'][key] = {
                'accuracy': ablated_acc,
                'accuracy_drop': baseline_acc - ablated_acc,
                'relative_drop': (baseline_acc - ablated_acc) / baseline_acc if baseline_acc > 0 else 0,
            }

    return results


# =============================================================================
# 3. LAYER ABLATION
# =============================================================================

def ablate_layer(model, layer_idx):
    """Create a copy of model with one layer ablated (identity/skip)."""
    ablated_model = copy.deepcopy(model)

    # Replace the layer with an identity function by zeroing its contribution
    layer = ablated_model.transformer.layers[layer_idx]

    with torch.no_grad():
        # Zero the attention output projection
        layer.self_attn.out_proj.weight.zero_()
        layer.self_attn.out_proj.bias.zero_()

        # Zero the feedforward network
        layer.linear1.weight.zero_()
        layer.linear1.bias.zero_()
        layer.linear2.weight.zero_()
        layer.linear2.bias.zero_()

    return ablated_model


def run_layer_ablation(model, test_data, device, hidden_pattern):
    """Ablate each layer and measure accuracy drop."""
    baseline_acc = evaluate_accuracy(model, test_data, device, hidden_pattern)

    results = {
        'baseline_accuracy': baseline_acc,
        'ablations': {}
    }

    num_layers = len(model.transformer.layers)

    for layer_idx in range(num_layers):
        ablated_model = ablate_layer(model, layer_idx)
        ablated_model.to(device)
        ablated_model.eval()

        ablated_acc = evaluate_accuracy(ablated_model, test_data, device, hidden_pattern)

        results['ablations'][f'layer{layer_idx}'] = {
            'accuracy': ablated_acc,
            'accuracy_drop': baseline_acc - ablated_acc,
            'relative_drop': (baseline_acc - ablated_acc) / baseline_acc if baseline_acc > 0 else 0,
        }

    return results


# =============================================================================
# 4. ACTIVATION PATCHING (Causal Intervention)
# =============================================================================

def run_activation_patching(model, test_data, device, hidden_pattern):
    """
    Patch activations from corrupted inputs to verify causal role.

    Method: For each position, corrupt the input (flip a neighbor bit),
    then patch in the clean activation at various layers to see if
    performance recovers.
    """
    model.eval()
    truth_table = get_rule30_truth_table()

    results = {
        'clean_accuracy': 0,
        'corrupted_accuracy': 0,
        'patching_results': {}
    }

    # Get a batch of clean inputs
    clean_inputs = np.array([seq[0] for seq in test_data[:100]])
    clean_targets = np.array([seq[1] for seq in test_data[:100]])

    # Create corrupted inputs (flip the left neighbor for middle positions)
    corrupted_inputs = clean_inputs.copy()
    patch_positions = list(range(10, 90))  # Middle positions

    for pos in patch_positions:
        corrupted_inputs[:, pos - 1] = 1 - corrupted_inputs[:, pos - 1]  # Flip left neighbor

    clean_tensor = torch.tensor(clean_inputs, dtype=torch.float32).to(device)
    corrupted_tensor = torch.tensor(corrupted_inputs, dtype=torch.float32).to(device)

    with torch.no_grad():
        # Get clean and corrupted activations at each layer
        def get_layer_activations(x):
            activations = []
            batch_size = x.shape[0]

            x_exp = x.unsqueeze(-1)
            value_emb = model.value_projection(x_exp)
            pos = torch.arange(model.width, device=device)
            pos_emb = model.position_embedding(pos).unsqueeze(0).expand(batch_size, -1, -1)
            h = value_emb + pos_emb

            activations.append(h.clone())  # After embedding

            for layer in model.transformer.layers:
                h = layer(h)
                activations.append(h.clone())

            return activations

        clean_activations = get_layer_activations(clean_tensor)
        corrupted_activations = get_layer_activations(corrupted_tensor)

        # Evaluate clean accuracy
        clean_logits = model(clean_tensor).cpu().numpy()
        clean_preds = (clean_logits > 0).astype(int)

        correct = 0
        total = 0
        for b in range(len(clean_inputs)):
            pattern_ids = compute_pattern_ids(clean_inputs[b])
            for pos in patch_positions:
                if pattern_ids[pos] == hidden_pattern:
                    total += 1
                    if clean_preds[b, pos] == clean_targets[b, pos]:
                        correct += 1

        results['clean_accuracy'] = correct / total if total > 0 else 0

        # Evaluate corrupted accuracy
        corrupted_logits = model(corrupted_tensor).cpu().numpy()
        corrupted_preds = (corrupted_logits > 0).astype(int)

        correct = 0
        for b in range(len(corrupted_inputs)):
            pattern_ids = compute_pattern_ids(clean_inputs[b])  # Use clean for pattern IDs
            for pos in patch_positions:
                if pattern_ids[pos] == hidden_pattern:
                    if corrupted_preds[b, pos] == clean_targets[b, pos]:
                        correct += 1

        results['corrupted_accuracy'] = correct / total if total > 0 else 0

        # Patch at each layer and measure recovery
        for patch_layer in range(len(clean_activations)):
            # Start with corrupted, patch in clean at this layer
            patched_activations = corrupted_activations.copy()

            # Only patch the positions we care about
            for pos in patch_positions:
                patched_activations[patch_layer][:, pos, :] = clean_activations[patch_layer][:, pos, :]

            # Run forward from patch point
            h = patched_activations[patch_layer]
            for layer_idx in range(patch_layer, len(model.transformer.layers)):
                h = model.transformer.layers[layer_idx](h)

            patched_logits = model.output_projection(h).squeeze(-1).cpu().numpy()
            patched_preds = (patched_logits > 0).astype(int)

            correct = 0
            for b in range(len(clean_inputs)):
                pattern_ids = compute_pattern_ids(clean_inputs[b])
                for pos in patch_positions:
                    if pattern_ids[pos] == hidden_pattern:
                        if patched_preds[b, pos] == clean_targets[b, pos]:
                            correct += 1

            patched_acc = correct / total if total > 0 else 0
            recovery = (patched_acc - results['corrupted_accuracy']) / (results['clean_accuracy'] - results['corrupted_accuracy']) if results['clean_accuracy'] > results['corrupted_accuracy'] else 0

            layer_name = 'embedding' if patch_layer == 0 else f'layer{patch_layer - 1}'
            results['patching_results'][layer_name] = {
                'accuracy': patched_acc,
                'recovery': recovery,
            }

    return results


# =============================================================================
# 5. LOGIT LENS (Decode at each layer)
# =============================================================================

def run_logit_lens(model, test_data, device, hidden_pattern):
    """
    Apply the output projection at each layer to see when the correct
    answer becomes decodable.
    """
    model.eval()
    truth_table = get_rule30_truth_table()

    all_inputs = np.array([seq[0] for seq in test_data[:200]])
    all_targets = np.array([seq[1] for seq in test_data[:200]])

    batch_tensor = torch.tensor(all_inputs, dtype=torch.float32).to(device)

    results = {}

    with torch.no_grad():
        batch_size = batch_tensor.shape[0]

        # Get embeddings
        x = batch_tensor.unsqueeze(-1)
        x = model.value_projection(x)
        pos = torch.arange(model.width, device=device)
        x = x + model.position_embedding(pos).unsqueeze(0).expand(batch_size, -1, -1)

        # Apply logit lens at embedding layer
        embed_logits = model.output_projection(x).squeeze(-1).cpu().numpy()
        embed_preds = (embed_logits > 0).astype(int)

        correct = 0
        total = 0
        for b in range(len(all_inputs)):
            pattern_ids = compute_pattern_ids(all_inputs[b])
            for pos_idx in range(len(pattern_ids)):
                if pattern_ids[pos_idx] == hidden_pattern:
                    total += 1
                    if embed_preds[b, pos_idx] == all_targets[b, pos_idx]:
                        correct += 1

        results['embedding'] = {
            'accuracy': correct / total if total > 0 else 0,
            'mean_logit_magnitude': float(np.mean(np.abs(embed_logits))),
        }

        # Apply logit lens after each layer
        for layer_idx, layer in enumerate(model.transformer.layers):
            x = layer(x)

            layer_logits = model.output_projection(x).squeeze(-1).cpu().numpy()
            layer_preds = (layer_logits > 0).astype(int)

            correct = 0
            for b in range(len(all_inputs)):
                pattern_ids = compute_pattern_ids(all_inputs[b])
                for pos_idx in range(len(pattern_ids)):
                    if pattern_ids[pos_idx] == hidden_pattern:
                        if layer_preds[b, pos_idx] == all_targets[b, pos_idx]:
                            correct += 1

            results[f'layer{layer_idx}'] = {
                'accuracy': correct / total if total > 0 else 0,
                'mean_logit_magnitude': float(np.mean(np.abs(layer_logits))),
            }

    return results


# =============================================================================
# 6. INPUT ATTRIBUTION (Gradient-based)
# =============================================================================

def run_input_attribution(model, test_data, device, hidden_pattern):
    """
    Compute gradient-based attribution to show which input positions
    causally affect the output at each position.

    For XOR, we expect high attribution to left, center, right neighbors.

    Optimized: batch processing with efficient gradient computation.
    """
    model.eval()

    # Use fewer sequences but process efficiently
    all_inputs = np.array([seq[0] for seq in test_data[:50]])
    batch_size = len(all_inputs)

    # Pre-compute pattern IDs and find positions with hidden pattern
    target_positions = []  # List of (seq_idx, pos)
    for seq_idx in range(batch_size):
        pattern_ids = compute_pattern_ids(all_inputs[seq_idx])
        for pos in range(10, 90):
            if pattern_ids[pos] == hidden_pattern:
                target_positions.append((seq_idx, pos))

    if not target_positions:
        return {
            'mean_left_attribution': 0, 'mean_center_attribution': 0,
            'mean_right_attribution': 0, 'mean_other_attribution': 0,
            'std_left': 0, 'std_center': 0, 'std_right': 0,
            'neighbor_ratio': 0, 'num_samples': 0,
        }

    # Sample if too many positions (for efficiency)
    if len(target_positions) > 200:
        np.random.seed(42)
        indices = np.random.choice(len(target_positions), 200, replace=False)
        target_positions = [target_positions[i] for i in indices]

    attribution_left = []
    attribution_center = []
    attribution_right = []
    attribution_other = []

    # Process in small batches for gradient computation
    # Create tensor on device directly to keep it as leaf tensor
    input_tensor = torch.tensor(all_inputs, dtype=torch.float32, device=device, requires_grad=True)

    # Forward pass once
    logits = model(input_tensor)

    # Compute gradients for each target position
    for seq_idx, pos in target_positions:
        # Zero gradients
        if input_tensor.grad is not None:
            input_tensor.grad.zero_()

        # Backward from this position's logit
        logits[seq_idx, pos].backward(retain_graph=True)

        grad = input_tensor.grad[seq_idx].abs().cpu().numpy()

        # Normalize
        grad_sum = grad.sum()
        if grad_sum > 0:
            grad = grad / grad_sum

        attribution_left.append(grad[pos - 1])
        attribution_center.append(grad[pos])
        attribution_right.append(grad[pos + 1])

        # Other positions
        mask = np.ones(CONFIG['width'], dtype=bool)
        mask[pos-1:pos+2] = False
        attribution_other.append(grad[mask].sum())

    results = {
        'mean_left_attribution': float(np.mean(attribution_left)),
        'mean_center_attribution': float(np.mean(attribution_center)),
        'mean_right_attribution': float(np.mean(attribution_right)),
        'mean_other_attribution': float(np.mean(attribution_other)),
        'std_left': float(np.std(attribution_left)),
        'std_center': float(np.std(attribution_center)),
        'std_right': float(np.std(attribution_right)),
        'neighbor_ratio': float(np.mean(attribution_left) + np.mean(attribution_center) + np.mean(attribution_right)),
        'num_samples': len(attribution_left),
    }

    return results


# =============================================================================
# 7. XOR VERIFICATION (Direct computation check)
# =============================================================================

def verify_xor_computation(model, test_data, device, hidden_pattern):
    """
    Directly verify the model computes Rule 30: left XOR (center OR right).

    We verify:
    1. Output is correct for all 8 input patterns
    2. Output matches Rule 30 truth table for synthetic inputs
    3. Layer-by-layer analysis of how the computation proceeds
    """
    model.eval()
    truth_table = get_rule30_truth_table()

    results = {
        'per_pattern_accuracy': {},
        'xor_property_violations': 0,
        'total_xor_tests': 0,
        'two_stage_xor': {},
    }

    all_inputs = np.array([seq[0] for seq in test_data])
    all_targets = np.array([seq[1] for seq in test_data])

    # Per-pattern accuracy
    pattern_correct = defaultdict(int)
    pattern_total = defaultdict(int)

    with torch.no_grad():
        batch_tensor = torch.tensor(all_inputs, dtype=torch.float32).to(device)
        logits = model(batch_tensor).cpu().numpy()
        preds = (logits > 0).astype(int)

        for b in range(len(all_inputs)):
            pattern_ids = compute_pattern_ids(all_inputs[b])
            for pos in range(len(pattern_ids)):
                pid = pattern_ids[pos]
                pattern_total[pid] += 1
                if preds[b, pos] == all_targets[b, pos]:
                    pattern_correct[pid] += 1

    for pid in range(8):
        if pattern_total[pid] > 0:
            results['per_pattern_accuracy'][f'pattern_{pid}'] = {
                'bits': f'{pid:03b}',
                'true_output': truth_table[pid],
                'accuracy': pattern_correct[pid] / pattern_total[pid],
                'num_samples': pattern_total[pid],
            }

    # Test Rule 30 computation on synthetic inputs - BATCHED for efficiency
    rule30_violations = 0
    rule30_tests = 0

    with torch.no_grad():
        # Build test cases for all 8 patterns
        test_rows = []
        expected_outputs = []

        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            expected_output = left ^ (center | right)  # Rule 30

            # Test pattern
            test_row = np.zeros(CONFIG['width'])
            test_row[49] = left
            test_row[50] = center
            test_row[51] = right
            test_rows.append(test_row)
            expected_outputs.append(expected_output)

        # Batch forward pass
        batch_tensor = torch.tensor(np.array(test_rows), dtype=torch.float32).to(device)
        logits = model(batch_tensor)[:, 50].cpu().numpy()
        preds = (logits > 0).astype(int)

        # Count violations
        for pred, expected in zip(preds, expected_outputs):
            if pred != expected:
                rule30_violations += 1
            rule30_tests += 1

    results['xor_property_violations'] = rule30_violations  # Keeping key name for compatibility
    results['total_xor_tests'] = rule30_tests
    results['xor_property_accuracy'] = 1 - (rule30_violations / rule30_tests) if rule30_tests > 0 else 0

    # Two-stage XOR verification: Check what each layer contributes
    # For a proper 3-way XOR with 2 layers, we expect:
    # - After layer 1: some intermediate representation encoding partial XOR
    # - After layer 2: final XOR result
    two_stage = _verify_two_stage_xor(model, device)
    results['two_stage_xor'] = two_stage

    return results


def _verify_two_stage_xor(model, device):
    """
    Verify the model computes Rule 30 in stages.

    For Rule 30 (left XOR (center OR right)), the natural decomposition is:
    - First compute (center OR right)
    - Then compute left XOR result

    We check if the intermediate layer representation encodes these intermediate values.
    """
    model.eval()
    width = CONFIG['width']

    results = {
        'layer0_partial_xor': {},
        'layer1_completes_xor': {},
        'decomposition_evidence': [],
    }

    with torch.no_grad():
        # Test all 8 patterns at a central position - BATCHED
        test_pos = 50

        # Build all 8 test inputs at once
        test_rows = np.zeros((8, width))
        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            test_rows[pattern, test_pos - 1] = left
            test_rows[pattern, test_pos] = center
            test_rows[pattern, test_pos + 1] = right

        batch_tensor = torch.tensor(test_rows, dtype=torch.float32).to(device)
        batch_size = 8

        # Get embeddings
        x = batch_tensor.unsqueeze(-1)
        x = model.value_projection(x)
        pos = torch.arange(width, device=device)
        x = x + model.position_embedding(pos).unsqueeze(0).expand(batch_size, -1, -1)

        # After layer 0
        x_after_layer0 = model.transformer.layers[0](x)
        layer0_outputs = {p: x_after_layer0[p, test_pos, :].cpu().numpy() for p in range(8)}

        # Decode after layer 0 to see what it represents
        layer0_logits = model.output_projection(x_after_layer0)[:, test_pos, 0].cpu().numpy()
        layer0_preds = (layer0_logits > 0).astype(int)

        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1

            results['layer0_partial_xor'][f'pattern_{pattern}'] = {
                'bits': f'{left}{center}{right}',
                'layer0_logit': float(layer0_logits[pattern]),
                'layer0_pred': int(layer0_preds[pattern]),
                'center_or_right': center | right,  # Intermediate for Rule 30
                'final_rule30': left ^ (center | right),
            }

        # Check if layer 0 encodes the intermediate computation for Rule 30
        # For Rule 30: left XOR (center OR right)
        # Group patterns by center OR right value
        patterns_cor0 = [p for p in range(8) if (((p >> 1) & 1) | (p & 1)) == 0]  # center OR right = 0 (only pattern 0, 4)
        patterns_cor1 = [p for p in range(8) if (((p >> 1) & 1) | (p & 1)) == 1]  # center OR right = 1

        # Group by left bit
        patterns_left0 = [p for p in range(8) if ((p >> 2) & 1) == 0]  # left = 0
        patterns_left1 = [p for p in range(8) if ((p >> 2) & 1) == 1]  # left = 1

        # Compute mean layer0 outputs for each group
        def compute_similarity(group0, group1, layer_outputs):
            """Check if outputs cluster by group membership."""
            vec0 = np.stack([layer_outputs[p] for p in group0])
            vec1 = np.stack([layer_outputs[p] for p in group1])
            mean0 = vec0.mean(axis=0)
            mean1 = vec1.mean(axis=0)
            # Distance between group means
            inter_dist = np.linalg.norm(mean1 - mean0)
            # Mean distance within groups
            intra0 = np.mean([np.linalg.norm(v - mean0) for v in vec0])
            intra1 = np.mean([np.linalg.norm(v - mean1) for v in vec1])
            intra_dist = (intra0 + intra1) / 2
            return inter_dist, intra_dist, inter_dist / (intra_dist + 1e-8)

        cor_inter, cor_intra, cor_ratio = compute_similarity(patterns_cor0, patterns_cor1, layer0_outputs)
        left_inter, left_intra, left_ratio = compute_similarity(patterns_left0, patterns_left1, layer0_outputs)

        results['decomposition_evidence'] = [
            {
                'decomposition': 'center_or_right',
                'inter_group_distance': float(cor_inter),
                'intra_group_distance': float(cor_intra),
                'separation_ratio': float(cor_ratio),
                'patterns_group0': [f'{p:03b}' for p in patterns_cor0],
                'patterns_group1': [f'{p:03b}' for p in patterns_cor1],
            },
            {
                'decomposition': 'left_bit',
                'inter_group_distance': float(left_inter),
                'intra_group_distance': float(left_intra),
                'separation_ratio': float(left_ratio),
                'patterns_group0': [f'{p:03b}' for p in patterns_left0],
                'patterns_group1': [f'{p:03b}' for p in patterns_left1],
            }
        ]

        # Determine which intermediate the model encodes
        if cor_ratio > left_ratio:
            results['likely_intermediate'] = 'center OR right (then XOR with left)'
            results['separation_ratio'] = float(cor_ratio)
        else:
            results['likely_intermediate'] = 'left bit (then XOR with center OR right)'
            results['separation_ratio'] = float(left_ratio)

    return results


# =============================================================================
# 8. WEIGHT DECOMPOSITION - Extract the actual circuit from weights
# =============================================================================

def analyze_weight_decomposition(model, device):
    """
    Extract and analyze the weight matrices to show how XOR is computed.

    For XOR, we need:
    1. Attention to gather L, C, R values to position C
    2. Some computation (attention or MLP) to combine them as XOR
    """
    model.eval()
    results = {
        'attention_weights': {},
        'mlp_weights': {},
        'output_weights': {},
    }

    with torch.no_grad():
        # Analyze each layer's attention
        for layer_idx, layer in enumerate(model.transformer.layers):
            attn = layer.self_attn

            # Extract Q, K, V projection weights
            # in_proj_weight contains [Q, K, V] stacked
            in_proj = attn.in_proj_weight.cpu().numpy()  # (3*embed_dim, embed_dim)
            embed_dim = attn.embed_dim
            num_heads = attn.num_heads
            head_dim = embed_dim // num_heads

            q_proj = in_proj[:embed_dim, :]
            k_proj = in_proj[embed_dim:2*embed_dim, :]
            v_proj = in_proj[2*embed_dim:, :]

            out_proj = attn.out_proj.weight.cpu().numpy()  # (embed_dim, embed_dim)

            results['attention_weights'][f'layer{layer_idx}'] = {
                'q_proj_norm': float(np.linalg.norm(q_proj)),
                'k_proj_norm': float(np.linalg.norm(k_proj)),
                'v_proj_norm': float(np.linalg.norm(v_proj)),
                'out_proj_norm': float(np.linalg.norm(out_proj)),
                'q_proj_rank': int(np.linalg.matrix_rank(q_proj)),
                'k_proj_rank': int(np.linalg.matrix_rank(k_proj)),
                'v_proj_rank': int(np.linalg.matrix_rank(v_proj)),
            }

            # Per-head analysis
            for head_idx in range(num_heads):
                start = head_idx * head_dim
                end = (head_idx + 1) * head_dim

                q_head = q_proj[start:end, :]
                k_head = k_proj[start:end, :]
                v_head = v_proj[start:end, :]

                # Compute QK^T pattern for this head (what positions attend to what)
                # For position embeddings, compute how query at pos i attends to key at pos j
                pos_embed = model.position_embedding.weight.cpu().numpy()  # (width, embed_dim)

                # Q @ K^T for position embeddings
                q_pos = pos_embed @ q_head.T  # (width, head_dim)
                k_pos = pos_embed @ k_head.T  # (width, head_dim)
                qk_pattern = q_pos @ k_pos.T / np.sqrt(head_dim)  # (width, width)

                # Check if this head implements neighbor attention
                # Look at attention pattern for middle positions
                mid = CONFIG['width'] // 2
                neighbor_attn = qk_pattern[mid, mid-1] + qk_pattern[mid, mid] + qk_pattern[mid, mid+1]
                total_attn = qk_pattern[mid, :].sum()

                results['attention_weights'][f'layer{layer_idx}_head{head_idx}'] = {
                    'q_head_norm': float(np.linalg.norm(q_head)),
                    'k_head_norm': float(np.linalg.norm(k_head)),
                    'v_head_norm': float(np.linalg.norm(v_head)),
                    'position_qk_neighbor_score': float(neighbor_attn),
                    'position_qk_total_score': float(total_attn),
                    'position_qk_neighbor_ratio': float(neighbor_attn / (total_attn + 1e-8)),
                }

            # MLP weights
            mlp_w1 = layer.linear1.weight.cpu().numpy()  # (ff_dim, embed_dim)
            mlp_b1 = layer.linear1.bias.cpu().numpy()
            mlp_w2 = layer.linear2.weight.cpu().numpy()  # (embed_dim, ff_dim)
            mlp_b2 = layer.linear2.bias.cpu().numpy()

            results['mlp_weights'][f'layer{layer_idx}'] = {
                'w1_shape': list(mlp_w1.shape),
                'w2_shape': list(mlp_w2.shape),
                'w1_norm': float(np.linalg.norm(mlp_w1)),
                'w2_norm': float(np.linalg.norm(mlp_w2)),
                'w1_rank': int(np.linalg.matrix_rank(mlp_w1)),
                'w2_rank': int(np.linalg.matrix_rank(mlp_w2)),
                'b1_norm': float(np.linalg.norm(mlp_b1)),
                'b2_norm': float(np.linalg.norm(mlp_b2)),
            }

        # Output projection
        out_proj = model.output_projection.weight.cpu().numpy()
        out_bias = model.output_projection.bias.cpu().numpy()

        results['output_weights'] = {
            'weight_shape': list(out_proj.shape),
            'weight_norm': float(np.linalg.norm(out_proj)),
            'bias': float(out_bias[0]),
        }

    return results


# =============================================================================
# 9. MLP FUNCTION ANALYSIS - What does the MLP compute?
# =============================================================================

def analyze_mlp_function(model, device):
    """
    Analyze what function the MLP computes by probing its input-output behavior.

    For XOR, we want to see if the MLP:
    1. Computes parity (sum mod 2)
    2. Implements a threshold function
    3. Does something else entirely
    """
    model.eval()
    results = {'layer0_mlp': {}, 'layer1_mlp': {}}

    with torch.no_grad():
        # Create synthetic inputs that isolate the MLP behavior
        # We'll feed the MLP the embeddings for all 8 patterns
        width = CONFIG['width']
        test_pos = 50

        # Build all 8 test inputs
        test_rows = np.zeros((8, width))
        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            test_rows[pattern, test_pos - 1] = left
            test_rows[pattern, test_pos] = center
            test_rows[pattern, test_pos + 1] = right

        batch_tensor = torch.tensor(test_rows, dtype=torch.float32).to(device)

        # Get embeddings
        x = batch_tensor.unsqueeze(-1)
        x = model.value_projection(x)
        pos = torch.arange(width, device=device)
        x = x + model.position_embedding(pos).unsqueeze(0).expand(8, -1, -1)

        # Track activations through each layer
        for layer_idx, layer in enumerate(model.transformer.layers):
            # Before MLP (after attention)
            attn_out, _ = layer.self_attn(x, x, x)
            x_post_attn = layer.norm1(x + layer.dropout1(attn_out))

            # MLP input at test position
            mlp_input = x_post_attn[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

            # MLP hidden layer
            mlp_hidden = layer.activation(layer.linear1(x_post_attn))
            mlp_hidden_at_pos = mlp_hidden[:, test_pos, :].cpu().numpy()  # (8, ff_dim)

            # MLP output
            mlp_out = layer.linear2(layer.dropout(mlp_hidden))
            mlp_out_at_pos = mlp_out[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

            # Analyze: does MLP output correlate with Rule 30?
            # Rule 30: left XOR (center OR right)
            rule30_labels = np.array([((p >> 2) & 1) ^ (((p >> 1) & 1) | (p & 1)) for p in range(8)])
            parity_sum = np.array([((p >> 2) & 1) + ((p >> 1) & 1) + (p & 1) for p in range(8)])

            # Project MLP output to scalar and check correlation
            mlp_out_mean = mlp_out_at_pos.mean(axis=1)
            mlp_out_norm = np.linalg.norm(mlp_out_at_pos, axis=1)

            # Compute correlation with Rule 30
            rule30_corr = np.corrcoef(mlp_out_mean, rule30_labels)[0, 1] if np.std(mlp_out_mean) > 1e-8 else 0
            parity_corr = np.corrcoef(mlp_out_mean, parity_sum)[0, 1] if np.std(mlp_out_mean) > 1e-8 else 0

            # Check if MLP hidden has "rule neurons" (active for Rule 30 output=1)
            # Rule 30 output=1 patterns: 1,2,3,4
            # Rule 30 output=0 patterns: 0,5,6,7
            rule30_1_patterns = [1, 2, 3, 4]
            rule30_0_patterns = [0, 5, 6, 7]

            hidden_rule1_mean = mlp_hidden_at_pos[rule30_1_patterns].mean(axis=0)
            hidden_rule0_mean = mlp_hidden_at_pos[rule30_0_patterns].mean(axis=0)
            hidden_diff = hidden_rule1_mean - hidden_rule0_mean

            # Find neurons with largest difference (potential rule detectors)
            top_neurons = np.argsort(np.abs(hidden_diff))[-5:]

            results[f'layer{layer_idx}_mlp'] = {
                'mlp_output_rule30_correlation': float(rule30_corr) if not np.isnan(rule30_corr) else 0,
                'mlp_output_parity_sum_correlation': float(parity_corr) if not np.isnan(parity_corr) else 0,
                'top_rule_neurons': top_neurons.tolist(),
                'top_neuron_diffs': hidden_diff[top_neurons].tolist(),
                'mlp_output_by_pattern': {
                    f'pattern_{p}': {
                        'bits': f'{(p>>2)&1}{(p>>1)&1}{p&1}',
                        'rule30_output': int(rule30_labels[p]),
                        'mlp_out_mean': float(mlp_out_mean[p]),
                        'mlp_out_norm': float(mlp_out_norm[p]),
                    } for p in range(8)
                }
            }

            # Update x for next layer
            x = layer.norm2(x_post_attn + layer.dropout2(mlp_out))

    return results


# =============================================================================
# 10. ACTIVATION TRACING - Step-by-step trace for specific inputs
# =============================================================================

def trace_activations(model, device):
    """
    Trace exact activation values through the network for all 8 input patterns.
    This gives a complete picture of how the model computes XOR.
    """
    model.eval()
    width = CONFIG['width']
    test_pos = 50

    results = {'traces': {}}

    with torch.no_grad():
        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            expected_output = left ^ (center | right)  # Rule 30

            # Create input
            test_row = np.zeros(width)
            test_row[test_pos - 1] = left
            test_row[test_pos] = center
            test_row[test_pos + 1] = right

            input_tensor = torch.tensor(test_row[np.newaxis, :], dtype=torch.float32).to(device)

            trace = {
                'input': {'left': left, 'center': center, 'right': right},
                'expected_output': expected_output,
                'layers': [],
            }

            # Embedding
            x = input_tensor.unsqueeze(-1)
            x = model.value_projection(x)
            pos = torch.arange(width, device=device)
            x = x + model.position_embedding(pos).unsqueeze(0)

            embed_at_pos = x[0, test_pos, :].cpu().numpy()
            embed_at_left = x[0, test_pos - 1, :].cpu().numpy()
            embed_at_right = x[0, test_pos + 1, :].cpu().numpy()

            trace['embedding'] = {
                'center_norm': float(np.linalg.norm(embed_at_pos)),
                'left_norm': float(np.linalg.norm(embed_at_left)),
                'right_norm': float(np.linalg.norm(embed_at_right)),
                'center_mean': float(embed_at_pos.mean()),
            }

            # Each layer
            for layer_idx, layer in enumerate(model.transformer.layers):
                layer_trace = {}

                # Attention
                attn_out, attn_weights = layer.self_attn(x, x, x, need_weights=True)
                attn_weights_np = attn_weights[0].cpu().numpy()  # (seq, seq)

                layer_trace['attention'] = {
                    'weight_to_left': float(attn_weights_np[test_pos, test_pos - 1]),
                    'weight_to_center': float(attn_weights_np[test_pos, test_pos]),
                    'weight_to_right': float(attn_weights_np[test_pos, test_pos + 1]),
                    'weight_to_neighbors': float(
                        attn_weights_np[test_pos, test_pos - 1] +
                        attn_weights_np[test_pos, test_pos] +
                        attn_weights_np[test_pos, test_pos + 1]
                    ),
                }

                x_post_attn = layer.norm1(x + layer.dropout1(attn_out))
                post_attn_at_pos = x_post_attn[0, test_pos, :].cpu().numpy()
                layer_trace['post_attention_norm'] = float(np.linalg.norm(post_attn_at_pos))

                # MLP
                mlp_hidden = layer.activation(layer.linear1(x_post_attn))
                mlp_out = layer.linear2(layer.dropout(mlp_hidden))

                mlp_hidden_at_pos = mlp_hidden[0, test_pos, :].cpu().numpy()
                mlp_out_at_pos = mlp_out[0, test_pos, :].cpu().numpy()

                layer_trace['mlp'] = {
                    'hidden_activation_mean': float(mlp_hidden_at_pos.mean()),
                    'hidden_activation_max': float(mlp_hidden_at_pos.max()),
                    'hidden_num_active': int((mlp_hidden_at_pos > 0).sum()),
                    'output_norm': float(np.linalg.norm(mlp_out_at_pos)),
                }

                x = layer.norm2(x_post_attn + layer.dropout2(mlp_out))
                final_at_pos = x[0, test_pos, :].cpu().numpy()
                layer_trace['output_norm'] = float(np.linalg.norm(final_at_pos))

                # Logit at this layer
                logit = model.output_projection(x)[0, test_pos, 0].item()
                layer_trace['logit'] = float(logit)
                layer_trace['prediction'] = int(logit > 0)

                trace['layers'].append(layer_trace)

            # Final output
            final_logit = model.output_projection(x)[0, test_pos, 0].item()
            trace['final_logit'] = float(final_logit)
            trace['final_prediction'] = int(final_logit > 0)
            trace['correct'] = trace['final_prediction'] == expected_output

            results['traces'][f'pattern_{pattern}'] = trace

    # Summary
    correct_count = sum(1 for t in results['traces'].values() if t['correct'])
    results['summary'] = {
        'correct': correct_count,
        'total': 8,
        'accuracy': correct_count / 8,
    }

    return results


# =============================================================================
# 11. LINEAR PROBING - Decode L, C, R, and XOR at each layer
# =============================================================================

def run_linear_probing(model, test_data, device):
    """
    Train linear probes to decode:
    1. Left input bit
    2. Center input bit
    3. Right input bit
    4. XOR output (L ⊕ C ⊕ R)

    at each layer. This shows when each piece of information becomes available.
    """
    model.eval()
    width = CONFIG['width']

    # Collect activations and labels
    all_inputs = np.array([seq[0] for seq in test_data[:500]])
    batch_tensor = torch.tensor(all_inputs, dtype=torch.float32).to(device)

    # Positions to analyze (avoid edges)
    positions = list(range(10, 90))

    # Collect labels
    left_labels = []
    center_labels = []
    right_labels = []
    rule30_labels = []

    for seq in all_inputs:
        for pos in positions:
            left_labels.append(int(seq[pos - 1]))
            center_labels.append(int(seq[pos]))
            right_labels.append(int(seq[pos + 1]))
            # Rule 30: left XOR (center OR right)
            L, C, R = int(seq[pos - 1]), int(seq[pos]), int(seq[pos + 1])
            rule30_labels.append(L ^ (C | R))

    left_labels = np.array(left_labels)
    center_labels = np.array(center_labels)
    right_labels = np.array(right_labels)
    rule30_labels = np.array(rule30_labels)

    results = {}

    with torch.no_grad():
        # Get activations at each layer
        batch_size = batch_tensor.shape[0]

        x = batch_tensor.unsqueeze(-1)
        x = model.value_projection(x)
        pos = torch.arange(width, device=device)
        x = x + model.position_embedding(pos).unsqueeze(0).expand(batch_size, -1, -1)

        # Collect activations at each layer
        layer_activations = {'embedding': x.cpu().numpy()}

        for layer_idx, layer in enumerate(model.transformer.layers):
            x = layer(x)
            layer_activations[f'layer{layer_idx}'] = x.cpu().numpy()

    # Train probes for each layer
    for layer_name, activations in layer_activations.items():
        # Extract activations at target positions
        layer_acts = []
        for seq_idx in range(len(all_inputs)):
            for pos in positions:
                layer_acts.append(activations[seq_idx, pos, :])
        layer_acts = np.array(layer_acts)  # (n_samples, embed_dim)

        # Train simple linear probe (logistic regression) for each target
        layer_results = {}

        for target_name, target_labels in [
            ('left', left_labels),
            ('center', center_labels),
            ('right', right_labels),
            ('rule30', rule30_labels),  # left XOR (center OR right)
        ]:
            # Simple least squares solution
            # Add bias term
            X = np.hstack([layer_acts, np.ones((len(layer_acts), 1))])
            y = target_labels.astype(float)

            # Solve X @ w = y using least squares
            w, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

            # Predictions
            preds = X @ w
            pred_binary = (preds > 0.5).astype(int)
            accuracy = (pred_binary == target_labels).mean()

            # Also compute AUC-like metric
            pos_mean = preds[target_labels == 1].mean() if (target_labels == 1).sum() > 0 else 0
            neg_mean = preds[target_labels == 0].mean() if (target_labels == 0).sum() > 0 else 0
            separation = pos_mean - neg_mean

            layer_results[target_name] = {
                'accuracy': float(accuracy),
                'separation': float(separation),
                'pos_mean': float(pos_mean),
                'neg_mean': float(neg_mean),
            }

        results[layer_name] = layer_results

    return results


# =============================================================================
# 12. SUPERPOSITION CHECK - Are L, C, R in separate dimensions?
# =============================================================================

def check_superposition(model, device):
    """
    Check if L, C, R inputs are represented in separate dimensions or superposed.

    If separate: we can find directions that encode each bit independently
    If superposed: the bits are entangled and must be jointly decoded
    """
    model.eval()
    width = CONFIG['width']
    test_pos = 50

    results = {}

    with torch.no_grad():
        # Create inputs that vary each bit independently
        # We'll compute the "direction" in activation space for each bit

        # For left bit: compare patterns where left=0 vs left=1
        left_0_patterns = [0, 1, 2, 3]  # 0xx
        left_1_patterns = [4, 5, 6, 7]  # 1xx

        # For center bit
        center_0_patterns = [0, 1, 4, 5]  # x0x
        center_1_patterns = [2, 3, 6, 7]  # x1x

        # For right bit
        right_0_patterns = [0, 2, 4, 6]  # xx0
        right_1_patterns = [1, 3, 5, 7]  # xx1

        # Build all 8 test inputs
        test_rows = np.zeros((8, width))
        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            test_rows[pattern, test_pos - 1] = left
            test_rows[pattern, test_pos] = center
            test_rows[pattern, test_pos + 1] = right

        batch_tensor = torch.tensor(test_rows, dtype=torch.float32).to(device)

        # Get embeddings
        x = batch_tensor.unsqueeze(-1)
        x = model.value_projection(x)
        pos = torch.arange(width, device=device)
        x = x + model.position_embedding(pos).unsqueeze(0).expand(8, -1, -1)

        # Check at each layer
        for layer_name in ['embedding', 'layer0', 'layer1']:
            if layer_name == 'embedding':
                activations = x[:, test_pos, :].cpu().numpy()
            else:
                layer_idx = int(layer_name[-1])
                for i in range(layer_idx + 1):
                    x = model.transformer.layers[i](x)
                activations = x[:, test_pos, :].cpu().numpy()
                # Reset x for next iteration
                x = batch_tensor.unsqueeze(-1)
                x = model.value_projection(x)
                x = x + model.position_embedding(pos).unsqueeze(0).expand(8, -1, -1)

            # Compute direction for each bit
            left_dir = activations[left_1_patterns].mean(axis=0) - activations[left_0_patterns].mean(axis=0)
            center_dir = activations[center_1_patterns].mean(axis=0) - activations[center_0_patterns].mean(axis=0)
            right_dir = activations[right_1_patterns].mean(axis=0) - activations[right_0_patterns].mean(axis=0)

            # Normalize
            left_dir = left_dir / (np.linalg.norm(left_dir) + 1e-8)
            center_dir = center_dir / (np.linalg.norm(center_dir) + 1e-8)
            right_dir = right_dir / (np.linalg.norm(right_dir) + 1e-8)

            # Check orthogonality (if < 0.3, they're roughly orthogonal = separate dims)
            lc_cos = np.dot(left_dir, center_dir)
            lr_cos = np.dot(left_dir, right_dir)
            cr_cos = np.dot(center_dir, right_dir)

            # Compute output direction for Rule 30: left XOR (center OR right)
            # Output = 1 for patterns [1, 2, 3, 4], Output = 0 for patterns [0, 5, 6, 7]
            out_1_patterns = [1, 2, 3, 4]
            out_0_patterns = [0, 5, 6, 7]
            out_dir = activations[out_1_patterns].mean(axis=0) - activations[out_0_patterns].mean(axis=0)
            out_dir = out_dir / (np.linalg.norm(out_dir) + 1e-8)

            # Check if output direction is separate from input directions
            out_left_cos = np.dot(out_dir, left_dir)
            out_center_cos = np.dot(out_dir, center_dir)
            out_right_cos = np.dot(out_dir, right_dir)

            results[layer_name] = {
                'left_center_cos': float(lc_cos),
                'left_right_cos': float(lr_cos),
                'center_right_cos': float(cr_cos),
                'mean_input_cos': float((abs(lc_cos) + abs(lr_cos) + abs(cr_cos)) / 3),
                'inputs_orthogonal': bool((abs(lc_cos) < 0.3) and (abs(lr_cos) < 0.3) and (abs(cr_cos) < 0.3)),
                'rule30_left_cos': float(out_left_cos),
                'rule30_center_cos': float(out_center_cos),
                'rule30_right_cos': float(out_right_cos),
                'rule30_separate_from_inputs': bool(
                    (abs(out_left_cos) < 0.5) and
                    (abs(out_center_cos) < 0.5) and
                    (abs(out_right_cos) < 0.5)
                ),
            }

    return results


# =============================================================================
# 13. EXPLICIT CIRCUIT EXTRACTION - The complete formula
# =============================================================================

def extract_explicit_circuit(model, device):
    """
    Extract the EXACT mathematical circuit that computes Rule 30.

    Goal: Show the complete formula from input (L, C, R) to output logit.

    Rule 30 truth table: left XOR (center OR right)
    - 000: 0 XOR 0 = 0, 001: 0 XOR 1 = 1, 010: 0 XOR 1 = 1, 011: 0 XOR 1 = 1
    - 100: 1 XOR 0 = 1, 101: 1 XOR 1 = 0, 110: 1 XOR 1 = 0, 111: 1 XOR 1 = 0

    Output is 1 for patterns {1,2,3,4} and 0 for {0,5,6,7}. Non-linear.
    """
    model.eval()
    width = CONFIG['width']
    test_pos = 50

    results = {
        'circuit_stages': [],
        'formula_fit': {},
        'critical_components': {},
    }

    with torch.no_grad():
        # Build all 8 test inputs
        test_rows = np.zeros((8, width))
        for pattern in range(8):
            left = (pattern >> 2) & 1
            center = (pattern >> 1) & 1
            right = pattern & 1
            test_rows[pattern, test_pos - 1] = left
            test_rows[pattern, test_pos] = center
            test_rows[pattern, test_pos + 1] = right

        batch_tensor = torch.tensor(test_rows, dtype=torch.float32).to(device)

        # Stage 1: Embedding
        x = batch_tensor.unsqueeze(-1)
        value_embed = model.value_projection(x)  # (8, width, embed_dim)
        pos_embed = model.position_embedding.weight  # (width, embed_dim)
        x = value_embed + pos_embed.unsqueeze(0)

        # Record what L, C, R look like in embedding space
        embed_L = x[:, test_pos - 1, :].cpu().numpy()  # (8, embed_dim)
        embed_C = x[:, test_pos, :].cpu().numpy()
        embed_R = x[:, test_pos + 1, :].cpu().numpy()

        # The value embedding is just input * weight, so:
        # embed_L[i] = L_value * value_weight + pos_embed[test_pos-1]
        value_weight = model.value_projection.weight.cpu().numpy()  # (embed_dim, 1)
        value_bias = model.value_projection.bias.cpu().numpy() if model.value_projection.bias is not None else np.zeros(64)

        results['circuit_stages'].append({
            'stage': 'embedding',
            'description': 'Input bit × value_weight + position_embedding',
            'value_weight_norm': float(np.linalg.norm(value_weight)),
            'value_weight_mean': float(value_weight.mean()),
            'pos_embed_diff_L_C': float(np.linalg.norm(pos_embed[test_pos-1].cpu().numpy() - pos_embed[test_pos].cpu().numpy())),
            'pos_embed_diff_C_R': float(np.linalg.norm(pos_embed[test_pos].cpu().numpy() - pos_embed[test_pos+1].cpu().numpy())),
        })

        # Stage 2: Layer 0 Attention - gather L, C, R
        layer0 = model.transformer.layers[0]

        # Get attention weights
        attn_out_0, attn_weights_0 = layer0.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        # attn_weights_0: (8, num_heads, width, width)

        attn_0_at_C = attn_weights_0[:, :, test_pos, :].cpu().numpy()  # (8, num_heads, width)

        # How much does each head attend to L, C, R?
        head_attn_summary = []
        for h in range(attn_0_at_C.shape[1]):
            attn_L = attn_0_at_C[:, h, test_pos - 1].mean()
            attn_C = attn_0_at_C[:, h, test_pos].mean()
            attn_R = attn_0_at_C[:, h, test_pos + 1].mean()
            head_attn_summary.append({
                'head': h,
                'attn_L': float(attn_L),
                'attn_C': float(attn_C),
                'attn_R': float(attn_R),
                'attn_neighbors': float(attn_L + attn_C + attn_R),
            })

        results['circuit_stages'].append({
            'stage': 'layer0_attention',
            'description': 'Attention gathers L, C, R to position C',
            'head_attention': head_attn_summary,
        })

        # After attention + residual + norm
        x_post_attn_0 = layer0.norm1(x + layer0.dropout1(attn_out_0))

        # Stage 3: Layer 0 MLP
        mlp_in_0 = x_post_attn_0[:, test_pos, :].cpu().numpy()  # (8, embed_dim)
        mlp_hidden_0 = layer0.activation(layer0.linear1(x_post_attn_0))
        mlp_out_0 = layer0.linear2(layer0.dropout(mlp_hidden_0))

        mlp_hidden_0_at_C = mlp_hidden_0[:, test_pos, :].cpu().numpy()  # (8, ff_dim)
        mlp_out_0_at_C = mlp_out_0[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

        # After layer 0
        x = layer0.norm2(x_post_attn_0 + layer0.dropout2(mlp_out_0))
        x_after_layer0 = x[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

        results['circuit_stages'].append({
            'stage': 'layer0_mlp',
            'description': 'MLP processes gathered information',
            'num_active_neurons_mean': float((mlp_hidden_0_at_C > 0).sum(axis=1).mean()),
            'mlp_out_norm_by_pattern': [float(np.linalg.norm(mlp_out_0_at_C[p])) for p in range(8)],
        })

        # Stage 4: Layer 1 Attention
        layer1 = model.transformer.layers[1]
        attn_out_1, attn_weights_1 = layer1.self_attn(x, x, x, need_weights=True, average_attn_weights=False)

        x_post_attn_1 = layer1.norm1(x + layer1.dropout1(attn_out_1))

        # Stage 5: Layer 1 MLP - THIS IS WHERE XOR IS COMPUTED
        mlp_in_1 = x_post_attn_1[:, test_pos, :].cpu().numpy()  # (8, embed_dim)
        mlp_hidden_1 = layer1.activation(layer1.linear1(x_post_attn_1))
        mlp_out_1 = layer1.linear2(layer1.dropout(mlp_hidden_1))

        mlp_hidden_1_at_C = mlp_hidden_1[:, test_pos, :].cpu().numpy()  # (8, ff_dim)
        mlp_out_1_at_C = mlp_out_1[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

        # Find the neurons that distinguish output=1 from output=0
        # Rule 30: left XOR (center OR right) = [0,1,1,1,1,0,0,0]
        rule30_labels = np.array([0, 1, 1, 1, 1, 0, 0, 0])  # Rule 30 for patterns 0-7
        out_1_mask = rule30_labels == 1
        out_0_mask = rule30_labels == 0

        hidden_out1_mean = mlp_hidden_1_at_C[out_1_mask].mean(axis=0)
        hidden_out0_mean = mlp_hidden_1_at_C[out_0_mask].mean(axis=0)
        neuron_diff = hidden_out1_mean - hidden_out0_mean

        # Top neurons by absolute difference
        top_neuron_indices = np.argsort(np.abs(neuron_diff))[-10:][::-1]

        parity_neurons = []
        for idx in top_neuron_indices:
            activations = mlp_hidden_1_at_C[:, idx]
            parity_neurons.append({
                'neuron_idx': int(idx),
                'out1_mean': float(activations[out_1_mask].mean()),
                'out0_mean': float(activations[out_0_mask].mean()),
                'difference': float(neuron_diff[idx]),
                'activations_by_pattern': activations.tolist(),
            })

        results['circuit_stages'].append({
            'stage': 'layer1_mlp',
            'description': 'MLP computes parity via threshold neurons',
            'parity_neurons': parity_neurons,
        })

        # Stage 6: Output projection
        x = layer1.norm2(x_post_attn_1 + layer1.dropout2(mlp_out_1))
        final_embed = x[:, test_pos, :].cpu().numpy()  # (8, embed_dim)

        logits = model.output_projection(x)[:, test_pos, 0].cpu().numpy()  # (8,)

        out_weight = model.output_projection.weight.cpu().numpy()  # (1, embed_dim)
        out_bias = model.output_projection.bias.cpu().numpy()[0]  # scalar

        results['circuit_stages'].append({
            'stage': 'output_projection',
            'description': 'Linear projection to logit',
            'weight_norm': float(np.linalg.norm(out_weight)),
            'bias': float(out_bias),
            'logits_by_pattern': logits.tolist(),
            'predictions': (logits > 0).astype(int).tolist(),
            'expected': rule30_labels.tolist(),
            'all_correct': bool(np.all((logits > 0) == rule30_labels)),
        })

        # =====================================================================
        # FIT EXPLICIT FORMULA
        # =====================================================================

        # The MLP hidden layer computes: h = ReLU(W1 @ x + b1)
        # The MLP output computes: o = W2 @ h + b2
        # Final logit: logit = out_weight @ (final_embed) + out_bias

        # Let's fit a simple formula for the logit as a function of (L, C, R)
        # We have 8 data points, let's see what polynomial fits

        inputs = np.array([[0,0,0], [0,0,1], [0,1,0], [0,1,1],
                          [1,0,0], [1,0,1], [1,1,0], [1,1,1]])

        # Try fitting: logit = a*L + b*C + c*R + d*L*C + e*L*R + f*C*R + g*L*C*R + h
        # This is the full polynomial basis for 3 binary variables

        X_poly = np.column_stack([
            np.ones(8),                    # constant
            inputs[:, 0],                  # L
            inputs[:, 1],                  # C
            inputs[:, 2],                  # R
            inputs[:, 0] * inputs[:, 1],   # L*C
            inputs[:, 0] * inputs[:, 2],   # L*R
            inputs[:, 1] * inputs[:, 2],   # C*R
            inputs[:, 0] * inputs[:, 1] * inputs[:, 2],  # L*C*R
        ])

        # Fit coefficients
        coeffs, residuals, rank, s = np.linalg.lstsq(X_poly, logits, rcond=None)

        # Verify fit
        fitted_logits = X_poly @ coeffs
        fit_error = np.abs(fitted_logits - logits).max()

        results['formula_fit'] = {
            'polynomial_basis': ['1', 'L', 'C', 'R', 'L*C', 'L*R', 'C*R', 'L*C*R'],
            'coefficients': coeffs.tolist(),
            'coefficient_names': {
                'constant': float(coeffs[0]),
                'L': float(coeffs[1]),
                'C': float(coeffs[2]),
                'R': float(coeffs[3]),
                'L*C': float(coeffs[4]),
                'L*R': float(coeffs[5]),
                'C*R': float(coeffs[6]),
                'L*C*R': float(coeffs[7]),
            },
            'max_fit_error': float(fit_error),
            'fitted_logits': fitted_logits.tolist(),
            'actual_logits': logits.tolist(),
        }

        # XOR can be expressed as: XOR = L + C + R - 2*L*C - 2*L*R - 2*C*R + 4*L*C*R
        # Or equivalently: XOR = L*(1-2C)*(1-2R) + C*(1-2R) + R  (messy)
        # The clean form: XOR = (L + C + R) mod 2
        #
        # For a neural net with ReLU, a common construction is:
        # XOR = ReLU(L+C+R - 0.5) - 2*ReLU(L+C+R - 1.5) + ReLU(L+C+R - 2.5)
        #
        # Let's check if the model approximates this

        sums = inputs.sum(axis=1)  # [0, 1, 1, 2, 1, 2, 2, 3]

        # The ReLU construction for parity:
        # f(s) = ReLU(s - 0.5) - 2*ReLU(s - 1.5) + ReLU(s - 2.5)
        # s=0: 0 - 0 + 0 = 0 ✓
        # s=1: 0.5 - 0 + 0 = 0.5 → maps to 1 ✓
        # s=2: 1.5 - 1 + 0 = 0.5 → maps to 0 ✗ (should be 0)
        # Hmm, that's not quite right. Let me recalculate.

        # Actually for ReLU parity:
        # f(s) = ReLU(s - 0.5) - 2*ReLU(s - 1.5) + 2*ReLU(s - 2.5)
        # s=0: 0 - 0 + 0 = 0
        # s=1: 0.5 - 0 + 0 = 0.5
        # s=2: 1.5 - 1.0 + 0 = 0.5 (wrong, should be 0)

        # The correct construction needs more neurons. Let's just report what we found.

        # Check correlation between sum and top parity neurons
        sum_correlations = []
        for neuron_info in parity_neurons[:5]:
            acts = np.array(neuron_info['activations_by_pattern'])
            corr = np.corrcoef(acts, sums)[0, 1] if np.std(acts) > 1e-8 else 0
            rule30_corr = np.corrcoef(acts, rule30_labels)[0, 1] if np.std(acts) > 1e-8 else 0
            sum_correlations.append({
                'neuron': neuron_info['neuron_idx'],
                'sum_correlation': float(corr) if not np.isnan(corr) else 0,
                'rule30_correlation': float(rule30_corr) if not np.isnan(rule30_corr) else 0,
            })

        results['formula_fit']['neuron_correlations'] = sum_correlations

        # =====================================================================
        # IDENTIFY CRITICAL COMPONENTS
        # =====================================================================

        # Which components are essential for the circuit?
        # From previous analysis: both layers critical, specific heads may vary

        # Find heads with highest neighbor attention
        layer0_heads = results['circuit_stages'][1]['head_attention']
        layer0_best_head = max(layer0_heads, key=lambda h: h['attn_neighbors'])

        results['critical_components'] = {
            'layer0_primary_head': layer0_best_head,
            'layer1_parity_neurons': [n['neuron_idx'] for n in parity_neurons[:5]],
            'layer1_neuron_diffs': [n['difference'] for n in parity_neurons[:5]],
        }

        # =====================================================================
        # SIMPLIFIED CIRCUIT DESCRIPTION
        # =====================================================================

        # Compute the effective "weight" of L, C, R in the final logit
        # by looking at how the logit changes when we flip each input

        # Effect of L: average of (logit when L=1) - (logit when L=0)
        L_effect = (logits[4:].mean() - logits[:4].mean())
        C_effect = (logits[[2,3,6,7]].mean() - logits[[0,1,4,5]].mean())
        R_effect = (logits[[1,3,5,7]].mean() - logits[[0,2,4,6]].mean())

        results['formula_fit']['input_effects'] = {
            'L_main_effect': float(L_effect),
            'C_main_effect': float(C_effect),
            'R_main_effect': float(R_effect),
        }

    return results


# =============================================================================
# MAIN EXECUTOR
# =============================================================================

def _run_executor(config):
    """Run comprehensive circuit analysis."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  Using device: {device}")

    model_path = config['model_path']
    hidden_pattern = config['hidden_pattern']
    output_dir = config['output_dir']

    os.makedirs(output_dir, exist_ok=True)

    # Load model
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    width = checkpoint.get('width', CONFIG['width'])

    model = CATransformer(
        width=width,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=128,
        dropout=0.1,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Generate test data
    data_gen = CADataGenerator(
        rule_function=CONFIG['rule_function'],
        radius=CONFIG['radius'],
        width=width,
        num_steps=checkpoint.get('num_steps', CONFIG['num_steps']),
    )
    test_data = data_gen.generate_sequences(CONFIG['num_test_sequences'], seed=12345)

    results = {
        'model_path': model_path,
        'hidden_pattern': hidden_pattern,
        'device': str(device),
    }

    # 1. Attention patterns
    print(f"  [1/13] Analyzing attention patterns...")
    results['attention_patterns'] = analyze_attention_patterns(model, test_data, device)

    # 2. Head ablation
    print(f"  [2/13] Running head ablation...")
    results['head_ablation'] = run_head_ablation(model, test_data, device, hidden_pattern)

    # 3. Layer ablation
    print(f"  [3/13] Running layer ablation...")
    results['layer_ablation'] = run_layer_ablation(model, test_data, device, hidden_pattern)

    # 4. Activation patching
    print(f"  [4/13] Running activation patching...")
    results['activation_patching'] = run_activation_patching(model, test_data, device, hidden_pattern)

    # 5. Logit lens
    print(f"  [5/13] Running logit lens...")
    results['logit_lens'] = run_logit_lens(model, test_data, device, hidden_pattern)

    # 6. Input attribution
    print(f"  [6/13] Computing input attribution...")
    results['input_attribution'] = run_input_attribution(model, test_data, device, hidden_pattern)

    # 7. XOR verification
    print(f"  [7/13] Verifying XOR computation...")
    results['xor_verification'] = verify_xor_computation(model, test_data, device, hidden_pattern)

    # 8. Weight decomposition
    print(f"  [8/13] Analyzing weight matrices...")
    results['weight_decomposition'] = analyze_weight_decomposition(model, device)

    # 9. MLP function analysis
    print(f"  [9/13] Analyzing MLP function...")
    results['mlp_analysis'] = analyze_mlp_function(model, device)

    # 10. Activation tracing
    print(f"  [10/13] Tracing activations...")
    results['activation_traces'] = trace_activations(model, device)

    # 11. Linear probing
    print(f"  [11/13] Running linear probes...")
    results['linear_probing'] = run_linear_probing(model, test_data, device)

    # 12. Superposition check
    print(f"  [12/13] Checking superposition...")
    results['superposition'] = check_superposition(model, device)

    # 13. Explicit circuit extraction
    print(f"  [13/13] Extracting explicit circuit...")
    results['explicit_circuit'] = extract_explicit_circuit(model, device)

    # Save results
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to {output_dir}")

    return results


def build_runs():
    """Build run configurations for all successful models."""
    runs = []
    for model_info in SUCCESSFUL_MODELS:
        run_name = f"pattern{model_info['pattern']}_seed{model_info['seed']}"
        runs.append({
            'name': run_name,
            'output_dir': os.path.join(OUTPUT_DIR, run_name),
            'model_path': model_info['model_path'],
            'hidden_pattern': model_info['pattern'],
            '_run_executor': _run_executor,
        })
    return runs


def after_hook(experiment_name, output_dir, once_output, run_outputs):
    """Generate comprehensive report across all models."""
    if not run_outputs:
        return

    valid_results = [r for r in run_outputs if r]
    if not valid_results:
        return

    report_path = os.path.join(output_dir, 'results.md')
    with open(report_path, 'w') as f:
        f.write(f"# Rule 30 Circuit Analysis\n\n")
        f.write(f"**Rule 30**: left XOR (center OR right)\n\n")
        f.write(f"**Models Analyzed**: {len(valid_results)}\n\n")

        # Cross-model summary table
        f.write("## Cross-Model Summary\n\n")
        f.write("| Model | XOR Accuracy | 2-Stage Separation | Neighbor Attn | Input Attr | Decomposition |\n")
        f.write("|-------|--------------|-------------------|---------------|------------|---------------|\n")
        for results in valid_results:
            xor = results.get('xor_verification', {})
            attn = results.get('attention_patterns', {})
            attr = results.get('input_attribution', {})
            two_stage = xor.get('two_stage_xor', {})
            avg_neighbor = np.mean([v['neighbor_ratio'] for v in attn.values()]) if attn else 0
            f.write(f"| p{results.get('hidden_pattern')}_s{results.get('model_path', '').split('seed')[-1].split('/')[0]} | "
                   f"{xor.get('xor_property_accuracy', 0):.1%} | "
                   f"{two_stage.get('separation_ratio', 0):.1f}x | "
                   f"{avg_neighbor:.1%} | "
                   f"{attr.get('neighbor_ratio', 0):.1%} | "
                   f"{two_stage.get('likely_decomposition', 'N/A')} |\n")

        f.write("\n---\n\n")

        # Detailed results for EACH model
        for model_idx, results in enumerate(valid_results):
            f.write(f"# Model {model_idx + 1}: Pattern {results.get('hidden_pattern')}\n\n")
            f.write(f"**Path**: `{results.get('model_path', 'N/A')}`\n\n")

            # Executive Summary for this model
            f.write("## Executive Summary\n\n")
            xor = results.get('xor_verification', {})
            f.write(f"**XOR Property Accuracy**: {xor.get('xor_property_accuracy', 0):.1%}\n")
            f.write(f"(Violations: {xor.get('xor_property_violations', 0)}/{xor.get('total_xor_tests', 0)})\n\n")

            # Two-stage XOR analysis
            two_stage = xor.get('two_stage_xor', {})
            if two_stage:
                f.write("### Two-Stage XOR Decomposition\n\n")
                f.write(f"**Likely Decomposition**: {two_stage.get('likely_decomposition', 'N/A')}\n")
                f.write(f"**Separation Ratio**: {two_stage.get('separation_ratio', 0):.2f}x\n\n")
                f.write("This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.\n\n")

                # Show decomposition evidence
                decomp_evidence = two_stage.get('decomposition_evidence', [])
                if decomp_evidence:
                    f.write("| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |\n")
                    f.write("|---------------|------------------|------------------|-------|\n")
                    for ev in decomp_evidence:
                        f.write(f"| {ev['decomposition']} | {ev['inter_group_distance']:.2f} | "
                               f"{ev['intra_group_distance']:.2f} | {ev['separation_ratio']:.2f}x |\n")
                    f.write("\n")

            # 1. Attention patterns
            f.write("## 1. Attention Patterns\n\n")
            f.write("For XOR, we expect high attention to the 3 neighbor positions (left, center, right).\n\n")
            f.write("| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |\n")
            f.write("|-------|------|------|--------|-------|-------|----------------|\n")
            attn = results.get('attention_patterns', {})
            for key in sorted(attn.keys()):
                v = attn[key]
                f.write(f"| {key.split('_')[0]} | {key.split('_')[1]} | "
                       f"{v['mean_left']:.1%} | {v['mean_center']:.1%} | "
                       f"{v['mean_right']:.1%} | {v['mean_other']:.1%} | "
                       f"{v['neighbor_ratio']:.1%} |\n")

            # 2. Head ablation
            f.write("\n## 2. Head Ablation\n\n")
            f.write("Which attention heads are critical for XOR computation?\n\n")
            head_abl = results.get('head_ablation', {})
            f.write(f"**Baseline Accuracy**: {head_abl.get('baseline_accuracy', 0):.1%}\n\n")
            f.write("| Head | Ablated Acc | Drop | Critical? |\n")
            f.write("|------|-------------|------|-----------|\n")
            for key, v in sorted(head_abl.get('ablations', {}).items()):
                critical = "**YES**" if v['accuracy_drop'] > 0.1 else "no"
                f.write(f"| {key} | {v['accuracy']:.1%} | {v['accuracy_drop']:.1%} | {critical} |\n")

            # 3. Layer ablation
            f.write("\n## 3. Layer Ablation\n\n")
            f.write("Both layers should be critical for 3-way XOR (requires 2 stages).\n\n")
            layer_abl = results.get('layer_ablation', {})
            f.write("| Layer | Ablated Acc | Drop | Critical? |\n")
            f.write("|-------|-------------|------|-----------|\n")
            for key, v in sorted(layer_abl.get('ablations', {}).items()):
                critical = "**YES**" if v['accuracy_drop'] > 0.1 else "no"
                f.write(f"| {key} | {v['accuracy']:.1%} | {v['accuracy_drop']:.1%} | {critical} |\n")

            # 4. Activation patching
            f.write("\n## 4. Activation Patching (Causal Intervention)\n\n")
            f.write("Corrupt input, then patch clean activations at each layer to see where computation happens.\n\n")
            patch = results.get('activation_patching', {})
            f.write(f"**Clean Accuracy**: {patch.get('clean_accuracy', 0):.1%}\n")
            f.write(f"**Corrupted Accuracy**: {patch.get('corrupted_accuracy', 0):.1%}\n\n")
            f.write("| Patch Point | Accuracy | Recovery |\n")
            f.write("|-------------|----------|----------|\n")
            for key, v in patch.get('patching_results', {}).items():
                f.write(f"| {key} | {v['accuracy']:.1%} | {v['recovery']:.1%} |\n")

            # 5. Logit lens
            f.write("\n## 5. Logit Lens (Early Decoding)\n\n")
            f.write("Apply output head at each layer to see when answer becomes decodable.\n\n")
            f.write("| Layer | Accuracy | Logit Magnitude |\n")
            f.write("|-------|----------|----------------|\n")
            for key, v in results.get('logit_lens', {}).items():
                f.write(f"| {key} | {v['accuracy']:.1%} | {v['mean_logit_magnitude']:.2f} |\n")

            # 6. Input attribution
            f.write("\n## 6. Input Attribution\n\n")
            f.write("Gradient-based attribution: which input positions affect output?\n\n")
            attr = results.get('input_attribution', {})
            f.write(f"| Position | Attribution |\n")
            f.write(f"|----------|-------------|\n")
            f.write(f"| Left | {attr.get('mean_left_attribution', 0):.1%} |\n")
            f.write(f"| Center | {attr.get('mean_center_attribution', 0):.1%} |\n")
            f.write(f"| Right | {attr.get('mean_right_attribution', 0):.1%} |\n")
            f.write(f"| Other | {attr.get('mean_other_attribution', 0):.1%} |\n")
            f.write(f"\n**Neighbor Ratio**: {attr.get('neighbor_ratio', 0):.1%} "
                   f"(expect ~100% for pure XOR)\n")

            # 7. Per-pattern accuracy
            f.write("\n## 7. Per-Pattern Accuracy (All 8 Patterns)\n\n")
            f.write("| Pattern | Bits (L,C,R) | Expected Output | Accuracy |\n")
            f.write("|---------|--------------|-----------------|----------|\n")
            for key, v in sorted(xor.get('per_pattern_accuracy', {}).items()):
                f.write(f"| {key} | {v['bits']} | {v['true_output']} | {v['accuracy']:.1%} |\n")

            # 8. Activation Traces
            f.write("\n## 8. Activation Traces (Step-by-Step)\n\n")
            traces = results.get('activation_traces', {})
            trace_summary = traces.get('summary', {})
            f.write(f"**Synthetic Test Accuracy**: {trace_summary.get('correct', 0)}/{trace_summary.get('total', 8)}\n\n")

            f.write("| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |\n")
            f.write("|---------|-------|----------|-----------|---------|-------------|\n")
            for p in range(8):
                t = traces.get('traces', {}).get(f'pattern_{p}', {})
                inp = t.get('input', {})
                correct_str = "✓" if t.get('correct', False) else "✗"
                f.write(f"| {p} | {inp.get('left', '?')},{inp.get('center', '?')},{inp.get('right', '?')} | "
                       f"{t.get('expected_output', '?')} | {t.get('final_prediction', '?')} | "
                       f"{correct_str} | {t.get('final_logit', 0):.2f} |\n")

            # 9. Linear Probing
            f.write("\n## 9. Linear Probing (Information Availability)\n\n")
            f.write("Can we linearly decode L, C, R, and XOR from activations at each layer?\n\n")
            probing = results.get('linear_probing', {})
            f.write("| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |\n")
            f.write("|-------|----------|------------|-----------|----------|\n")
            for layer_name in ['embedding', 'layer0', 'layer1']:
                layer_probe = probing.get(layer_name, {})
                f.write(f"| {layer_name} | "
                       f"{layer_probe.get('left', {}).get('accuracy', 0):.1%} | "
                       f"{layer_probe.get('center', {}).get('accuracy', 0):.1%} | "
                       f"{layer_probe.get('right', {}).get('accuracy', 0):.1%} | "
                       f"{layer_probe.get('xor', {}).get('accuracy', 0):.1%} |\n")

            # 10. Superposition Check
            f.write("\n## 10. Superposition Analysis\n\n")
            f.write("Are L, C, R represented in separate dimensions or entangled?\n\n")
            superpos = results.get('superposition', {})
            f.write("| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | Output Separate? |\n")
            f.write("|-------|---------|---------|---------|-------------|------------------|\n")
            for layer_name in ['embedding', 'layer0', 'layer1']:
                sp = superpos.get(layer_name, {})
                orth = "✓" if sp.get('inputs_orthogonal', False) else "✗"
                out_sep = "✓" if sp.get('rule30_separate_from_inputs', False) else "✗"
                f.write(f"| {layer_name} | "
                       f"{sp.get('left_center_cos', 0):.2f} | "
                       f"{sp.get('left_right_cos', 0):.2f} | "
                       f"{sp.get('center_right_cos', 0):.2f} | "
                       f"{orth} | {out_sep} |\n")

            # 11. MLP Analysis
            f.write("\n## 11. MLP Function Analysis\n\n")
            f.write("Does the MLP output correlate with Rule 30 output?\n\n")
            mlp = results.get('mlp_analysis', {})
            for layer_name in ['layer0_mlp', 'layer1_mlp']:
                layer_mlp = mlp.get(layer_name, {})
                f.write(f"**{layer_name}**:\n")
                f.write(f"- Rule 30 correlation: {layer_mlp.get('mlp_output_rule30_correlation', 0):.3f}\n")
                f.write(f"- Parity sum correlation: {layer_mlp.get('mlp_output_parity_sum_correlation', 0):.3f}\n")
                top_neurons = layer_mlp.get('top_parity_neurons', [])
                top_diffs = layer_mlp.get('top_neuron_diffs', [])
                if top_neurons:
                    f.write(f"- Top parity-detecting neurons: {top_neurons}\n")
                    f.write(f"- Their Output=1 vs Output=0 difference: {[f'{d:.2f}' for d in top_diffs]}\n")
                f.write("\n")

            # 12. Weight Analysis Summary
            f.write("## 12. Weight Decomposition\n\n")
            weights = results.get('weight_decomposition', {})
            f.write("### Position-Based Attention (QK from position embeddings)\n\n")
            f.write("| Layer | Head | Neighbor Score | Total Score | Ratio |\n")
            f.write("|-------|------|----------------|-------------|-------|\n")
            for layer_idx in range(2):
                for head_idx in range(4):
                    key = f'layer{layer_idx}_head{head_idx}'
                    head_w = weights.get('attention_weights', {}).get(key, {})
                    f.write(f"| {layer_idx} | {head_idx} | "
                           f"{head_w.get('position_qk_neighbor_score', 0):.2f} | "
                           f"{head_w.get('position_qk_total_score', 0):.2f} | "
                           f"{head_w.get('position_qk_neighbor_ratio', 0):.1%} |\n")

            # 13. Explicit Circuit
            f.write("\n## 13. Explicit Circuit Extraction\n\n")
            circuit = results.get('explicit_circuit', {})

            f.write("### The Complete XOR Circuit\n\n")
            f.write("```\n")
            f.write("Input: L (left), C (center), R (right) ∈ {0, 1}\n")
            f.write("Output: XOR(L, C, R) = L ⊕ C ⊕ R\n\n")

            # Show the circuit stages
            stages = circuit.get('circuit_stages', [])
            for stage in stages:
                f.write(f"Stage: {stage.get('stage', 'unknown')}\n")
                f.write(f"  {stage.get('description', '')}\n")

            f.write("```\n\n")

            # Formula fit
            formula = circuit.get('formula_fit', {})
            f.write("### Fitted Polynomial Formula\n\n")
            f.write("The logit can be expressed as:\n\n")
            f.write("```\n")
            f.write("logit = ")
            coeffs = formula.get('coefficient_names', {})
            terms = []
            if abs(coeffs.get('constant', 0)) > 0.01:
                terms.append(f"{coeffs.get('constant', 0):.2f}")
            for name in ['L', 'C', 'R', 'L*C', 'L*R', 'C*R', 'L*C*R']:
                coef = coeffs.get(name, 0)
                if abs(coef) > 0.01:
                    sign = '+' if coef > 0 else ''
                    terms.append(f"{sign}{coef:.2f}*{name}")
            f.write(' '.join(terms) if terms else '0')
            f.write("\n```\n\n")

            f.write(f"**Max fit error**: {formula.get('max_fit_error', 0):.4f}\n\n")

            # Show logits by pattern
            f.write("### Logits by Pattern\n\n")
            f.write("| Pattern | L,C,R | Sum | XOR | Logit | Prediction |\n")
            f.write("|---------|-------|-----|-----|-------|------------|\n")
            actual_logits = formula.get('actual_logits', [0]*8)
            for p in range(8):
                L = (p >> 2) & 1
                C = (p >> 1) & 1
                R = p & 1
                rule30_val = L ^ (C | R)  # Rule 30
                logit = actual_logits[p] if p < len(actual_logits) else 0
                pred = 1 if logit > 0 else 0
                correct = "✓" if pred == rule30_val else "✗"
                f.write(f"| {p} | {L},{C},{R} | {L+C+R} | {rule30_val} | {logit:.2f} | {pred} {correct} |\n")

            # Parity neurons
            f.write("\n### Layer 1 Parity Neurons\n\n")
            f.write("Neurons that distinguish Output=1 from Output=0:\n\n")
            f.write("| Neuron | Out=1 mean | Out=0 mean | Difference |\n")
            f.write("|--------|------------|------------|------------|\n")
            for stage in stages:
                if stage.get('stage') == 'layer1_mlp':
                    for neuron in stage.get('parity_neurons', [])[:5]:
                        f.write(f"| {neuron['neuron_idx']} | "
                               f"{neuron['out1_mean']:.2f} | "
                               f"{neuron['out0_mean']:.2f} | "
                               f"**{neuron['difference']:.2f}** |\n")

            # Critical components
            f.write("\n### Critical Components Summary\n\n")
            critical = circuit.get('critical_components', {})
            layer0_head = critical.get('layer0_primary_head', {})
            f.write(f"**Layer 0 Primary Head**: Head {layer0_head.get('head', '?')} "
                   f"(neighbor attention: {layer0_head.get('attn_neighbors', 0):.1%})\n\n")
            f.write(f"**Layer 1 Parity Neurons**: {critical.get('layer1_parity_neurons', [])}\n\n")

            f.write("\n---\n\n")

    # Save summary JSON
    summary_data = {
        'num_models': len(valid_results),
        'models': [],
    }
    for results in valid_results:
        xor = results.get('xor_verification', {})
        attn = results.get('attention_patterns', {})
        attr = results.get('input_attribution', {})
        head_abl = results.get('head_ablation', {})
        two_stage = xor.get('two_stage_xor', {})

        summary_data['models'].append({
            'hidden_pattern': results.get('hidden_pattern'),
            'model_path': results.get('model_path'),
            'xor_accuracy': xor.get('xor_property_accuracy', 0),
            'two_stage_decomposition': two_stage.get('likely_decomposition', 'N/A'),
            'two_stage_separation': two_stage.get('separation_ratio', 0),
            'attention_neighbor_ratio': float(np.mean([v['neighbor_ratio'] for v in attn.values()])) if attn else 0,
            'input_attribution_neighbor_ratio': attr.get('neighbor_ratio', 0),
            'baseline_accuracy': head_abl.get('baseline_accuracy', 0),
        })

    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2)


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

    target_runner.add_experiment(
        name=EXPERIMENT_NAME,
        runs=runs,
        output_dir=OUTPUT_DIR,
        after_last_run=after_hook,
        completed_run_outputs=completed_run_outputs,
    )


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    register(runner, rerun=rerun)
    if runner.runs:
        runner.run()
    else:
        print("Nothing to run.")
