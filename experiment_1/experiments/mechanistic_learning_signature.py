"""
Phase 4: Mechanistic Signatures of Learning vs Hallucination

Key Insight: Both indirectly-learned and never-seen patterns are equally far
from training data in INPUT space. But do they differ in the transformer's
internal representations?

Three pattern categories:
1. Visible patterns - directly supervised, definitely learned (baseline)
2. Indirectly learned patterns - holdout patterns learned via constraint propagation
3. Never-seen patterns - patterns completely absent from ALL training timesteps

The critical difference:
- Indirect: Standard holdout - masked at loss but pattern appears in sequences
- Never-seen: Filter out ALL sequences containing the pattern at ANY timestep

If "learning" is mechanistically distinct from "hallucination":
- Indirectly-learned patterns will have activations similar to visible patterns
- Never-seen patterns will have activations that are random/dissimilar
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from typing import List, Set, Dict, Tuple, Optional
from dataclasses import dataclass
from sklearn.metrics.pairwise import cosine_similarity

# Add parent dir for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configuration
WIDTH = 101
NUM_STEPS = 4
TRAIN_SEED = 42
TEST_SEED = 999


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    indirect_patterns: List[int]  # Holdout patterns (masked at loss)
    never_seen_patterns: List[int]  # Completely removed from training
    visible_patterns: List[int]  # Directly supervised (baseline)
    seed: int
    output_dir: str
    target_train_sequences: int = 20000  # Increased for better constraint signal
    target_test_sequences: int = 2000
    max_timestep_filter: int = 2  # Filter never-seen from t=0 to t=max

    @property
    def all_patterns(self) -> Set[int]:
        return set(self.indirect_patterns) | set(self.never_seen_patterns) | set(self.visible_patterns)


def generate_rule_table(seed: int = 12345) -> Dict[int, int]:
    """Generate a deterministic rule table for 32 patterns."""
    table = {}
    for pattern_id in range(32):
        b4 = (pattern_id >> 4) & 1  # left2
        b3 = (pattern_id >> 3) & 1  # left1
        b2 = (pattern_id >> 2) & 1  # center
        b1 = (pattern_id >> 1) & 1  # right1
        b0 = pattern_id & 1         # right2
        # Deterministic rule with XOR structure
        output = (b3 ^ (b2 | b1)) | (b4 & b0)
        table[pattern_id] = output
    return table


RULE_TABLE = generate_rule_table(seed=12345)
PATTERN_ID_TO_BITS = {i: f"{i:05b}" for i in range(32)}


def compute_pattern_ids(row: np.ndarray) -> np.ndarray:
    """Compute pattern IDs for all positions in a row."""
    left2 = np.roll(row, 2)
    left1 = np.roll(row, 1)
    center = row
    right1 = np.roll(row, -1)
    right2 = np.roll(row, -2)
    return 16 * left2 + 8 * left1 + 4 * center + 2 * right1 + right2


def apply_rule_vectorized(rows: np.ndarray) -> np.ndarray:
    """Apply CA rule to batch of rows (vectorized)."""
    left2 = np.roll(rows, 2, axis=1)
    left1 = np.roll(rows, 1, axis=1)
    center = rows
    right1 = np.roll(rows, -1, axis=1)
    right2 = np.roll(rows, -2, axis=1)
    pattern_ids = 16 * left2 + 8 * left1 + 4 * center + 2 * right1 + right2
    # Vectorized lookup
    outputs = np.array([RULE_TABLE[i] for i in range(32)])
    return outputs[pattern_ids]


def generate_filtered_sequences(
    target_count: int,
    never_seen_patterns: List[int],
    max_timestep: int,
    seed: int,
    batch_size: int = 100000
) -> np.ndarray:
    """
    Generate sequences that do NOT contain any never_seen_patterns
    at timesteps t=0 through t=max_timestep.

    This is the CORRECT way to create "never-seen" patterns:
    the model truly never encounters them during training.
    """
    if not never_seen_patterns:
        # No filtering needed, just generate directly
        rng = np.random.default_rng(seed)
        rows = rng.integers(0, 2, size=(target_count, WIDTH), dtype=np.int64)
        sequences = [rows.copy()]
        for _ in range(NUM_STEPS):
            rows = apply_rule_vectorized(rows)
            sequences.append(rows.copy())
        return np.stack(sequences, axis=1)

    never_seen_set = set(never_seen_patterns)
    rng = np.random.default_rng(seed)
    collected = []
    total_generated = 0

    pbar = tqdm(total=target_count, desc="Generating filtered sequences", unit="seq")

    while sum(len(c) for c in collected) < target_count:
        # Generate batch
        rows = rng.integers(0, 2, size=(batch_size, WIDTH), dtype=np.int64)
        sequences = [rows.copy()]
        for _ in range(NUM_STEPS):
            rows = apply_rule_vectorized(rows)
            sequences.append(rows.copy())
        sequences = np.stack(sequences, axis=1)  # (batch, timesteps, width)

        # Filter: check which sequences contain never_seen patterns
        valid_mask = np.ones(batch_size, dtype=bool)
        for t in range(min(max_timestep + 1, NUM_STEPS)):
            pattern_ids = compute_pattern_ids(sequences[:, t])  # (batch, width)
            for pid in never_seen_patterns:
                has_pattern = (pattern_ids == pid).any(axis=1)
                valid_mask &= ~has_pattern

        valid_seqs = sequences[valid_mask]
        if len(valid_seqs) > 0:
            collected.append(valid_seqs)
            pbar.update(len(valid_seqs))

        total_generated += batch_size

    pbar.close()

    # Concatenate and trim to exact count
    all_sequences = np.concatenate(collected, axis=0)[:target_count]
    retention_rate = target_count / total_generated
    print(f"  Generated {total_generated:,} sequences, retained {target_count} ({100*retention_rate:.4f}%)")

    return all_sequences


def compute_pattern_ids_torch(inputs_float_01: torch.Tensor) -> torch.Tensor:
    """Compute radius-2 neighborhood pattern IDs for each position."""
    left2 = torch.roll(inputs_float_01, shifts=2, dims=1)
    left1 = torch.roll(inputs_float_01, shifts=1, dims=1)
    center = inputs_float_01
    right1 = torch.roll(inputs_float_01, shifts=-1, dims=1)
    right2 = torch.roll(inputs_float_01, shifts=-2, dims=1)

    left2_bits = (left2 > 0.5).long()
    left1_bits = (left1 > 0.5).long()
    center_bits = (center > 0.5).long()
    right1_bits = (right1 > 0.5).long()
    right2_bits = (right2 > 0.5).long()

    pattern_ids = 16 * left2_bits + 8 * left1_bits + 4 * center_bits + 2 * right1_bits + right2_bits
    return pattern_ids


class StraightThroughBernoulli(torch.autograd.Function):
    """Straight-through estimator: hard threshold forward, soft gradient backward."""

    @staticmethod
    def forward(ctx, probs):
        return (probs > 0.5).float()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def gumbel_sigmoid(logits, temperature=1.0, hard=False):
    """Gumbel-Sigmoid for differentiable binary sampling."""
    if temperature > 0.1:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
        logits = logits + gumbel_noise * 0.1

    soft = torch.sigmoid(logits / temperature)

    if hard:
        hard_output = (soft > 0.5).float()
        return hard_output - soft.detach() + soft
    return soft


class CATransformerWithActivations(nn.Module):
    """Transformer that accepts soft inputs and can extract intermediate activations."""

    def __init__(
        self,
        width: int = WIDTH,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.width = width
        self.embedding_dim = embedding_dim

        self.value_projection = nn.Linear(1, embedding_dim)
        self.position_embedding = nn.Embedding(width, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(embedding_dim, 1)

        self._activations = {}

    def forward(self, x, store_activations: bool = False):
        """x: (batch, width) with values in [0, 1]"""
        batch_size = x.shape[0]

        x_expanded = x.unsqueeze(-1)
        value_embeddings = self.value_projection(x_expanded)

        positions = torch.arange(self.width, device=x.device)
        position_embeddings = self.position_embedding(positions).unsqueeze(0).expand(batch_size, -1, -1)

        embeddings = value_embeddings + position_embeddings

        if store_activations:
            self._activations['embeddings'] = embeddings.detach()

        transformed = self.transformer(embeddings)

        if store_activations:
            self._activations['transformer_output'] = transformed.detach()

        logits = self.output_projection(transformed).squeeze(-1)

        if store_activations:
            self._activations['logits'] = logits.detach()

        return logits

    def forward_unrolled_gumbel(self, x, num_steps: int = 2, temperature: float = 1.0, hard: bool = False):
        """Unroll with Gumbel-Sigmoid for differentiable discrete approximation."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            current = gumbel_sigmoid(logits, temperature=temperature, hard=hard)
        return all_logits

    def forward_unrolled_hard(self, x, num_steps: int = 2):
        """Unroll with hard thresholds (for testing)."""
        current = x
        all_logits = []
        for _ in range(num_steps):
            logits = self.forward(current)
            all_logits.append(logits)
            current = (torch.sigmoid(logits) > 0.5).float()
        return all_logits

    def get_activations(self) -> Dict[str, torch.Tensor]:
        return self._activations

    def clear_activations(self):
        self._activations = {}


def train_model(
    config: ExperimentConfig,
    train_sequences: np.ndarray,
    device: torch.device,
    num_epochs: int = 50,
    start_temp: float = 2.0,
    end_temp: float = 0.5
) -> CATransformerWithActivations:
    """
    Train model with:
    - Indirect patterns: masked at loss (standard holdout) - CAN learn via constraints
    - Never-seen patterns: filtered from training data - CANNOT learn (true hallucination test)
    - Visible patterns: directly supervised
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = CATransformerWithActivations().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Prepare training data
    train_inputs = torch.tensor(train_sequences[:, 0], dtype=torch.float32)
    train_targets = [
        torch.tensor(train_sequences[:, t], dtype=torch.float32)
        for t in range(1, NUM_STEPS + 1)
    ]

    train_dataset = TensorDataset(train_inputs, *train_targets)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # Only mask INDIRECT patterns at loss (never-seen are already filtered out)
    indirect_tensor = torch.tensor(config.indirect_patterns, device=device, dtype=torch.long)

    epoch_pbar = tqdm(range(num_epochs), desc="Training", unit="epoch")

    for epoch in epoch_pbar:
        model.train()
        epoch_loss = 0.0

        progress = epoch / (num_epochs - 1) if num_epochs > 1 else 1.0
        temperature = start_temp * ((end_temp / start_temp) ** progress)
        use_hard = (epoch >= num_epochs * 0.8)

        for batch in train_loader:
            inputs = batch[0].to(device)
            targets = [t.to(device) for t in batch[1:]]

            optimizer.zero_grad()

            all_logits = model.forward_unrolled_gumbel(
                inputs, num_steps=NUM_STEPS,
                temperature=temperature, hard=use_hard
            )

            total_loss = 0.0

            # t+1: Mask INDIRECT patterns at loss
            pattern_ids_t1 = compute_pattern_ids_torch(inputs)
            is_indirect_t1 = torch.isin(pattern_ids_t1, indirect_tensor)
            mask_t1 = (~is_indirect_t1).float()

            loss_t1_all = F.binary_cross_entropy_with_logits(all_logits[0], targets[0], reduction="none")
            loss_t1 = (loss_t1_all * mask_t1).sum() / mask_t1.sum().clamp_min(1.0)
            total_loss += loss_t1

            # t+2+: Mask based on TRUE previous row
            for step_idx in range(1, NUM_STEPS):
                prev_true_row = targets[step_idx - 1]
                pattern_ids = compute_pattern_ids_torch(prev_true_row)
                is_indirect = torch.isin(pattern_ids, indirect_tensor)
                mask = (~is_indirect).float()

                loss_step_all = F.binary_cross_entropy_with_logits(
                    all_logits[step_idx], targets[step_idx], reduction="none"
                )
                loss_step = (loss_step_all * mask).sum() / mask.sum().clamp_min(1.0)
                total_loss += loss_step

            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()

        avg_loss = epoch_loss / len(train_loader)
        epoch_pbar.set_postfix(loss=f"{avg_loss:.4f}", temp=f"{temperature:.2f}")

    return model


def extract_activations_by_pattern(
    model: CATransformerWithActivations,
    sequences: np.ndarray,
    device: torch.device,
    pattern_categories: Dict[str, List[int]]
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract activations for each pattern category."""
    model.eval()

    results = {category: {'embeddings': [], 'transformer_output': [], 'logits': [], 'targets': []}
               for category in pattern_categories}

    pattern_to_category = {}
    for category, patterns in pattern_categories.items():
        for p in patterns:
            pattern_to_category[p] = category

    test_inputs = torch.tensor(sequences[:, 0], dtype=torch.float32).to(device)
    test_targets = sequences[:, 1]

    with torch.no_grad():
        for i in range(0, len(test_inputs), 64):
            batch_inputs = test_inputs[i:i+64]
            batch_targets = test_targets[i:i+64]

            _ = model(batch_inputs, store_activations=True)
            activations = model.get_activations()

            pattern_ids = compute_pattern_ids_torch(batch_inputs).cpu().numpy()

            for b in range(len(batch_inputs)):
                for pos in range(WIDTH):
                    pid = pattern_ids[b, pos]
                    if pid in pattern_to_category:
                        category = pattern_to_category[pid]
                        results[category]['embeddings'].append(
                            activations['embeddings'][b, pos].cpu().numpy()
                        )
                        results[category]['transformer_output'].append(
                            activations['transformer_output'][b, pos].cpu().numpy()
                        )
                        results[category]['logits'].append(
                            activations['logits'][b, pos].cpu().numpy()
                        )
                        results[category]['targets'].append(batch_targets[b, pos])

            model.clear_activations()

    for category in results:
        for key in results[category]:
            results[category][key] = np.array(results[category][key])

    return results


def compute_metrics(
    activations: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    """Compute comparison metrics between categories."""
    metrics = {}

    visible_embeddings = activations['visible']['transformer_output']
    visible_mean = visible_embeddings.mean(axis=0)

    for category in activations:
        category_metrics = {}

        embeddings = activations[category]['transformer_output']
        logits = activations[category]['logits']
        targets = activations[category]['targets']

        if len(embeddings) == 0:
            metrics[category] = {'error': 'no samples'}
            continue

        # Cosine similarity to visible mean
        embeddings_mean = embeddings.mean(axis=0)
        category_metrics['cosine_to_visible'] = float(
            cosine_similarity([embeddings_mean], [visible_mean])[0, 0]
        )

        # Mean cosine similarity (sample-wise)
        sample_sims = cosine_similarity(embeddings[:1000], [visible_mean])[:, 0]
        category_metrics['mean_sample_cosine'] = float(np.mean(sample_sims))
        category_metrics['std_sample_cosine'] = float(np.std(sample_sims))

        # Output confidence
        category_metrics['mean_logit_magnitude'] = float(np.mean(np.abs(logits)))
        category_metrics['std_logit_magnitude'] = float(np.std(np.abs(logits)))

        # Classification accuracy
        predictions = (logits > 0).astype(int).flatten()
        accuracy = (predictions == targets).mean()
        category_metrics['accuracy'] = float(accuracy)

        category_metrics['num_samples'] = len(embeddings)

        metrics[category] = category_metrics

    return metrics


def evaluate_model_accuracy(
    model: CATransformerWithActivations,
    sequences: np.ndarray,
    pattern_categories: Dict[str, List[int]],
    device: torch.device
) -> Dict[str, float]:
    """Evaluate accuracy for each pattern category."""
    model.eval()

    test_inputs = torch.tensor(sequences[:, 0], dtype=torch.float32).to(device)
    test_targets = sequences[:, 1]

    pattern_to_category = {}
    for category, patterns in pattern_categories.items():
        for p in patterns:
            pattern_to_category[p] = category

    correct_by_category = {cat: 0 for cat in pattern_categories}
    total_by_category = {cat: 0 for cat in pattern_categories}

    with torch.no_grad():
        for i in range(0, len(test_inputs), 64):
            batch_inputs = test_inputs[i:i+64]
            batch_targets = test_targets[i:i+64]

            logits = model(batch_inputs)
            preds = (torch.sigmoid(logits) > 0.5).long().cpu().numpy()

            pattern_ids = compute_pattern_ids_torch(batch_inputs).cpu().numpy()

            for b in range(len(batch_inputs)):
                for pos in range(WIDTH):
                    pid = pattern_ids[b, pos]
                    if pid in pattern_to_category:
                        category = pattern_to_category[pid]
                        total_by_category[category] += 1
                        if preds[b, pos] == batch_targets[b, pos]:
                            correct_by_category[category] += 1

    accuracies = {}
    for cat in pattern_categories:
        if total_by_category[cat] > 0:
            accuracies[cat] = correct_by_category[cat] / total_by_category[cat]
        else:
            accuracies[cat] = 0.0

    return accuracies


def run_single_experiment(config: ExperimentConfig, device: torch.device) -> Dict:
    """Run a single experiment configuration."""
    print(f"\n{'='*60}")
    print(f"Experiment: seed={config.seed}")
    print(f"  Indirect patterns: {config.indirect_patterns}")
    print(f"  Never-seen patterns: {config.never_seen_patterns}")
    print(f"  Visible patterns: {len(config.visible_patterns)} patterns")
    print(f"  Filter timesteps: t=0..{config.max_timestep_filter}")
    print(f"{'='*60}")

    # Generate training data with never-seen patterns FILTERED OUT
    print("\nGenerating training data (filtering never-seen)...")
    train_sequences = generate_filtered_sequences(
        target_count=config.target_train_sequences,
        never_seen_patterns=config.never_seen_patterns,
        max_timestep=config.max_timestep_filter,
        seed=TRAIN_SEED
    )
    print(f"  Training: {len(train_sequences)} sequences")

    # Generate test data (NO filtering - we want to test on all patterns)
    print("\nGenerating test data (unfiltered)...")
    test_sequences = generate_filtered_sequences(
        target_count=config.target_test_sequences,
        never_seen_patterns=[],  # No filtering for test
        max_timestep=0,
        seed=TEST_SEED
    )
    print(f"  Test: {len(test_sequences)} sequences")

    # Train model
    print("\nTraining model...")
    model = train_model(config, train_sequences, device)

    # Define pattern categories
    pattern_categories = {
        'visible': config.visible_patterns,
        'indirect': config.indirect_patterns,
        'never_seen': config.never_seen_patterns
    }

    # Evaluate accuracy
    print("\nEvaluating accuracy...")
    accuracies = evaluate_model_accuracy(model, test_sequences, pattern_categories, device)

    print("\n--- Accuracy Results ---")
    for cat, acc in accuracies.items():
        print(f"  {cat}: {acc:.1%}")

    # Extract activations
    print("\nExtracting activations...")
    activations = extract_activations_by_pattern(model, test_sequences, device, pattern_categories)

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(activations)

    print("\n--- Mechanistic Metrics ---")
    for cat, cat_metrics in metrics.items():
        if 'error' in cat_metrics:
            print(f"  {cat}: {cat_metrics['error']}")
        else:
            print(f"  {cat}:")
            print(f"    Cosine to visible: {cat_metrics['cosine_to_visible']:.4f}")
            print(f"    Mean logit magnitude: {cat_metrics['mean_logit_magnitude']:.4f}")
            print(f"    Accuracy: {cat_metrics['accuracy']:.1%}")

    # Save results
    os.makedirs(config.output_dir, exist_ok=True)

    results = {
        'config': {
            'indirect_patterns': config.indirect_patterns,
            'never_seen_patterns': config.never_seen_patterns,
            'visible_patterns': config.visible_patterns,
            'seed': config.seed,
            'max_timestep_filter': config.max_timestep_filter
        },
        'data_stats': {
            'train_sequences': len(train_sequences),
            'test_sequences': len(test_sequences),
        },
        'accuracies': accuracies,
        'mechanistic_metrics': metrics
    }

    results_path = os.path.join(config.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Also save as metrics.json for compatibility with filter_completed_runs
    metrics_path = os.path.join(config.output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save model
    model_path = os.path.join(config.output_dir, 'model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'indirect_patterns': config.indirect_patterns,
            'never_seen_patterns': config.never_seen_patterns,
            'visible_patterns': config.visible_patterns,
            'seed': config.seed
        }
    }, model_path)
    print(f"Model saved to: {model_path}")

    return results


def run_multi_pattern_sweep(base_output_dir: str, seeds: List[int], num_never_seen: int = 1, max_timestep: int = 2):
    """
    Run the full multi-pattern experiment.

    Pattern selection for Radius-2 (32 patterns):
    - Indirect (holdout): [0, 1, 2, 3, 4, 5, 6, 7] - 8 patterns (masked at loss)
    - Never-seen (remove): Pattern 13 - chosen because:
      * High frequency (1.391 ratio) - good for training data retention
      * KNN gets it WRONG (neighbors vote 3/5 for 1, but true output is 0)
      * Requires genuine inference, not interpolation
    - Visible (baseline): All other patterns (directly supervised)
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Define pattern groups
    # For clean comparison, use only KNN-wrong patterns for both indirect and never-seen:
    # - Indirect [0, 1]: KNN-wrong, can learn via constraint propagation
    # - Never-seen [13]: KNN-wrong, cannot learn (must hallucinate)
    # Both are equally hard for interpolation, but only indirect can learn
    indirect_patterns = [0, 1]  # KNN-wrong patterns that CAN learn via constraints
    never_seen_patterns = [13]  # KNN-wrong pattern that CANNOT learn (filtered out)
    visible_patterns = [p for p in range(32) if p not in indirect_patterns and p not in never_seen_patterns]

    print(f"\nPattern configuration:")
    print(f"  Indirect: {indirect_patterns}")
    print(f"  Never-seen: {never_seen_patterns}")
    print(f"  Visible: {visible_patterns}")
    print(f"  Max timestep filter: {max_timestep}")

    all_results = []

    for seed in seeds:
        config = ExperimentConfig(
            indirect_patterns=indirect_patterns,
            never_seen_patterns=never_seen_patterns,
            visible_patterns=visible_patterns,
            seed=seed,
            output_dir=os.path.join(base_output_dir, f'seed_{seed}'),
            max_timestep_filter=max_timestep
        )

        results = run_single_experiment(config, device)
        all_results.append(results)

    # Aggregate results
    print("\n" + "="*60)
    print("AGGREGATE RESULTS")
    print("="*60)

    visible_accs = [r['accuracies']['visible'] for r in all_results]
    indirect_accs = [r['accuracies']['indirect'] for r in all_results]
    never_seen_accs = [r['accuracies']['never_seen'] for r in all_results]

    print(f"\nAccuracy (mean ± std across {len(seeds)} seeds):")
    print(f"  Visible:    {np.mean(visible_accs):.1%} ± {np.std(visible_accs):.1%}")
    print(f"  Indirect:   {np.mean(indirect_accs):.1%} ± {np.std(indirect_accs):.1%}")
    print(f"  Never-seen: {np.mean(never_seen_accs):.1%} ± {np.std(never_seen_accs):.1%}")

    indirect_cosines = [r['mechanistic_metrics']['indirect']['cosine_to_visible'] for r in all_results]
    never_seen_cosines = [r['mechanistic_metrics']['never_seen']['cosine_to_visible'] for r in all_results]

    print(f"\nCosine similarity to visible (mean ± std):")
    print(f"  Indirect:   {np.mean(indirect_cosines):.4f} ± {np.std(indirect_cosines):.4f}")
    print(f"  Never-seen: {np.mean(never_seen_cosines):.4f} ± {np.std(never_seen_cosines):.4f}")

    # Save aggregate
    aggregate = {
        'seeds': seeds,
        'pattern_groups': {
            'indirect': indirect_patterns,
            'never_seen': never_seen_patterns,
            'visible': visible_patterns
        },
        'max_timestep_filter': max_timestep,
        'accuracy': {
            'visible': {'mean': float(np.mean(visible_accs)), 'std': float(np.std(visible_accs))},
            'indirect': {'mean': float(np.mean(indirect_accs)), 'std': float(np.std(indirect_accs))},
            'never_seen': {'mean': float(np.mean(never_seen_accs)), 'std': float(np.std(never_seen_accs))}
        },
        'cosine_to_visible': {
            'indirect': {'mean': float(np.mean(indirect_cosines)), 'std': float(np.std(indirect_cosines))},
            'never_seen': {'mean': float(np.mean(never_seen_cosines)), 'std': float(np.std(never_seen_cosines))}
        },
        'all_results': all_results
    }

    aggregate_path = os.path.join(base_output_dir, 'aggregate_results.json')
    with open(aggregate_path, 'w') as f:
        json.dump(aggregate, f, indent=2)
    print(f"\nAggregate results saved to: {aggregate_path}")

    return aggregate


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Mechanistic Learning Signature Experiment')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789],
                       help='Seeds to run')
    parser.add_argument('--output_dir', type=str,
                       default='../results/mechanistic_learning_signature',
                       help='Output directory')
    parser.add_argument('--num_never_seen', type=int, default=1,
                       help='Number of never-seen patterns')
    parser.add_argument('--max_timestep', type=int, default=2,
                       help='Filter never-seen from t=0 to t=max_timestep')
    args = parser.parse_args()

    run_multi_pattern_sweep(args.output_dir, args.seeds, args.num_never_seen, args.max_timestep)


if __name__ == '__main__':
    main()
