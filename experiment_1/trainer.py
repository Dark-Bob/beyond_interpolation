"""
No-leak training loop for cellular automata experiments.

Key methodology:
- Holdout patterns are masked at ALL timesteps (t+1 through t+num_steps)
- Masking uses ground truth labels, not model predictions
- Model receives ZERO direct supervision on holdout patterns

Supports multiple unrolling modes:
- soft: Sigmoid probabilities (smooth gradients)
- hard: Hard thresholds (blocked gradients)
- gumbel: Gumbel-sigmoid with temperature annealing
- ste: Straight-through estimator (hard forward, soft backward)
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import CADataGenerator, compute_pattern_ids_torch_radius1, compute_pattern_ids_torch_radius2
from model import CATransformer


class CATrainer:
    """
    Trainer for cellular automata rule learning experiments.

    Implements no-leak methodology: holdout patterns are masked at ALL timesteps.
    """

    def __init__(
        self,
        rule_function,
        radius,
        hidden_patterns,
        num_steps=4,
        unroll_mode='gumbel',
        width=101,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=128,
        dropout=0.1,
        batch_size=128,
        learning_rate=1e-3,
        num_epochs=50,
        gumbel_anneal_epochs=None,
        gumbel_start_temp=2.0,
        gumbel_end_temp=0.5,
        mask_all_steps=True,
        device=None,
        model_class=None,
        model_kwargs=None,
    ):
        self.rule_function = rule_function
        self.radius = radius
        self.hidden_patterns = hidden_patterns
        self.num_steps = num_steps
        self.unroll_mode = unroll_mode
        self.mask_all_steps = mask_all_steps
        self.width = width
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.gumbel_start_temp = gumbel_start_temp
        self.gumbel_end_temp = gumbel_end_temp
        self.gumbel_anneal_epochs = gumbel_anneal_epochs or num_epochs

        # Device setup
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
            elif torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        # Data generator
        self.data_generator = CADataGenerator(
            rule_function=rule_function,
            radius=radius,
            width=width,
            num_steps=num_steps
        )

        # Model — use custom class if provided, otherwise default to CATransformer
        if model_class is not None:
            kwargs = model_kwargs or {}
            self.model = model_class(**kwargs).to(self.device)
        else:
            self.model = CATransformer(
                width=width,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                feedforward_dim=feedforward_dim,
                dropout=dropout
            ).to(self.device)

        # Pattern ID computation function
        if self.data_generator.radius == 1:
            self.compute_pattern_ids_torch = compute_pattern_ids_torch_radius1
        else:
            self.compute_pattern_ids_torch = compute_pattern_ids_torch_radius2

        # Hidden patterns tensor
        self.hidden_patterns_tensor = torch.tensor(
            hidden_patterns, device=self.device, dtype=torch.long
        )

        # Metrics tracking
        self.metrics = {
            'epoch_losses': [],
            'holdout_accuracies': [],
            'other_accuracies': [],
            'temperatures': [],
            'mask_coverage': [],
        }

    def _prepare_data(self, train_sequences, test_sequences):
        """Prepare DataLoader from sequences."""
        train_inputs = torch.tensor(train_sequences[:, 0], dtype=torch.float32)
        train_targets = [
            torch.tensor(train_sequences[:, t], dtype=torch.float32)
            for t in range(1, self.num_steps + 1)
        ]

        train_dataset = TensorDataset(train_inputs, *train_targets)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        return train_loader, test_sequences

    def _compute_masked_loss(self, logits, targets, pattern_ids):
        """
        Compute BCE loss with masking for hidden patterns.

        Args:
            logits: Model output logits
            targets: Ground truth targets
            pattern_ids: Pattern IDs for each position

        Returns:
            Masked loss (average over non-hidden positions)
        """
        is_hidden = torch.isin(pattern_ids, self.hidden_patterns_tensor)
        mask = (~is_hidden).float()

        loss_all = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        masked_loss = (loss_all * mask).sum() / mask.sum().clamp_min(1.0)

        return masked_loss

    def _forward_unrolled(self, inputs, temperature=None, use_hard=False):
        """Apply the appropriate unrolling method."""
        if self.unroll_mode == 'soft':
            return self.model.forward_unrolled_soft(inputs, self.num_steps)
        elif self.unroll_mode == 'hard':
            return self.model.forward_unrolled_hard(inputs, self.num_steps)
        elif self.unroll_mode == 'ste':
            return self.model.forward_unrolled_ste(inputs, self.num_steps)
        elif self.unroll_mode == 'gumbel':
            return self.model.forward_unrolled_gumbel(
                inputs, self.num_steps, temperature=temperature, hard=use_hard
            )
        else:
            raise ValueError(f"Unknown unroll mode: {self.unroll_mode}")

    def _evaluate_holdout(self, test_sequences):
        """
        Evaluate accuracy on holdout vs other patterns.

        Returns:
            (holdout_accuracy, other_accuracy) at t+1
        """
        self.model.eval()

        test_inputs = torch.tensor(test_sequences[:, 0], dtype=torch.float32).to(self.device)
        test_t1_truth = test_sequences[:, 1]

        with torch.no_grad():
            all_logits = self.model.forward_unrolled_hard(test_inputs, self.num_steps)
            t1_preds = (torch.sigmoid(all_logits[0]) > 0.5).long().cpu().numpy()

        hidden_set = set(self.hidden_patterns)
        holdout_correct, holdout_total = 0, 0
        other_correct, other_total = 0, 0

        for sample_idx in range(len(test_sequences)):
            row_0 = test_sequences[sample_idx, 0].astype(np.int64)
            pattern_ids = self.data_generator.compute_pattern_ids(row_0)

            is_correct = (t1_preds[sample_idx] == test_t1_truth[sample_idx])

            hidden_mask = np.isin(pattern_ids, list(hidden_set))
            holdout_total += int(hidden_mask.sum())
            holdout_correct += int((is_correct & hidden_mask).sum())

            other_mask = ~hidden_mask
            other_total += int(other_mask.sum())
            other_correct += int((is_correct & other_mask).sum())

        holdout_acc = holdout_correct / holdout_total if holdout_total > 0 else 0.0
        other_acc = other_correct / other_total if other_total > 0 else 0.0

        return holdout_acc, other_acc

    def train(self, train_sequences, test_sequences, seed=42, verbose=True, log_prefix=None,
              early_stopping_threshold=None):
        """
        Train the model with no-leak masking.

        Args:
            train_sequences: (num_samples, num_steps+1, width) training data
            test_sequences: (num_samples, num_steps+1, width) test data
            seed: Random seed
            verbose: Print progress
            log_prefix: Prefix for log messages (for parallel runs)
            early_stopping_threshold: Stop if holdout accuracy reaches this threshold (e.g. 0.95).
                                     None means no early stopping.

        Returns:
            dict with training results
        """
        if log_prefix is None:
            log_prefix = f"{self.rule_function.__name__}/p{'_'.join(map(str, self.hidden_patterns))}/s{seed}"
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Reset model weights
        for layer in self.model.modules():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        train_loader, test_sequences = self._prepare_data(train_sequences, test_sequences)

        # Reset metrics
        self.metrics = {
            'epoch_losses': [],
            'holdout_accuracies': [],
            'other_accuracies': [],
            'temperatures': [],
            'mask_coverage': [],
        }

        # Print start message
        if verbose:
            es_msg = f", stop_at={early_stopping_threshold:.0%}" if early_stopping_threshold else ""
            print(f"[{log_prefix}] Starting training: {self.num_epochs} epochs, device={self.device}{es_msg}", flush=True)

        # Early stopping tracking
        best_holdout_acc = -1.0
        best_epoch = 0
        best_model_state = None
        stopped_early = False

        epoch_iterator = range(self.num_epochs)

        for epoch in epoch_iterator:
            self.model.train()
            epoch_loss = 0.0
            epoch_mask_counts = {
                f"t{step}": {'hidden': 0, 'total': 0} for step in range(1, self.num_steps + 1)
            }

            # Temperature annealing for Gumbel
            progress = epoch / (self.gumbel_anneal_epochs - 1) if self.gumbel_anneal_epochs > 1 else 1.0
            temperature = self.gumbel_start_temp * (
                (self.gumbel_end_temp / self.gumbel_start_temp) ** progress
            )
            use_hard = (epoch >= self.gumbel_anneal_epochs * 0.8)  # Hard outputs in last 20%

            batch_iterator = train_loader

            for batch in batch_iterator:
                inputs = batch[0].to(self.device)
                targets = [t.to(self.device) for t in batch[1:]]

                optimizer.zero_grad()

                all_logits = self._forward_unrolled(inputs, temperature, use_hard)

                # Compute loss with no-leak masking
                total_loss = 0.0

                # t+1: Mask based on input patterns
                pattern_ids_t1 = self.compute_pattern_ids_torch(inputs)
                hidden_mask_t1 = torch.isin(pattern_ids_t1, self.hidden_patterns_tensor)
                epoch_mask_counts['t1']['hidden'] += int(hidden_mask_t1.sum().item())
                epoch_mask_counts['t1']['total'] += int(hidden_mask_t1.numel())
                loss_t1 = self._compute_masked_loss(all_logits[0], targets[0], pattern_ids_t1)
                total_loss += loss_t1

                # t+2, t+3, ...: Mask based on TRUE previous row patterns
                # When mask_all_steps=False (leaky), compute unmasked loss at t+2+
                for step_idx in range(1, self.num_steps):
                    if self.mask_all_steps:
                        prev_true_row = targets[step_idx - 1]
                        pattern_ids = self.compute_pattern_ids_torch(prev_true_row)
                        hidden_mask = torch.isin(pattern_ids, self.hidden_patterns_tensor)
                        step_key = f"t{step_idx + 1}"
                        epoch_mask_counts[step_key]['hidden'] += int(hidden_mask.sum().item())
                        epoch_mask_counts[step_key]['total'] += int(hidden_mask.numel())
                        loss_step = self._compute_masked_loss(
                            all_logits[step_idx], targets[step_idx], pattern_ids
                        )
                    else:
                        step_key = f"t{step_idx + 1}"
                        epoch_mask_counts[step_key]['hidden'] += 0
                        epoch_mask_counts[step_key]['total'] += int(targets[step_idx].numel())
                        loss_step = F.binary_cross_entropy_with_logits(
                            all_logits[step_idx], targets[step_idx]
                        )
                    total_loss += loss_step

                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()

            avg_loss = epoch_loss / len(train_loader)
            self.metrics['epoch_losses'].append(avg_loss)
            self.metrics['temperatures'].append(temperature)
            epoch_mask_summary = {}
            for step_key, counts in epoch_mask_counts.items():
                total = counts['total']
                hidden = counts['hidden']
                pct_hidden = hidden / total if total else 0.0
                epoch_mask_summary[step_key] = {
                    'hidden': hidden,
                    'total': total,
                    'pct_hidden': pct_hidden,
                }
            self.metrics['mask_coverage'].append({
                'epoch': epoch + 1,
                'steps': epoch_mask_summary,
            })

            # Print loss every epoch
            if verbose:
                print(f"[{log_prefix}] Epoch {epoch+1}/{self.num_epochs}: Loss={avg_loss:.4f}", end="", flush=True)

            # Evaluate holdout accuracy every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == self.num_epochs - 1:
                holdout_acc, other_acc = self._evaluate_holdout(test_sequences)
                self.metrics['holdout_accuracies'].append({
                    'epoch': epoch + 1,
                    'holdout': holdout_acc,
                    'other': other_acc,
                })

                # Track best model
                if holdout_acc > best_holdout_acc:
                    best_holdout_acc = holdout_acc
                    best_epoch = epoch + 1
                    best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

                if verbose:
                    print(f", Holdout={holdout_acc:.1%}, Visible={other_acc:.1%}", flush=True)

                # Stop if we've reached the target threshold
                if early_stopping_threshold and holdout_acc >= early_stopping_threshold:
                    if verbose:
                        print(f"[{log_prefix}] Target reached at epoch {epoch+1}: {holdout_acc:.1%} >= {early_stopping_threshold:.0%}", flush=True)
                    stopped_early = True
                    break
            elif verbose:
                print(flush=True)  # Just newline for non-eval epochs

        # Restore best model if we tracked it (always do this if early stopping enabled)
        if early_stopping_threshold and best_model_state is not None and not stopped_early:
            # Only restore if we didn't stop early (stopped early means current model is best)
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
            if verbose:
                print(f"[{log_prefix}] Restored best model from epoch {best_epoch} ({best_holdout_acc:.1%})", flush=True)

        # Final evaluation
        final_holdout, final_other = self._evaluate_holdout(test_sequences)

        # Compute accuracy at all timesteps
        step_accuracies = self._evaluate_all_steps(test_sequences)

        actual_epochs = len(self.metrics['epoch_losses'])
        return {
            'rule_function': self.rule_function.__name__,
            'radius': self.radius,
            'hidden_patterns': self.hidden_patterns,
            'num_hidden': len(self.hidden_patterns),
            'unroll_mode': self.unroll_mode,
            'mask_all_steps': self.mask_all_steps,
            'num_steps': self.num_steps,
            'num_epochs': self.num_epochs,
            'actual_epochs': actual_epochs,
            'early_stopped': stopped_early,
            'early_stopping_threshold': early_stopping_threshold,
            'best_epoch': best_epoch,
            'best_holdout_accuracy': best_holdout_acc,
            'width': self.width,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'gumbel_start_temp': self.gumbel_start_temp,
            'gumbel_end_temp': self.gumbel_end_temp,
            'seed': seed,
            'final_holdout_accuracy': final_holdout,
            'final_other_accuracy': final_other,
            'step_accuracies': step_accuracies,
            'epoch_losses': self.metrics['epoch_losses'],
            'holdout_history': self.metrics['holdout_accuracies'],
            'temperatures': self.metrics['temperatures'],
            'mask_coverage': self.metrics['mask_coverage'],
        }

    def _evaluate_all_steps(self, test_sequences):
        """Evaluate accuracy at each timestep."""
        self.model.eval()

        test_inputs = torch.tensor(test_sequences[:, 0], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            all_logits = self.model.forward_unrolled_hard(test_inputs, self.num_steps)

        accuracies = {}
        for step in range(self.num_steps):
            preds = (torch.sigmoid(all_logits[step]) > 0.5).long().cpu().numpy()
            truth = test_sequences[:, step + 1]
            acc = (preds == truth).mean()
            accuracies[f't{step+1}'] = float(acc)

        return accuracies

    def save_model(self, path):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'rule_function': self.rule_function.__name__,
            'radius': self.radius,
            'hidden_patterns': self.hidden_patterns,
            'num_steps': self.num_steps,
            'unroll_mode': self.unroll_mode,
            'width': self.width,
        }, path)

    def save_metrics(self, path, results):
        """Save metrics to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
