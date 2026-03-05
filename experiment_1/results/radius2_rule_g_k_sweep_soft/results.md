# radius2_rule_g_k_sweep_soft Results

Performance curve for radius-2 Rule G as number of hidden patterns (k) increases.
Rule G: `(left1 XOR (center OR right1)) OR (left2 AND right2)`
Output bias: 62.5% (20/32 output 1). Top-level OR, decomposable structure.
Total patterns: 32. Hidden patterns: list(range(k)).

## Performance Curve

| k | Hidden % | Visible | Runs | Mean Holdout | Std | Min | Max | Perfect |
|---|----------|---------|------|-------------|-----|-----|-----|---------|
| 8 | 25% | 24 | 10 | 99.5% | 0.3% | 98.9% | 100.0% | 1/10 * |
| 14 | 44% | 18 | 7 | 99.2% | 0.3% | 98.7% | 99.6% | 0/7 |
| 16 | 50% | 16 | 10 | 99.2% | 0.5% | 98.2% | 99.8% | 0/10 |
| 20 | 62% | 12 | 10 | 99.2% | 0.2% | 98.9% | 99.6% | 0/10 |
| 24 | 75% | 8 | 10 | 97.1% | 4.2% | 85.3% | 99.8% | 0/10 |
| 26 | 81% | 6 | 10 | 81.3% | 13.6% | 62.4% | 98.7% | 0/10 |
| 27 | 84% | 5 | 10 | 95.7% | 9.3% | 68.0% | 100.0% | 1/10 |
| 28 | 88% | 4 | 10 | 82.3% | 13.0% | 64.0% | 98.9% | 0/10 |

\* = results from existing experiment directory

## k=14 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 456 | 99.2% | 99.7% | 40 |
| 1000 | 99.4% | 99.8% | 15 |
| 1111 | 98.7% | 99.5% | 40 |
| 2222 | 99.2% | 99.6% | 20 |
| 3333 | 99.6% | 99.8% | 35 |
| 4444 | 99.1% | 99.7% | 25 |
| 5555 | 99.4% | 99.8% | 30 |

## k=16 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 99.1% | 99.6% | 40 |
| 123 | 98.5% | 99.7% | 40 |
| 456 | 99.3% | 99.7% | 15 |
| 789 | 98.2% | 99.1% | 40 |
| 1000 | 99.5% | 99.9% | 25 |
| 1111 | 99.8% | 99.9% | 25 |
| 2222 | 99.7% | 99.9% | 25 |
| 3333 | 99.1% | 99.9% | 25 |
| 4444 | 99.3% | 99.7% | 25 |
| 5555 | 99.5% | 99.8% | 20 |

## k=20 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 99.0% | 99.9% | 20 |
| 123 | 98.9% | 100.0% | 35 |
| 456 | 99.0% | 100.0% | 40 |
| 789 | 99.3% | 100.0% | 20 |
| 1000 | 99.1% | 100.0% | 35 |
| 1111 | 99.0% | 99.8% | 30 |
| 2222 | 99.1% | 99.9% | 20 |
| 3333 | 99.0% | 100.0% | 25 |
| 4444 | 99.6% | 99.9% | 20 |
| 5555 | 99.6% | 100.0% | 15 |

## k=24 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 98.7% | 99.7% | 40 |
| 123 | 96.5% | 100.0% | 40 |
| 456 | 95.3% | 99.4% | 40 |
| 789 | 85.3% | 100.0% | 50 |
| 1000 | 99.3% | 99.9% | 15 |
| 1111 | 97.8% | 100.0% | 40 |
| 2222 | 99.4% | 99.9% | 40 |
| 3333 | 99.8% | 100.0% | 20 |
| 4444 | 99.2% | 100.0% | 20 |
| 5555 | 99.6% | 99.9% | 30 |

## k=26 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 73.8% | 97.5% | 50 |
| 123 | 98.7% | 100.0% | 50 |
| 456 | 89.9% | 97.9% | 50 |
| 789 | 86.6% | 99.4% | 50 |
| 1000 | 72.5% | 100.0% | 45 |
| 1111 | 96.4% | 100.0% | 50 |
| 2222 | 98.6% | 100.0% | 50 |
| 3333 | 62.4% | 100.0% | 15 |
| 4444 | 68.3% | 100.0% | 50 |
| 5555 | 65.3% | 50.4% | 45 |

## k=27 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 99.5% | 100.0% | 25 |
| 123 | 99.7% | 100.0% | 25 |
| 456 | 99.2% | 100.0% | 35 |
| 789 | 98.7% | 100.0% | 40 |
| 1000 | 99.0% | 100.0% | 40 |
| 1111 | 99.2% | 100.0% | 20 |
| 2222 | 68.0% | 100.0% | 50 |
| 3333 | 98.7% | 100.0% | 40 |
| 4444 | 95.0% | 100.0% | 45 |
| 5555 | 100.0% | 100.0% | 30 |

## k=28 — Per-Seed Results

| Seed | Holdout Acc | Visible Acc | Best Epoch |
|------|-------------|-------------|------------|
| 42 | 77.1% | 100.0% | 45 |
| 123 | 66.4% | 99.8% | 50 |
| 456 | 64.0% | 99.9% | 50 |
| 789 | 78.3% | 100.0% | 50 |
| 1000 | 95.5% | 100.0% | 50 |
| 1111 | 97.8% | 100.0% | 45 |
| 2222 | 98.9% | 100.0% | 50 |
| 3333 | 97.4% | 100.0% | 50 |
| 4444 | 72.2% | 100.0% | 50 |
| 5555 | 75.4% | 100.0% | 45 |

## Interpretation

Rule G has a top-level OR and decomposable structure, giving it a 62.5% output
bias (vs 50% for Rule D). This structural advantage allows constraint propagation
to succeed at much higher k values. Comparing this curve with Rule D's k-sweep
demonstrates that the performance cliff depends on intrinsic rule complexity,
not just the hiding ratio.

## Rule G vs Rule D Comparison

| Property | Rule D | Rule G |
|----------|--------|--------|
| Formula | `left1 XOR ((center OR right1) AND (left2 OR right2))` | `(left1 XOR (center OR right1)) OR (left2 AND right2)` |
| Top-level op | XOR (maximally non-linear) | OR (biased toward 1) |
| Output bias | 50.0% (16/32) | 62.5% (20/32) |
| Decomposable | No (single XOR expression) | Yes (independent AND term) |
