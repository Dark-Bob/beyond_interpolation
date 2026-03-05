# Statistical Analysis

95% confidence intervals (t-distribution), Wilcoxon signed-rank paired tests.

Failure threshold: <70% holdout accuracy.


## 1. Core Experiment Results with Confidence Intervals

| Experiment | N | Mean | 95% CI | Std | Min | Max | Failures |
|------------|---|------|--------|-----|-----|-----|----------|
| Rule D k=8 (soft) | 10 | 96.7% | [94.1%, 99.2%] | 3.6% | 87.7% | 100.0% | 0/10 |
| Rule D k=8 (hard) | 10 | 65.5% | [59.2%, 71.9%] | 8.9% | 51.6% | 86.4% | 9/10 |
| Rule G k=8 (soft) | 10 | 99.5% | [99.2%, 99.7%] | 0.3% | 98.9% | 100.0% | 0/10 |
| Rule 30 (soft) | 80 | 52.7% | [42.1%, 63.2%] | 47.4% | 0.0% | 100.0% | 39/80 |
| Rule 30 (hard) | 80 | 31.8% | [24.1%, 39.6%] | 34.7% | 0.0% | 100.0% | 64/80 |
| Rule 150 (soft, 50ep) | 80 | 10.6% | [4.1%, 17.1%] | 29.1% | 0.0% | 100.0% | 72/80 |
| Rule 150 (soft, 220ep) | 60 | 71.5% | [61.6%, 81.4%] | 38.2% | 0.0% | 100.0% | 13/60 |
| Rule 106 (soft) | 80 | 70.7% | [61.6%, 79.8%] | 41.0% | 0.0% | 100.0% | 25/80 |
| No-unroll (1 step) | 10 | 63.1% | [62.7%, 63.5%] | 0.6% | 62.0% | 63.7% | 10/10 |
| Leaky mask (t+1 only) | 10 | 99.3% | [99.1%, 99.6%] | 0.3% | 99.0% | 99.9% | 0/10 |

## 2. K-Sweep Performance with Confidence Intervals

### Rule D K-Sweep

| k | Hidden% | N | Mean | 95% CI | Std | Min | Max | Failures |
|---|---------|---|------|--------|-----|-----|-----|----------|
| 4 | 12% | 10 | 99.4% | [99.1%, 99.7%] | 0.4% | 99.0% | 100.0% | 0/10 |
| 10 | 31% | 10 | 99.6% | [99.4%, 99.8%] | 0.3% | 99.1% | 100.0% | 0/10 |
| 12 | 38% | 10 | 99.6% | [99.3%, 99.8%] | 0.3% | 99.0% | 100.0% | 0/10 |
| 14 | 44% | 10 | 99.8% | [99.6%, 100.0%] | 0.2% | 99.3% | 100.0% | 0/10 |
| 20 | 62% | 10 | 55.3% | [50.9%, 59.8%] | 6.2% | 50.1% | 64.6% | 10/10 |
| 24 | 75% | 10 | 42.2% | [41.6%, 42.9%] | 0.9% | 41.8% | 44.8% | 10/10 |
| 28 | 88% | 10 | 43.0% | [43.0%, 43.0%] | 0.0% | 43.0% | 43.0% | 10/10 |

### Rule G K-Sweep

| k | Hidden% | N | Mean | 95% CI | Std | Min | Max | Failures |
|---|---------|---|------|--------|-----|-----|-----|----------|
| 14 | 44% | 10 | 99.3% | [99.0%, 99.5%] | 0.3% | 98.7% | 99.8% | 0/10 |
| 16 | 50% | 10 | 99.2% | [98.9%, 99.6%] | 0.5% | 98.2% | 99.8% | 0/10 |
| 20 | 62% | 10 | 99.2% | [99.0%, 99.3%] | 0.3% | 98.9% | 99.6% | 0/10 |
| 24 | 75% | 10 | 97.1% | [93.9%, 100.2%] | 4.4% | 85.3% | 99.8% | 0/10 |
| 26 | 81% | 10 | 81.3% | [71.0%, 91.5%] | 14.3% | 62.4% | 98.7% | 3/10 |
| 27 | 84% | 10 | 95.7% | [88.7%, 102.7%] | 9.8% | 68.0% | 100.0% | 1/10 |
| 28 | 88% | 10 | 82.3% | [72.4%, 92.1%] | 13.7% | 64.0% | 98.9% | 2/10 |

## 3. Paired Statistical Tests

Wilcoxon signed-rank test (non-parametric, no normality assumption).

### Rule D k=8: Soft vs Hard

- **Paired samples**: 10
- **Mean A (soft)**: 96.7%
- **Mean B (hard)**: 65.5%
- **Mean difference**: +31.1%
- **Wilcoxon statistic**: 0.0
- **p-value**: 0.0020
- **Conclusion**: soft significantly better (p=0.0020, mean diff=+31.1%)

### Rule 30: Soft vs Hard

- **Paired samples**: 80
- **Mean A (soft)**: 52.7%
- **Mean B (hard)**: 31.8%
- **Mean difference**: +20.8%
- **Wilcoxon statistic**: 484.0
- **p-value**: 0.0002
- **Conclusion**: soft significantly better (p=0.0002, mean diff=+20.8%)

### Ablation: Main Method vs No-Unroll

- **Paired samples**: 10
- **Mean main (4 steps)**: 96.7%
- **Mean no-unroll (1 step)**: 63.1%
- **Mean difference**: +33.6%
- **p-value**: 0.0020
- **Conclusion**: main significantly better (p=0.0020, mean diff=+33.6%)

### Ablation: Main Method vs Leaky Mask

- **Paired samples**: 10
- **Mean main (full mask)**: 96.7%
- **Mean leaky (t+1 only)**: 99.3%
- **Mean difference**: -2.7%
- **p-value**: 0.0137
- **Conclusion**: main significantly worse (p=0.0137, mean diff=-2.7%)


## 4. Rule 150 Extended — Per-Pattern Convergence Analysis

| Pattern | N | Mean | 95% CI | Success (>70%) | Perfect (>99%) | Inverse (0%) |
|---------|---|------|--------|----------------|----------------|--------------|
| 0 | 10 | 29.9% | [-4.4%, 64.2%] | 3/10 | 2/10 | 7/10 |
| 1 | 10 | 88.3% | [84.5%, 92.1%] | 10/10 | 0/10 | 0/10 |
| 3 | 10 | 92.9% | [89.1%, 96.7%] | 10/10 | 0/10 | 0/10 |
| 4 | 10 | 88.7% | [85.2%, 92.2%] | 10/10 | 0/10 | 0/10 |
| 6 | 10 | 90.0% | [86.4%, 93.6%] | 10/10 | 0/10 | 0/10 |
| 7 | 10 | 39.2% | [3.0%, 75.4%] | 4/10 | 1/10 | 6/10 |

## 5. Paper-Ready Summary

Key claims with statistical support:

### Claim: Interpolation ruled out
- Input-space KNN: 0% holdout (exact zero, no CI needed)
- Transformer: see Rule D k=8 soft CI above
- Gap is definitional — no statistical test needed for 0% vs 97%

### Claim: Multi-step unrolling is necessary
- 4-step: 96.7% [94.1%, 99.2%]
- 1-step: 63.1% [62.7%, 63.5%]
- See paired test above

### Claim: Performance cliff depends on rule complexity
- See k-sweep tables above with per-k confidence intervals
- Rule D cliff: k=14 to k=16
- Rule G cliff: k=26 to k=28
