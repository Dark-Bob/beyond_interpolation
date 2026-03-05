# baseline_leaky_mask Results

Generated: 2026-02-07T20:44:17.342296

## Experiment Configuration

### Rule Information
- **Name**: radius2_rule_d
- **Formula**: ``
- **Radius**: 2
- **Total patterns**: 32

### Hidden Pattern Sets

| Set | Hidden Count | Outputs | Best Constant | Random | Search Space |
|-----|--------------|---------|---------------|--------|-------------|
| [0, 1, 2, 3, 4, 5, 6, 7] | 8 | 0:0, 1:0, 2:0, 3:1, 4:0, 5:1, 6:0, 7:1 | 62.5% | 50.0% | 2^8 = 256 |

### Truth Table
```
Truth Table for radius2_rule_d (radius=2)
=========================================
Pattern | L2 L1 C R1 R2 | Output | Status
--------|---------------|--------|-------
     0  |  0 0 0 0 0  |   0    | visible
     1  |  0 0 0 0 1  |   0    | visible
     2  |  0 0 0 1 0  |   0    | visible
     3  |  0 0 0 1 1  |   1    | visible
     4  |  0 0 1 0 0  |   0    | visible
     5  |  0 0 1 0 1  |   1    | visible
     6  |  0 0 1 1 0  |   0    | visible
     7  |  0 0 1 1 1  |   1    | visible
     8  |  0 1 0 0 0  |   1    | visible
     9  |  0 1 0 0 1  |   1    | visible
    10  |  0 1 0 1 0  |   1    | visible
    11  |  0 1 0 1 1  |   0    | visible
    12  |  0 1 1 0 0  |   1    | visible
    13  |  0 1 1 0 1  |   0    | visible
    14  |  0 1 1 1 0  |   1    | visible
    15  |  0 1 1 1 1  |   0    | visible
    16  |  1 0 0 0 0  |   0    | visible
    17  |  1 0 0 0 1  |   0    | visible
    18  |  1 0 0 1 0  |   1    | visible
    19  |  1 0 0 1 1  |   1    | visible
    20  |  1 0 1 0 0  |   1    | visible
    21  |  1 0 1 0 1  |   1    | visible
    22  |  1 0 1 1 0  |   1    | visible
    23  |  1 0 1 1 1  |   1    | visible
    24  |  1 1 0 0 0  |   1    | visible
    25  |  1 1 0 0 1  |   1    | visible
    26  |  1 1 0 1 0  |   0    | visible
    27  |  1 1 0 1 1  |   0    | visible
    28  |  1 1 1 0 0  |   0    | visible
    29  |  1 1 1 0 1  |   0    | visible
    30  |  1 1 1 1 0  |   0    | visible
    31  |  1 1 1 1 1  |   0    | visible
--------|---------------|--------|-------

Summary:
  Total patterns: 32
  Hidden patterns: 0
  Visible patterns: 32
```

### Training Configuration

- **Unroll mode**: gumbel
- **Timesteps**: 4
- **Epochs**: 50
- **Hidden patterns**: 1 sets

## Training Results

### Summary

| Run | Seed | Holdout Acc | Visible Acc | Status |
|-----|------|-------------|-------------|--------|
| baseline_leaky_mask_seed42 | 42 | 99.8% | 99.9% | OK |
| baseline_leaky_mask_seed456 | 456 | 99.1% | 99.4% | OK |
| baseline_leaky_mask_seed789 | 789 | 99.4% | 99.6% | OK |
| baseline_leaky_mask_seed1111 | 1111 | 99.5% | 99.9% | OK |
| baseline_leaky_mask_seed123 | 123 | 99.4% | 99.8% | OK |
| baseline_leaky_mask_seed1000 | 1000 | 99.0% | 99.5% | OK |
| baseline_leaky_mask_seed2222 | 2222 | 99.2% | 99.6% | OK |
| baseline_leaky_mask_seed3333 | 3333 | 99.2% | 99.4% | OK |
| baseline_leaky_mask_seed5555 | 5555 | 99.9% | 100.0% | OK |
| baseline_leaky_mask_seed4444 | 4444 | 99.0% | 99.1% | OK |

### Run Configuration

| Run | Hidden Patterns | Mode | Steps | Epochs | Width | Batch | LR | Gumbel Temps |
|-----|----------------|------|-------|--------|-------|-------|----|--------------|
| baseline_leaky_mask_seed42 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed456 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed789 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed1111 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed123 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed1000 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed2222 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed3333 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed5555 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_leaky_mask_seed4444 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |

### Statistics

- **Runs**: 10 successful, 0 failed
- **Mean holdout accuracy**: 99.3%
- **Holdout std dev**: 0.3%
- **Holdout range**: 99.0% - 99.9%
- **Perfect accuracy (100%)**: 0/10 runs

### Mask Coverage Audit

Final-epoch mask coverage from training loop.

| Run | t1 masked | t2 masked | t3 masked | t4 masked |
|-----|-----|-----|-----|-----|
| baseline_leaky_mask_seed42 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed456 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed789 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed1111 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed123 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed1000 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed2222 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed3333 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed5555 | 25.0% | 0.0% | 0.0% | 0.0% |
| baseline_leaky_mask_seed4444 | 25.0% | 0.0% | 0.0% | 0.0% |

### Per-Timestep Accuracy

| Run | t+1 | t+2 | t+3 | t+4 |
|-----|-----|-----|-----|-----|
| baseline_leaky_mask_seed42 | 99.9% | 99.6% | 99.3% | 98.8% |
| baseline_leaky_mask_seed456 | 99.3% | 98.2% | 97.2% | 96.1% |
| baseline_leaky_mask_seed789 | 99.5% | 98.6% | 97.5% | 96.5% |
| baseline_leaky_mask_seed1111 | 99.8% | 99.3% | 98.7% | 98.0% |
| baseline_leaky_mask_seed123 | 99.7% | 99.0% | 98.1% | 97.1% |
| baseline_leaky_mask_seed1000 | 99.4% | 98.3% | 97.2% | 96.1% |
| baseline_leaky_mask_seed2222 | 99.5% | 98.4% | 97.3% | 96.2% |
| baseline_leaky_mask_seed3333 | 99.3% | 98.2% | 97.1% | 96.1% |
| baseline_leaky_mask_seed5555 | 99.9% | 99.8% | 99.5% | 99.2% |
| baseline_leaky_mask_seed4444 | 99.1% | 97.9% | 96.8% | 95.7% |

## Training Dynamics

### baseline_leaky_mask_seed42

- **Final holdout**: 99.8% (never reached 100%)
- **Initial loss**: 2.7707
- **Final loss**: 1.1738
- **Loss reduction**: 57.6%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7707 | 36.2% | 55.2% |
| 2 | 2.7534 | - | - |
| 3 | 2.7125 | - | - |
| 4 | 2.6054 | - | - |
| 5 | 2.4976 | 50.7% | 83.2% |
| 6 | 2.3971 | - | - |
| 7 | 2.3117 | - | - |
| 8 | 2.2267 | - | - |
| 9 | 2.1257 | - | - |
| 10 | 2.0141 | 92.1% | 97.9% |
| 11 | 1.8967 | - | - |
| 12 | 1.7824 | - | - |
| 13 | 1.6900 | - | - |
| 14 | 1.5993 | - | - |
| 15 | 1.5138 | 98.6% | 99.3% |
| 16 | 1.4317 | - | - |
| 17 | 1.3619 | - | - |
| 18 | 1.2884 | - | - |
| 19 | 1.2280 | - | - |
| 20 | 1.1738 | 99.8% | 99.9% |

### baseline_leaky_mask_seed456

- **Final holdout**: 99.1% (never reached 100%)
- **Initial loss**: 2.7634
- **Final loss**: 1.0381
- **Loss reduction**: 62.4%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7634 | 35.8% | 55.7% |
| 2 | 2.7541 | - | - |
| 3 | 2.7297 | - | - |
| 4 | 2.5878 | - | - |
| 5 | 2.4402 | 55.2% | 87.9% |
| 6 | 2.3172 | - | - |
| 7 | 2.2172 | - | - |
| 8 | 2.1116 | - | - |
| 9 | 1.9984 | - | - |
| 10 | 1.8771 | 94.9% | 98.2% |
| 11 | 1.7713 | - | - |
| 12 | 1.6547 | - | - |
| 13 | 1.5484 | - | - |
| 14 | 1.4500 | - | - |
| 15 | 1.3598 | 98.1% | 99.3% |
| 16 | 1.2800 | - | - |
| 17 | 1.2113 | - | - |
| 18 | 1.1496 | - | - |
| 19 | 1.0976 | - | - |
| 20 | 1.0381 | 99.1% | 99.4% |

### baseline_leaky_mask_seed789

- **Final holdout**: 99.4% (never reached 100%)
- **Initial loss**: 2.7754
- **Final loss**: 0.7274
- **Loss reduction**: 73.8%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7754 | 36.1% | 55.4% |
| 2 | 2.7551 | - | - |
| 3 | 2.7485 | - | - |
| 4 | 2.6848 | - | - |
| 5 | 2.5867 | 43.1% | 75.8% |
| 6 | 2.4972 | - | - |
| 7 | 2.4152 | - | - |
| 8 | 2.3256 | - | - |
| 9 | 2.2348 | - | - |
| 10 | 2.1396 | 80.3% | 96.0% |
| 11 | 2.0211 | - | - |
| 12 | 1.8899 | - | - |
| 13 | 1.7603 | - | - |
| 14 | 1.6314 | - | - |
| 15 | 1.5279 | 96.2% | 98.6% |
| 16 | 1.4277 | - | - |
| 17 | 1.3287 | - | - |
| 18 | 1.2519 | - | - |
| 19 | 1.1838 | - | - |
| 20 | 1.1083 | 97.9% | 99.0% |
| 21 | 1.0540 | - | - |
| 22 | 1.0084 | - | - |
| 23 | 0.9726 | - | - |
| 24 | 0.9214 | - | - |
| 25 | 0.8864 | 98.8% | 99.3% |
| 26 | 0.8414 | - | - |
| 27 | 0.8152 | - | - |
| 28 | 0.7888 | - | - |
| 29 | 0.7483 | - | - |
| 30 | 0.7274 | 99.4% | 99.6% |

### baseline_leaky_mask_seed1111

- **Final holdout**: 99.5% (never reached 100%)
- **Initial loss**: 2.7609
- **Final loss**: 1.0745
- **Loss reduction**: 61.1%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7609 | 35.3% | 56.2% |
| 2 | 2.7522 | - | - |
| 3 | 2.6782 | - | - |
| 4 | 2.5236 | - | - |
| 5 | 2.4158 | 58.4% | 89.0% |
| 6 | 2.2595 | - | - |
| 7 | 2.0821 | - | - |
| 8 | 1.9014 | - | - |
| 9 | 1.7259 | - | - |
| 10 | 1.5790 | 98.7% | 99.6% |
| 11 | 1.4458 | - | - |
| 12 | 1.3170 | - | - |
| 13 | 1.2186 | - | - |
| 14 | 1.1450 | - | - |
| 15 | 1.0745 | 99.5% | 99.9% |

### baseline_leaky_mask_seed123

- **Final holdout**: 99.4% (never reached 100%)
- **Initial loss**: 2.7649
- **Final loss**: 1.2582
- **Loss reduction**: 54.5%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7649 | 36.0% | 55.7% |
| 2 | 2.7535 | - | - |
| 3 | 2.7182 | - | - |
| 4 | 2.6025 | - | - |
| 5 | 2.4840 | 53.3% | 83.4% |
| 6 | 2.3617 | - | - |
| 7 | 2.2434 | - | - |
| 8 | 2.1010 | - | - |
| 9 | 1.9541 | - | - |
| 10 | 1.8032 | 95.8% | 99.0% |
| 11 | 1.6697 | - | - |
| 12 | 1.5548 | - | - |
| 13 | 1.4509 | - | - |
| 14 | 1.3476 | - | - |
| 15 | 1.2582 | 99.4% | 99.8% |

### baseline_leaky_mask_seed1000

- **Final holdout**: 99.0% (never reached 100%)
- **Initial loss**: 2.7745
- **Final loss**: 1.2462
- **Loss reduction**: 55.1%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7745 | 36.1% | 55.3% |
| 2 | 2.7553 | - | - |
| 3 | 2.7524 | - | - |
| 4 | 2.7060 | - | - |
| 5 | 2.5692 | 47.7% | 79.4% |
| 6 | 2.4647 | - | - |
| 7 | 2.3793 | - | - |
| 8 | 2.3035 | - | - |
| 9 | 2.2343 | - | - |
| 10 | 2.1674 | 77.9% | 94.7% |
| 11 | 2.0982 | - | - |
| 12 | 2.0120 | - | - |
| 13 | 1.9315 | - | - |
| 14 | 1.8488 | - | - |
| 15 | 1.7663 | 97.0% | 99.3% |
| 16 | 1.6992 | - | - |
| 17 | 1.6292 | - | - |
| 18 | 1.5647 | - | - |
| 19 | 1.4911 | - | - |
| 20 | 1.4371 | 98.7% | 99.3% |
| 21 | 1.3874 | - | - |
| 22 | 1.3284 | - | - |
| 23 | 1.2730 | - | - |
| 24 | 1.2331 | - | - |
| 25 | 1.2462 | 99.0% | 99.5% |

### baseline_leaky_mask_seed2222

- **Final holdout**: 99.2% (never reached 100%)
- **Initial loss**: 2.7660
- **Final loss**: 1.2266
- **Loss reduction**: 55.7%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7660 | 35.4% | 56.0% |
| 2 | 2.7534 | - | - |
| 3 | 2.7183 | - | - |
| 4 | 2.5876 | - | - |
| 5 | 2.4606 | 61.6% | 88.1% |
| 6 | 2.2924 | - | - |
| 7 | 2.1398 | - | - |
| 8 | 1.9906 | - | - |
| 9 | 1.8452 | - | - |
| 10 | 1.7232 | 97.3% | 99.1% |
| 11 | 1.5990 | - | - |
| 12 | 1.4836 | - | - |
| 13 | 1.3878 | - | - |
| 14 | 1.3046 | - | - |
| 15 | 1.2266 | 99.2% | 99.6% |

### baseline_leaky_mask_seed3333

- **Final holdout**: 99.2% (never reached 100%)
- **Initial loss**: 2.7664
- **Final loss**: 0.7685
- **Loss reduction**: 72.2%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7664 | 35.4% | 55.9% |
| 2 | 2.7542 | - | - |
| 3 | 2.7497 | - | - |
| 4 | 2.6608 | - | - |
| 5 | 2.4715 | 60.6% | 86.6% |
| 6 | 2.2953 | - | - |
| 7 | 2.1040 | - | - |
| 8 | 1.9396 | - | - |
| 9 | 1.7836 | - | - |
| 10 | 1.6421 | 96.0% | 98.4% |
| 11 | 1.5088 | - | - |
| 12 | 1.4018 | - | - |
| 13 | 1.3046 | - | - |
| 14 | 1.1962 | - | - |
| 15 | 1.0855 | 98.9% | 99.4% |
| 16 | 0.9952 | - | - |
| 17 | 0.9295 | - | - |
| 18 | 0.8673 | - | - |
| 19 | 0.8166 | - | - |
| 20 | 0.7685 | 99.2% | 99.4% |

### baseline_leaky_mask_seed5555

- **Final holdout**: 99.9% (never reached 100%)
- **Initial loss**: 2.7735
- **Final loss**: 1.4766
- **Loss reduction**: 46.8%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7735 | 35.9% | 55.3% |
| 2 | 2.7547 | - | - |
| 3 | 2.7384 | - | - |
| 4 | 2.6415 | - | - |
| 5 | 2.5502 | 42.1% | 77.1% |
| 6 | 2.4660 | - | - |
| 7 | 2.3799 | - | - |
| 8 | 2.2814 | - | - |
| 9 | 2.1797 | - | - |
| 10 | 2.0797 | 88.6% | 96.9% |
| 11 | 1.9726 | - | - |
| 12 | 1.8528 | - | - |
| 13 | 1.7228 | - | - |
| 14 | 1.5961 | - | - |
| 15 | 1.4766 | 99.9% | 100.0% |

### baseline_leaky_mask_seed4444

- **Final holdout**: 99.0% (never reached 100%)
- **Initial loss**: 2.7698
- **Final loss**: 0.8263
- **Loss reduction**: 70.2%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 2.7698 | 35.9% | 55.2% |
| 2 | 2.7550 | - | - |
| 3 | 2.7501 | - | - |
| 4 | 2.6998 | - | - |
| 5 | 2.5951 | 44.4% | 76.6% |
| 6 | 2.4911 | - | - |
| 7 | 2.3957 | - | - |
| 8 | 2.2927 | - | - |
| 9 | 2.1592 | - | - |
| 10 | 2.0006 | 92.5% | 96.8% |
| 11 | 1.8634 | - | - |
| 12 | 1.7492 | - | - |
| 13 | 1.6480 | - | - |
| 14 | 1.5656 | - | - |
| 15 | 1.5058 | 96.5% | 98.0% |
| 16 | 1.4310 | - | - |
| 17 | 1.3847 | - | - |
| 18 | 1.3254 | - | - |
| 19 | 1.2787 | - | - |
| 20 | 1.2383 | 97.4% | 98.2% |
| 21 | 1.1918 | - | - |
| 22 | 1.1582 | - | - |
| 23 | 1.1122 | - | - |
| 24 | 1.0859 | - | - |
| 25 | 1.0387 | 98.1% | 98.6% |
| 26 | 1.0061 | - | - |
| 27 | 0.9972 | - | - |
| 28 | 0.9586 | - | - |
| 29 | 0.9726 | - | - |
| 30 | 0.9188 | 98.3% | 98.7% |
| 31 | 0.8925 | - | - |
| 32 | 0.8963 | - | - |
| 33 | 0.8673 | - | - |
| 34 | 0.8725 | - | - |
| 35 | 0.8446 | 98.6% | 98.9% |
| 36 | 0.8231 | - | - |
| 37 | 0.7954 | - | - |
| 38 | 0.7810 | - | - |
| 39 | 0.8585 | - | - |
| 40 | 0.8263 | 99.0% | 99.1% |

---
*Full results saved to `results.json`*