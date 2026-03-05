# baseline_mlp Results

Generated: 2026-02-10T03:05:09.809372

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
| baseline_mlp_seed42 | 42 | 100.0% | 100.0% | OK |
| baseline_mlp_seed123 | 123 | 100.0% | 100.0% | OK |
| baseline_mlp_seed456 | 456 | 100.0% | 100.0% | OK |
| baseline_mlp_seed1000 | 1000 | 100.0% | 100.0% | OK |
| baseline_mlp_seed789 | 789 | 100.0% | 100.0% | OK |
| baseline_mlp_seed1111 | 1111 | 100.0% | 100.0% | OK |
| baseline_mlp_seed2222 | 2222 | 100.0% | 100.0% | OK |
| baseline_mlp_seed4444 | 4444 | 100.0% | 100.0% | OK |
| baseline_mlp_seed5555 | 5555 | 100.0% | 100.0% | OK |
| baseline_mlp_seed3333 | 3333 | 100.0% | 100.0% | OK |

### Run Configuration

| Run | Hidden Patterns | Mode | Steps | Epochs | Width | Batch | LR | Gumbel Temps |
|-----|----------------|------|-------|--------|-------|-------|----|--------------|
| baseline_mlp_seed42 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed123 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed456 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed1000 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed789 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed1111 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed2222 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed4444 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed5555 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |
| baseline_mlp_seed3333 | [0, 1, 2, 3, 4, 5, 6, 7] | gumbel | 4 | 50 | 101 | 128 | 0.001 | 2.0→0.5 |

### Statistics

- **Runs**: 10 successful, 0 failed
- **Mean holdout accuracy**: 100.0%
- **Holdout std dev**: 0.0%
- **Holdout range**: 100.0% - 100.0%
- **Perfect accuracy (100%)**: 10/10 runs

### Mask Coverage Audit

Final-epoch mask coverage from training loop.

| Run | t1 masked | t2 masked | t3 masked | t4 masked |
|-----|-----|-----|-----|-----|
| baseline_mlp_seed42 | 25.0% | 28.2% | 33.0% | 31.7% |
| baseline_mlp_seed123 | 25.0% | 28.1% | 32.9% | 31.7% |
| baseline_mlp_seed456 | 25.0% | 28.2% | 33.0% | 31.7% |
| baseline_mlp_seed1000 | 24.9% | 28.1% | 33.0% | 31.8% |
| baseline_mlp_seed789 | 25.0% | 28.2% | 33.0% | 31.8% |
| baseline_mlp_seed1111 | 25.0% | 28.2% | 33.0% | 31.8% |
| baseline_mlp_seed2222 | 25.0% | 28.1% | 32.9% | 31.7% |
| baseline_mlp_seed4444 | 25.0% | 28.2% | 33.0% | 31.8% |
| baseline_mlp_seed5555 | 25.0% | 28.1% | 32.9% | 31.7% |
| baseline_mlp_seed3333 | 25.1% | 28.2% | 33.1% | 31.8% |

### Per-Timestep Accuracy

| Run | t+1 | t+2 | t+3 | t+4 |
|-----|-----|-----|-----|-----|
| baseline_mlp_seed42 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed123 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed456 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed1000 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed789 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed1111 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed2222 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed4444 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed5555 | 100.0% | 100.0% | 100.0% | 100.0% |
| baseline_mlp_seed3333 | 100.0% | 100.0% | 100.0% | 100.0% |

## Training Dynamics

### baseline_mlp_seed42

- **First 100% holdout**: Epoch 1
- **Initial loss**: 0.9852
- **Final loss**: 0.9852
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 0.9852 | 100.0% | 100.0% |

### baseline_mlp_seed123

- **First 100% holdout**: Epoch 1
- **Initial loss**: 1.0572
- **Final loss**: 1.0572
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 1.0572 | 100.0% | 100.0% |

### baseline_mlp_seed456

- **First 100% holdout**: Epoch 1
- **Initial loss**: 1.1100
- **Final loss**: 1.1100
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 1.1100 | 100.0% | 100.0% |

### baseline_mlp_seed1000

- **First 100% holdout**: Epoch 1
- **Initial loss**: 0.9940
- **Final loss**: 0.9940
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 0.9940 | 100.0% | 100.0% |

### baseline_mlp_seed789

- **First 100% holdout**: Epoch 1
- **Initial loss**: 1.0150
- **Final loss**: 1.0150
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 1.0150 | 100.0% | 100.0% |

### baseline_mlp_seed1111

- **First 100% holdout**: Epoch 1
- **Initial loss**: 0.9864
- **Final loss**: 0.9864
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 0.9864 | 100.0% | 100.0% |

### baseline_mlp_seed2222

- **First 100% holdout**: Epoch 1
- **Initial loss**: 1.0186
- **Final loss**: 1.0186
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 1.0186 | 100.0% | 100.0% |

### baseline_mlp_seed4444

- **First 100% holdout**: Epoch 1
- **Initial loss**: 0.9562
- **Final loss**: 0.9562
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 0.9562 | 100.0% | 100.0% |

### baseline_mlp_seed5555

- **First 100% holdout**: Epoch 1
- **Initial loss**: 1.0444
- **Final loss**: 1.0444
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 1.0444 | 100.0% | 100.0% |

### baseline_mlp_seed3333

- **First 100% holdout**: Epoch 1
- **Initial loss**: 0.9993
- **Final loss**: 0.9993
- **Loss reduction**: 0.0%

#### Training Progress (Loss every epoch, Holdout every 5)

| Epoch | Loss | Holdout | Visible |
|-------|------|---------|---------|
| 1 | 0.9993 | 100.0% | 100.0% |

---
*Full results saved to `results.json`*