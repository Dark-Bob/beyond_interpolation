# Transformers Can Learn Rules They've Never Seen: Proof of Computation Beyond Interpolation.

**By Andy Gray**

Code for the paper "Transformers Can Learn Rules They've Never Seen: Proof of Computation Beyond Interpolation."

We construct tasks where interpolation provably fails and show that standard transformers succeed anyway.

## Key Results

| Experiment | Task | Transformer | Best Baseline | Baseline Type |
|------------|------|-------------|---------------|---------------|
| CA (Rule 150) | Held-out XOR pattern | 100% (47/60 converge) | 0% (provable) | KNN, GP, SVM, RF |
| CA (Rule D, radius-2) | 8 held-out patterns | 96.7% | 0% (provable) | KNN, GP, SVM, RF |
| Symbolic (49 holdouts) | Held-out operator pairs | up to 78.6% (mean 41.8%) | 0–18.2% | KNN, MLP, KRR |

The CA result is a mathematical impossibility result for interpolation: XOR is linearly inseparable, so nearest-neighbour predictors provably achieve 0% on the held-out region. The transformer recovers the rule via constraint propagation through multi-step prediction.

![Interpolation levels](figures/interpolation_levels.png)
*Interpolation accuracy across five representation levels for Rule 150. Input space: provably 0%. Neighbourhood embeddings: empirically 0% (provably 0% after conditioning on position; see appendix). After transformer layers: 94–100%. The function is constructed de novo by computation.*

## Mechanistic Evidence

Circuit extraction recovers XOR computation with zero fit error. Causal substitution tests on the symbolic benchmark confirm the model learns which inputs determine which operator—a double dissociation, not surface correlation.

![Causal substitution test](figures/causal_substitution.png)
*Surgical input replacement: changing (c,d) flips op2 while preserving op1; changing (a,b) flips op1 while preserving op2. A clean double dissociation across all 7 target operators.*

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.0+, on CPU and Apple Silicon (MPS). CUDA also supported.

## Experiment 1: Cellular Automata

A two-layer transformer learns XOR-based CA rules from training data where specific input patterns are held out.

```bash
cd experiment_1

# Run all experiments (main results, baselines, k-sweep)
python all_experiments.py

# Or dry-run to see what would execute
python all_experiments.py --dry-run
```

Results are saved to `experiment_1/results/` as JSON files. Key results:
- `radius2_rule_d_k8_soft/` — Main result (Rule D, soft unrolling)
- `rule150_soft_extended/` — Rule 150, extended training (220 epochs)
- `baseline_*/` — KNN, hidden-state interpolation, and MLP baselines

## Experiment 2: Symbolic Operator Benchmark

An encoder-decoder transformer learns compositional chains of two binary operators over 6-bit integers with one operator pair held out entirely. The model must output the full derivation including intermediate results and operator identities.

```bash
cd experiment_2

# Run case-study holdouts (4 holdouts × 3 conditions × 3 seeds)
python run_all.py --workers 4

# Run coverage study (all 49 holdout pairs, full-familiar condition)
python run_coverage.py --workers 5 --epochs 80

# Run baselines for a specific holdout
python baselines.py --holdout "^|" --seed 42

# Run mechanistic interpretability analysis
python mech_interp.py --model_dir results/holdout_xor_or_seed_42_full_familiar --holdout "^|" --seed 42
```

Results are saved to `experiment_2/results/` as JSON files.

| Script | Purpose |
|--------|---------|
| `train.py` | Single training run. Flags: `--holdout`, `--seed`, `--label_only`, `--opaque` |
| `run_all.py` | Case-study holdouts: 4 pairs × 3 conditions × 3 seeds |
| `run_coverage.py` | Coverage study: all 49 pairs × 3 seeds |
| `baselines.py` | KNN, MLP, KRR baselines |
| `mech_interp.py` | Logit lens, cross-attention, input corruption, head ablation |

## Reproducing paper figures

All reported numbers can be verified from the `results.json` files:

```python
import json
with open("experiment_2/results/holdout_xor_or_seed_42_full_familiar/results.json") as f:
    d = json.load(f)
print(f"Test-set holdout accuracy: {d['final_holdout_accuracy']:.1%}")
```

## Hardware

All experiments use small models (~180K parameters). Tested on CPU, Apple Silicon (MPS), and CUDA.

## Status

Paper forthcoming.
