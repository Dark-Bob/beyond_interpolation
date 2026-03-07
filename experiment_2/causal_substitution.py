"""
Causal substitution test: verify the model has learned which inputs determine which operator.

Starting from unambiguous examples of a holdout chain, we surgically replace:
  - (c, d) with values consistent with a different second operator (holding a, b fixed)
  - (a, b) with values consistent with a different first operator (holding c, d fixed)

Only substitutions that produce unambiguous inputs for the target chain are used.

Saves raw results to JSON and generates the causal_substitution figure.

Usage:
    python3 causal_substitution.py --model_dir results/holdout_xor_or_seed_42_full_familiar \
                                   --holdout "^|" --seed 42
"""

import os
import json
import argparse
import random

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import (
    OPERATORS, OP_LIST, OP_NAMES, ALL_CHAINS, N,
    DEFAULT_EMBEDDING_DIM, DEFAULT_NUM_HEADS, DEFAULT_NUM_LAYERS,
    DEFAULT_FEEDFORWARD_DIM, DEFAULT_DROPOUT,
)
from data import (
    build_vocab, generate_unambiguous_pool, find_valid_chains,
    _precompute_unambiguous,
)
from model import SimpleTransformer
from train import extract_chain


def load_model(model_dir, device):
    """Load a trained model."""
    vocab, token_to_id, id_to_token = build_vocab(use_opaque=False)
    model = SimpleTransformer(
        vocab_size=len(vocab), pad_id=token_to_id['<pad>'],
        embedding_dim=DEFAULT_EMBEDDING_DIM, num_heads=DEFAULT_NUM_HEADS,
        num_layers=DEFAULT_NUM_LAYERS, feedforward_dim=DEFAULT_FEEDFORWARD_DIM,
        dropout=DEFAULT_DROPOUT,
    ).to(device)

    checkpoint = os.path.join(model_dir, "best_model.pt")
    if not os.path.exists(checkpoint):
        checkpoint = os.path.join(model_dir, "final_model.pt")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.eval()
    return model, vocab, token_to_id, id_to_token


def predict_chain(model, src_tokens, token_to_id, id_to_token, device):
    """Run inference on a single input and extract predicted (op1, op2)."""
    src = torch.tensor([src_tokens], dtype=torch.long, device=device)
    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']
    generated = model.generate(src, sos_id, eos_id, max_len=25)
    chain = extract_chain(generated[0], id_to_token, OP_LIST)
    if chain and len(chain) == 2:
        return chain[0], chain[1]
    return None, None


def predict_chain_batch(model, src_batch, token_to_id, id_to_token, device):
    """Run inference on a batch of inputs."""
    src = torch.tensor(src_batch, dtype=torch.long, device=device)
    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']
    generated = model.generate(src, sos_id, eos_id, max_len=25)
    results = []
    for i in range(len(src_batch)):
        chain = extract_chain(generated[i], id_to_token, OP_LIST)
        if chain and len(chain) == 2:
            results.append((chain[0], chain[1]))
        else:
            results.append((None, None))
    return results


def make_src_tokens(a, b, c, d, u, token_to_id):
    """Build encoder input tokens from numeric values."""
    return [token_to_id[str(v)] for v in [a, b, c, d, u]]


def build_unambiguous_index(chain):
    """Build a lookup: (a, b) -> list of (c, e, d) for unambiguous examples of chain."""
    unamb = _precompute_unambiguous(chain)  # shape (K, 5): a, b, c, e, d
    index = {}
    for row in unamb:
        a, b, c, e, d = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        index.setdefault((a, b), []).append((c, e, d))
    return index


def build_unambiguous_index_cd(chain):
    """Build a lookup: (c, d) -> list of (a, b, e) for unambiguous examples of chain."""
    unamb = _precompute_unambiguous(chain)
    index = {}
    for row in unamb:
        a, b, c, e, d = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        index.setdefault((c, d), []).append((a, b, e))
    return index


def run_substitution_test(model, holdout, token_to_id, id_to_token, device,
                          max_per_target=200, seed=42):
    """Run the full causal substitution test.

    For swap (c,d): find pairs of unambiguous examples for base chain and target chain
    that share the same (a,b). Replace (c, d) from target chain's example.

    For swap (a,b): find pairs that share the same (c, d). Replace (a, b).
    """
    rng = np.random.RandomState(seed + 77777)
    op1_base, op2_base = holdout[0], holdout[1]

    # Build (a,b) index for the base chain
    base_ab_index = build_unambiguous_index(holdout)
    base_cd_index = build_unambiguous_index_cd(holdout)

    results = {
        'holdout': holdout,
        'swap_cd': {},
        'swap_ab': {},
    }

    batch_size = 64

    # --- Swap (c, d): change op2 ---
    print(f"\nSwap (c,d) tests:")
    for target_op2 in OP_LIST:
        target_chain = op1_base + target_op2
        target_ab_index = build_unambiguous_index(target_chain)

        # Find shared (a,b) pairs — sorted for determinism
        shared_ab = sorted(set(base_ab_index.keys()) & set(target_ab_index.keys()))

        # Build substituted inputs
        inputs = []
        for ab in shared_ab:
            if len(inputs) >= max_per_target:
                break
            a, b = ab
            # Pick a random target (c, e, d) — u is random
            target_opts = target_ab_index[ab]
            idx = rng.randint(0, len(target_opts))
            c_new, e_new, d_new = target_opts[idx]
            u = rng.randint(0, N)
            src = make_src_tokens(a, b, c_new, d_new, u, token_to_id)
            inputs.append(src)

        if not inputs:
            print(f"  {target_op2}: no shared (a,b) pairs found")
            results['swap_cd'][target_op2] = {
                'op2_flipped_pct': 0, 'op1_preserved_pct': 0, 'n': 0,
            }
            continue

        # Run inference in batches
        op2_correct = 0
        op1_preserved = 0
        total = len(inputs)

        for i in range(0, total, batch_size):
            batch = inputs[i:i+batch_size]
            preds = predict_chain_batch(model, batch, token_to_id, id_to_token, device)
            for pred_op1, pred_op2 in preds:
                if pred_op2 == target_op2:
                    op2_correct += 1
                if pred_op1 == op1_base:
                    op1_preserved += 1

        results['swap_cd'][target_op2] = {
            'op2_flipped_pct': round(op2_correct / total * 100, 1),
            'op1_preserved_pct': round(op1_preserved / total * 100, 1),
            'n': total,
        }
        print(f"  {target_op2} ({OP_NAMES.get(target_op2, target_op2):>5s}): "
              f"op2→target {op2_correct/total*100:5.1f}%, "
              f"op1 kept {op1_preserved/total*100:5.1f}%  (n={total})")

    # --- Swap (a, b): change op1 ---
    print(f"\nSwap (a,b) tests:")
    for target_op1 in OP_LIST:
        target_chain = target_op1 + op2_base
        target_cd_index = build_unambiguous_index_cd(target_chain)

        # Find shared (c, d) pairs — sorted for determinism
        shared_cd = sorted(set(base_cd_index.keys()) & set(target_cd_index.keys()))

        inputs = []
        for cd in shared_cd:
            if len(inputs) >= max_per_target:
                break
            c, d = cd
            target_opts = target_cd_index[cd]
            idx = rng.randint(0, len(target_opts))
            a_new, b_new, e_new = target_opts[idx]
            u = rng.randint(0, N)
            src = make_src_tokens(a_new, b_new, c, d, u, token_to_id)
            inputs.append(src)

        if not inputs:
            print(f"  {target_op1}: no shared (c,d) pairs found")
            results['swap_ab'][target_op1] = {
                'op1_flipped_pct': 0, 'op2_preserved_pct': 0, 'n': 0,
            }
            continue

        op1_correct = 0
        op2_preserved = 0
        total = len(inputs)

        for i in range(0, total, batch_size):
            batch = inputs[i:i+batch_size]
            preds = predict_chain_batch(model, batch, token_to_id, id_to_token, device)
            for pred_op1, pred_op2 in preds:
                if pred_op1 == target_op1:
                    op1_correct += 1
                if pred_op2 == op2_base:
                    op2_preserved += 1

        results['swap_ab'][target_op1] = {
            'op1_flipped_pct': round(op1_correct / total * 100, 1),
            'op2_preserved_pct': round(op2_preserved / total * 100, 1),
            'n': total,
        }
        print(f"  {target_op1} ({OP_NAMES.get(target_op1, target_op1):>5s}): "
              f"op1→target {op1_correct/total*100:5.1f}%, "
              f"op2 kept {op2_preserved/total*100:5.1f}%  (n={total})")

    # Summary
    cd_flip = [results['swap_cd'][op]['op2_flipped_pct'] for op in OP_LIST if results['swap_cd'][op]['n'] > 0]
    cd_pres = [results['swap_cd'][op]['op1_preserved_pct'] for op in OP_LIST if results['swap_cd'][op]['n'] > 0]
    ab_flip = [results['swap_ab'][op]['op1_flipped_pct'] for op in OP_LIST if results['swap_ab'][op]['n'] > 0]
    ab_pres = [results['swap_ab'][op]['op2_preserved_pct'] for op in OP_LIST if results['swap_ab'][op]['n'] > 0]

    print(f"\nSummary:")
    print(f"  Swap (c,d): op2 flips {min(cd_flip):.0f}--{max(cd_flip):.0f}%, "
          f"op1 preserved {min(cd_pres):.0f}--{max(cd_pres):.0f}%")
    print(f"  Swap (a,b): op1 flips {min(ab_flip):.0f}--{max(ab_flip):.0f}%, "
          f"op2 preserved {min(ab_pres):.0f}--{max(ab_pres):.0f}%")

    return results


def find_example_substitutions(holdout):
    """Find concrete example values for the schematic panel."""
    op1_base, op2_base = holdout[0], holdout[1]
    op1_fn, op2_fn = OPERATORS[op1_base], OPERATORS[op2_base]
    target = '&'
    target_fn = OPERATORS[target]

    # Use the specific values from the original figure if holdout is ^|
    if holdout == '^|':
        a, b, c, d, u = 53, 25, 28, 60, 24
        e = op1_fn(a, b)  # 53 ^ 25 = 44
        f_val = op2_fn(e, u)  # 44 | 24 = 60

        # Swap c,d: AND as target op2
        c_swap = 11
        d_swap = target_fn(e, c_swap)  # 44 & 11 = 8

        # Swap a,b: AND as target op1, keep c,d
        a_swap, b_swap = 36, 37
        e_swap = target_fn(a_swap, b_swap)  # 36 & 37 = 36
        # verify: op2_fn(e_swap, c) should == d → 36 | 28 = 60 ✓

        return {
            'a': a, 'b': b, 'c': c, 'd': d, 'u': u, 'e': e, 'f': f_val,
            'target': target,
            'c_swap': c_swap, 'd_swap': d_swap,
            'a_swap': a_swap, 'b_swap': b_swap, 'e_swap': e_swap,
            'f_swap_cd': target_fn(e, u),
            'f_swap_ab': op2_fn(e_swap, u),
        }
    return None


def plot_substitution(results, output_path):
    """Generate the causal substitution figure matching the original two-panel layout.

    Panel (a): Schematic showing original, swap-c,d, and swap-a,b examples.
    Panel (b): Grouped bar chart with 4 bars per target operator.
    """
    holdout = results['holdout']
    op1_base, op2_base = holdout[0], holdout[1]
    ops = OP_LIST

    ex = find_example_substitutions(holdout)

    # Shared colors for both panels
    coral = '#e87070'
    coral_light = '#f0a8a8'
    teal = '#50b0a0'
    teal_light = '#98ddd0'

    fig = plt.figure(figsize=(10.5, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.5], hspace=0.08)

    # ---- Panel (a): Schematic ----
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 10.8)
    ax_a.set_ylim(0.8, 4.5)
    ax_a.axis('off')

    if ex:
        target = ex['target']
        a, b, c, d, u = ex['a'], ex['b'], ex['c'], ex['d'], ex['u']
        e, f_val = ex['e'], ex['f']

        ax_a.text(0.05, 4.35, '(a)  Causal substitution test',
                  fontsize=14, fontweight='bold', va='top')

        # Column headers — between title and Original row
        ax_a.text(2.6, 3.85, 'Input', fontsize=11, fontstyle='italic',
                  color='grey', ha='center', va='center')
        ax_a.text(6.8, 3.85, f'Model output  ({holdout} never seen in training)',
                  fontsize=11, fontstyle='italic', color='grey', ha='center', va='center')

        bw, bh = 0.48, 0.52
        x0 = 1.55
        y_rows = [3.35, 2.55, 1.75]

        def draw_box(cx, cy, val, fc='#e8e8e8'):
            rect = matplotlib.patches.FancyBboxPatch((cx - bw/2, cy - bh/2), bw, bh,
                                       boxstyle='round,pad=0.02,rounding_size=0.06',
                                       facecolor=fc, edgecolor='#aaaaaa', linewidth=0.8,
                                       clip_on=False)
            ax_a.add_patch(rect)
            ax_a.text(cx, cy, str(val), ha='center', va='center',
                      fontsize=11, fontweight='bold', fontfamily='monospace')

        def draw_deriv(x_start, y, parts):
            """Draw derivation tokens. parts = list of (text, color, bold, highlight)."""
            x = x_start
            for item in parts:
                text, color, bold = item[0], item[1], item[2]
                highlight = item[3] if len(item) > 3 else None
                if highlight:
                    # Draw yellow highlight box behind the operator
                    tw = len(text.strip()) * 0.17 + 0.12
                    rect = plt.Rectangle((x + 0.02, y - 0.18), tw, 0.36,
                                          facecolor=highlight, edgecolor='none',
                                          clip_on=False, zorder=1)
                    ax_a.add_patch(rect)
                ax_a.text(x, y, text, ha='left', va='center', fontsize=11,
                          fontfamily='monospace', color=color,
                          fontweight='bold' if bold else 'normal', zorder=2)
                x += len(text) * 0.16

        # --- Row 1: Original --- (a,b = teal, c,d = coral to match swap colours)
        ax_a.text(0.1, y_rows[0], 'Original', fontsize=12, fontweight='bold', va='center')
        cols_orig = [teal_light, teal_light, coral_light, coral_light, '#e0e0e0']
        for i, (v, fc) in enumerate(zip([a, b, c, d, u], cols_orig)):
            draw_box(x0 + i * 0.52, y_rows[0], v, fc)
        ax_a.text(x0 + 5 * 0.52 + 0.1, y_rows[0], '→', fontsize=13, va='center')
        deriv_x = x0 + 5 * 0.52 + 0.45
        draw_deriv(deriv_x, y_rows[0], [
            (str(a), 'black', False), (f' {op1_base} ', teal, True),
            (str(b), 'black', False), (' = ', 'black', False),
            (str(e), 'black', False), ('  ;  ', '#999', False),
            (str(e), 'black', False), (f' {op2_base} ', coral, True),
            (str(u), 'black', False), (' = ', 'black', False),
            (str(f_val), 'black', False),
        ])

        # --- Row 2: Swap c,d --- (coral to match bars)
        ax_a.text(0.1, y_rows[1], 'Swap c, d', fontsize=11, fontweight='bold',
                  va='center', color=coral)
        cols_cd = ['#e8e8e8', '#e8e8e8', coral_light, coral_light, '#e0e0e0']
        for i, (v, fc) in enumerate(zip([a, b, ex['c_swap'], ex['d_swap'], u], cols_cd)):
            draw_box(x0 + i * 0.52, y_rows[1], v, fc)
        ax_a.text(x0 + 5 * 0.52 + 0.1, y_rows[1], '→', fontsize=13, va='center')
        draw_deriv(deriv_x, y_rows[1], [
            (str(a), 'black', False), (f' {op1_base} ', teal, True),
            (str(b), 'black', False), (' = ', 'black', False),
            (str(e), 'black', False), ('  ;  ', '#999', False),
            (str(e), 'black', False), (f' {target} ', coral, True, '#fff176'),
            (str(u), 'black', False), (' = ', 'black', False),
            (str(ex['f_swap_cd']), 'black', False),
        ])
        ax_a.text(10.6, y_rows[1] + 0.12, f'op\u2082 flips to {target}',
                  fontsize=8.5, color=coral, va='center', ha='right')
        ax_a.text(10.6, y_rows[1] - 0.17, 'op\u2081 unchanged',
                  fontsize=8.5, color='#888888', va='center', ha='right')

        # --- Row 3: Swap a,b --- (teal to match bars)
        ax_a.text(0.1, y_rows[2], 'Swap a, b', fontsize=11, fontweight='bold',
                  va='center', color=teal)
        cols_ab = [teal_light, teal_light, '#e8e8e8', '#e8e8e8', '#e0e0e0']
        for i, (v, fc) in enumerate(zip([ex['a_swap'], ex['b_swap'], c, d, u], cols_ab)):
            draw_box(x0 + i * 0.52, y_rows[2], v, fc)
        ax_a.text(x0 + 5 * 0.52 + 0.1, y_rows[2], '→', fontsize=13, va='center')
        draw_deriv(deriv_x, y_rows[2], [
            (str(ex['a_swap']), 'black', False), (f' {target} ', teal, True, '#fff176'),
            (str(ex['b_swap']), 'black', False), (' = ', 'black', False),
            (str(ex['e_swap']), 'black', False), ('  ;  ', '#999', False),
            (str(ex['e_swap']), 'black', False), (f' {op2_base} ', coral, True),
            (str(u), 'black', False), (' = ', 'black', False),
            (str(ex['f_swap_ab']), 'black', False),
        ])
        ax_a.text(10.6, y_rows[2] + 0.12, f'op\u2081 flips to {target}',
                  fontsize=8.5, color=teal, va='center', ha='right')
        ax_a.text(10.6, y_rows[2] - 0.17, 'op\u2082 unchanged',
                  fontsize=8.5, color='#888888', va='center', ha='right')

    # ---- Panel (b): Grouped bar chart ----
    ax_b = fig.add_subplot(gs[1])

    n_ex = results['swap_cd'][ops[0]]['n']
    ax_b.text(0.0, 1.06, f'(b)  Systematic: {n_ex} base {holdout} examples \u00d7 7 target operators',
              fontsize=14, fontweight='bold', transform=ax_b.transAxes)

    x = np.arange(len(ops))
    w = 0.2

    cd_flip = [results['swap_cd'][op]['op2_flipped_pct'] for op in ops]
    cd_pres = [results['swap_cd'][op]['op1_preserved_pct'] for op in ops]
    ab_flip = [results['swap_ab'][op]['op1_flipped_pct'] for op in ops]
    ab_pres = [results['swap_ab'][op]['op2_preserved_pct'] for op in ops]

    ax_b.bar(x - 1.5*w, cd_flip, w, label='Swap c,d: target op\u2082 correct',
             color=coral, edgecolor='white', linewidth=0.5)
    ax_b.bar(x - 0.5*w, cd_pres, w, label='Swap c,d: op\u2081 preserved',
             color=coral_light, edgecolor=coral, linewidth=0.5, hatch='///')
    ax_b.bar(x + 0.5*w, ab_flip, w, label='Swap a,b: target op\u2081 correct',
             color=teal, edgecolor='white', linewidth=0.5)
    ax_b.bar(x + 1.5*w, ab_pres, w, label='Swap a,b: op\u2082 preserved',
             color=teal_light, edgecolor=teal, linewidth=0.5, hatch='///')

    labels = [f'{op} ({OP_NAMES.get(op, op).upper()})' for op in ops]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=9)
    ax_b.set_xlabel('Target operator', fontsize=10)
    ax_b.set_ylabel('Accuracy (%)', fontsize=10)
    ax_b.set_ylim(0, 108)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.legend(fontsize=7.5, loc='lower left', ncol=2,
                framealpha=0.9, borderpad=0.8)
    ax_b.grid(axis='y', alpha=0.2, linewidth=0.5)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"Saved figure: {output_path}")
    # Also save PNG version
    png_path = output_path.replace('.pdf', '.png')
    if png_path != output_path:
        fig.savefig(png_path, dpi=200, bbox_inches='tight')
        print(f"Saved figure: {png_path}")
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Causal substitution test")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--holdout", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_per_target", type=int, default=200)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else \
             torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Device: {device}")

    model, vocab, token_to_id, id_to_token = load_model(args.model_dir, device)

    results = run_substitution_test(
        model, args.holdout, token_to_id, id_to_token, device,
        max_per_target=args.max_per_target, seed=args.seed,
    )

    # Save raw results
    out_json = os.path.join(args.model_dir, "causal_substitution.json")
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results: {out_json}")

    # Generate figure
    fig_path = args.output or "figures/causal_substitution.pdf"
    plot_substitution(results, fig_path)
