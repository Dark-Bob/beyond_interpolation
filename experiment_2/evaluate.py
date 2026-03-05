"""
Detailed evaluation for the balanced symbolic operator benchmark.

Computes:
- Per-chain accuracy
- Per-component accuracy (a, b, e, f, op1, op2)
- Arithmetic consistency (is pred_e == pred_a op pred_op1 pred_b?)
- Cross-holdout summary statistics
"""

import os
import json
import argparse

import torch
from torch.utils.data import DataLoader

from config import (
    OPERATORS, OP_LIST, ALL_CHAINS, DEFAULT_HOLDOUTS,
    DEFAULT_EMBEDDING_DIM, DEFAULT_NUM_HEADS, DEFAULT_NUM_LAYERS,
    DEFAULT_FEEDFORWARD_DIM, DEFAULT_DROPOUT,
)
from data import (
    build_vocab, generate_test_dataset, OperatorDataset, collate_fn,
    get_op_token_id,
)
from model import SimpleTransformer
from train import extract_full_derivation


def detailed_evaluate(model, test_data, token_to_id, id_to_token, device,
                      use_opaque=False, holdout_chain=None):
    """Run detailed evaluation with component-level accuracy."""
    if use_opaque:
        from config import OPAQUE_MAP, OPAQUE_REVERSE
        op_tokens = list(OPAQUE_MAP.values())
    else:
        op_tokens = OP_LIST

    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']

    dataset = OperatorDataset(test_data, token_to_id, use_opaque=use_opaque)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

    model.eval()
    results_by_chain = {chain: {
        'total': 0, 'chain_correct': 0,
        'op1_correct': 0, 'op2_correct': 0,
        'e_correct': 0, 'f_correct': 0,
        'e_consistent': 0, 'f_consistent': 0,
    } for chain in ALL_CHAINS}

    example_idx = 0
    for batch in loader:
        src = batch['src'].to(device)
        generated = model.generate(src, sos_id, eos_id, max_len=25)

        for i, true_chain in enumerate(batch['chain']):
            ex = test_data[example_idx]
            example_idx += 1

            deriv = extract_full_derivation(generated[i], id_to_token)
            r = results_by_chain[true_chain]
            r['total'] += 1

            # Map opaque back to familiar for comparison
            pred_op1 = deriv.get('final_op1')
            pred_op2 = deriv.get('final_op2')
            if use_opaque and pred_op1:
                pred_op1 = OPAQUE_REVERSE.get(pred_op1, pred_op1)
            if use_opaque and pred_op2:
                pred_op2 = OPAQUE_REVERSE.get(pred_op2, pred_op2)

            # Chain accuracy
            if pred_op1 and pred_op2 and (pred_op1 + pred_op2) == true_chain:
                r['chain_correct'] += 1

            # Component accuracy
            if pred_op1 == ex['op1']:
                r['op1_correct'] += 1
            if pred_op2 == ex['op2']:
                r['op2_correct'] += 1

            pred_e = deriv.get('pred_e')
            pred_f = deriv.get('pred_f')
            if pred_e == ex['e']:
                r['e_correct'] += 1
            if pred_f == ex['f']:
                r['f_correct'] += 1

            # Arithmetic consistency: does pred_e == pred_a op1_pred pred_b?
            inner_op1 = deriv.get('pred_op1')
            if use_opaque and inner_op1:
                inner_op1 = OPAQUE_REVERSE.get(inner_op1, inner_op1)
            if (inner_op1 in OPERATORS and
                deriv.get('pred_a') is not None and
                deriv.get('pred_b') is not None and
                pred_e is not None):
                expected_e = OPERATORS[inner_op1](deriv['pred_a'], deriv['pred_b'])
                if expected_e == pred_e:
                    r['e_consistent'] += 1

            inner_op2 = deriv.get('pred_op2')
            if use_opaque and inner_op2:
                inner_op2 = OPAQUE_REVERSE.get(inner_op2, inner_op2)
            if (inner_op2 in OPERATORS and
                deriv.get('pred_e2') is not None and
                deriv.get('pred_u') is not None and
                pred_f is not None):
                expected_f = OPERATORS[inner_op2](deriv['pred_e2'], deriv['pred_u'])
                if expected_f == pred_f:
                    r['f_consistent'] += 1

    # Compute rates
    summary = {}
    for chain, r in results_by_chain.items():
        t = r['total']
        if t == 0:
            continue
        summary[chain] = {
            'total': t,
            'chain_accuracy': r['chain_correct'] / t,
            'op1_accuracy': r['op1_correct'] / t,
            'op2_accuracy': r['op2_correct'] / t,
            'e_accuracy': r['e_correct'] / t,
            'f_accuracy': r['f_correct'] / t,
            'e_consistency': r['e_consistent'] / t,
            'f_consistency': r['f_consistent'] / t,
        }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--holdout", type=str, required=True)
    parser.add_argument("--num_test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opaque", action="store_true")
    args = parser.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else \
             torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    vocab, token_to_id, id_to_token = build_vocab(use_opaque=args.opaque)

    # Load model
    model = SimpleTransformer(
        vocab_size=len(vocab),
        pad_id=token_to_id['<pad>'],
    ).to(device)
    model_path = os.path.join(args.model_dir, "best_model.pt")
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))

    # Generate test data
    test_data = generate_test_dataset(args.num_test, ALL_CHAINS, seed=args.seed + 50000)

    summary = detailed_evaluate(model, test_data, token_to_id, id_to_token, device,
                                use_opaque=args.opaque, holdout_chain=args.holdout)

    # Print
    holdout_stats = summary.get(args.holdout, {})
    print(f"\nHoldout chain: {args.holdout}")
    print(f"  Chain accuracy: {holdout_stats.get('chain_accuracy', 0):.1%}")
    print(f"  Op1 accuracy:   {holdout_stats.get('op1_accuracy', 0):.1%}")
    print(f"  Op2 accuracy:   {holdout_stats.get('op2_accuracy', 0):.1%}")
    print(f"  e accuracy:     {holdout_stats.get('e_accuracy', 0):.1%}")
    print(f"  f accuracy:     {holdout_stats.get('f_accuracy', 0):.1%}")
    print(f"  e consistency:  {holdout_stats.get('e_consistency', 0):.1%}")
    print(f"  f consistency:  {holdout_stats.get('f_consistency', 0):.1%}")

    # Save
    out_path = os.path.join(args.model_dir, "detailed_eval.json")
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
