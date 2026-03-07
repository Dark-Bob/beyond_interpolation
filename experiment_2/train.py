"""
Training script for the balanced symbolic operator benchmark.

Supports:
- Single holdout or multiple holdouts
- Full derivation or label-only targets
- Familiar or opaque symbols
- Multiple seeds
"""

import os
import json
import argparse
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    OP_LIST, OP_NAMES, ALL_CHAINS, OPERATORS,
    DEFAULT_HOLDOUTS, DEFAULT_SEEDS,
    DEFAULT_EMBEDDING_DIM, DEFAULT_NUM_HEADS, DEFAULT_NUM_LAYERS,
    DEFAULT_FEEDFORWARD_DIM, DEFAULT_DROPOUT,
    DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LR,
    DEFAULT_NUM_TRAIN_PER_CHAIN, DEFAULT_NUM_TEST_PER_CHAIN,
    NUM_OPS, safe_chain_name,
)
from data import (
    build_vocab, generate_balanced_dataset, generate_test_dataset,
    OperatorDataset, collate_fn, print_dataset_stats, find_valid_chains,
    get_op_token_id,
)
from model import SimpleTransformer


def extract_chain(token_ids, id_to_token, op_list):
    """Extract predicted chain (op1, op2) from generated token sequence."""
    tokens = [id_to_token.get(t.item() if hasattr(t, 'item') else t, '') for t in token_ids]
    # The chain is the last two operator tokens before <eos>
    ops_in_seq = [t for t in tokens if t in op_list]
    if len(ops_in_seq) >= 2:
        return ops_in_seq[-2] + ops_in_seq[-1]
    return None


def extract_full_derivation(token_ids, id_to_token):
    """Extract all components from generated derivation for detailed analysis."""
    tokens = [id_to_token.get(t.item() if hasattr(t, 'item') else t, '') for t in token_ids]
    result = {'raw_tokens': tokens}

    # Try to parse: <sos> a op1 b = e ; e op2 u = f ; op1 op2 <eos>
    try:
        # Find semicolons
        seps = [i for i, t in enumerate(tokens) if t == ';']
        if len(seps) >= 2:
            # First segment: a op1 b = e
            seg1 = tokens[1:seps[0]]
            if len(seg1) == 5 and seg1[3] == '=':
                result['pred_a'] = int(seg1[0]) if seg1[0].isdigit() else None
                result['pred_op1'] = seg1[1]
                result['pred_b'] = int(seg1[2]) if seg1[2].isdigit() else None
                result['pred_e'] = int(seg1[4]) if seg1[4].isdigit() else None

            # Second segment: e op2 u = f
            seg2 = tokens[seps[0]+1:seps[1]]
            if len(seg2) == 5 and seg2[3] == '=':
                result['pred_e2'] = int(seg2[0]) if seg2[0].isdigit() else None
                result['pred_op2'] = seg2[1]
                result['pred_u'] = int(seg2[2]) if seg2[2].isdigit() else None
                result['pred_f'] = int(seg2[4]) if seg2[4].isdigit() else None

            # Final operators
            final = tokens[seps[1]+1:]
            final_ops = [t for t in final if t in OP_LIST or t in 'PQSTUVW']
            if len(final_ops) >= 2:
                result['final_op1'] = final_ops[0]
                result['final_op2'] = final_ops[1]
    except (ValueError, IndexError):
        pass

    return result


def _normalize_chain(pred_chain, use_opaque):
    """Convert predicted chain to familiar symbols for comparison."""
    if pred_chain is None:
        return None
    if use_opaque:
        from config import OPAQUE_REVERSE
        c1 = OPAQUE_REVERSE.get(pred_chain[0], pred_chain[0])
        c2 = OPAQUE_REVERSE.get(pred_chain[1], pred_chain[1])
        return c1 + c2
    return pred_chain


@torch.no_grad()
def evaluate(model, dataloader, device, id_to_token, op_tokens, sos_id, eos_id,
             use_opaque=False):
    """Evaluate model using autoregressive generation.

    Returns per-chain accuracy dict with chains in familiar symbols.
    """
    model.eval()
    results = {chain: {'correct': 0, 'total': 0} for chain in ALL_CHAINS}
    for batch in dataloader:
        src = batch['src'].to(device)
        generated = model.generate(src, sos_id, eos_id, max_len=25)
        for i, true_chain in enumerate(batch['chain']):
            results[true_chain]['total'] += 1
            pred_chain = extract_chain(generated[i], id_to_token, op_tokens)
            pred_chain = _normalize_chain(pred_chain, use_opaque)
            if pred_chain == true_chain:
                results[true_chain]['correct'] += 1
    return {
        chain: data['correct'] / data['total'] if data['total'] > 0 else 0.0
        for chain, data in results.items()
    }


def train_single(args, holdout_chain, seed, use_opaque=False, label_only=False):
    """Train a single model configuration and return results."""
    # Setup
    torch.manual_seed(seed)
    random.seed(seed)

    if hasattr(args, 'device') and args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("mps") if torch.backends.mps.is_available() else \
                 torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Build vocab
    vocab, token_to_id, id_to_token = build_vocab(use_opaque=use_opaque)
    pad_id = token_to_id['<pad>']
    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']

    # Determine which operator tokens to look for during evaluation
    if use_opaque:
        from config import OPAQUE_MAP
        op_tokens = list(OPAQUE_MAP.values())
    else:
        op_tokens = OP_LIST

    # Suffix for output dir
    mode = "label_only" if label_only else "full"
    sym = "opaque" if use_opaque else "familiar"
    output_dir = os.path.join(
        args.output_dir,
        f"holdout_{safe_chain_name(holdout_chain)}_seed_{seed}_{mode}_{sym}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Generate data
    total_train = args.num_train_per_chain * (NUM_OPS * NUM_OPS - 1)
    print(f"\n{'='*60}")
    print(f"Training: holdout={holdout_chain}, seed={seed}, mode={mode}, symbols={sym}")
    print(f"{'='*60}")

    print("Generating balanced training data...")
    train_data, chain_counts = generate_balanced_dataset(
        total_train, holdout_chain, seed=seed)
    print_dataset_stats(train_data, holdout_chain, chain_counts)

    # Eval set: holdout chain (200 examples) + sample of 6 training chains (50 each)
    # This keeps eval fast while giving accurate holdout measurement
    eval_per_chain = min(200, args.num_test_per_chain)
    training_chains = [c for c in ALL_CHAINS if c != holdout_chain]
    eval_training_chains = training_chains[:6]
    print(f"\nGenerating eval data ({eval_per_chain} holdout + {len(eval_training_chains)*50} seen samples)...")
    eval_data = generate_test_dataset(eval_per_chain, [holdout_chain], seed=seed + 50000)
    eval_data += generate_test_dataset(50, training_chains[:6], seed=seed + 51000)
    print(f"  Eval examples: {len(eval_data)}")

    # Full test set for final evaluation only
    print(f"Generating full test data ({args.num_test_per_chain}/chain for final eval)...")
    test_data = generate_test_dataset(
        args.num_test_per_chain, ALL_CHAINS, seed=seed + 60000)
    print(f"  Test examples: {len(test_data)}")

    # Create datasets
    train_dataset = OperatorDataset(train_data, token_to_id, use_opaque=use_opaque, label_only=label_only)
    eval_dataset = OperatorDataset(eval_data, token_to_id, use_opaque=use_opaque, label_only=label_only)
    test_dataset = OperatorDataset(test_data, token_to_id, use_opaque=use_opaque, label_only=label_only)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    # Model
    model = SimpleTransformer(
        vocab_size=len(vocab),
        pad_id=pad_id,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        feedforward_dim=args.feedforward_dim,
        dropout=DEFAULT_DROPOUT,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Training loop
    best_holdout = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            optimizer.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches

        if epoch % 10 == 0 or epoch == args.epochs:
            accs = evaluate(model, eval_loader, device, id_to_token, op_tokens, sos_id, eos_id,
                           use_opaque=use_opaque)
            seen_acc = sum(accs[c] for c in eval_training_chains) / len(eval_training_chains)
            holdout_acc = accs[holdout_chain]

            history.append({
                'epoch': epoch,
                'loss': avg_loss,
                'seen_accuracy': seen_acc,
                'holdout_accuracy': holdout_acc,
            })

            print(f"  Epoch {epoch}: loss={avg_loss:.4f}, seen={seen_acc:.1%}, holdout={holdout_acc:.1%}", flush=True)

            if holdout_acc > best_holdout:
                best_holdout = holdout_acc
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
                print(f"    [NEW BEST: {holdout_acc:.1%}]")

    # Save final model
    torch.save(model.state_dict(), os.path.join(output_dir, "final_model.pt"))

    # Final evaluation with best model on FULL test set (autoregressive for accuracy)
    print(f"\n  Running final evaluation on full test set ({len(test_data)} examples)...", flush=True)
    if best_holdout > 0:
        model.load_state_dict(torch.load(os.path.join(output_dir, "best_model.pt"), weights_only=True))
    final_accs = evaluate(model, test_loader, device, id_to_token, op_tokens, sos_id, eos_id,
                          use_opaque=use_opaque)

    # Save results
    results = {
        'holdout_chain': holdout_chain,
        'seed': seed,
        'mode': mode,
        'symbols': sym,
        'best_holdout_accuracy': best_holdout,
        'final_holdout_accuracy': final_accs[holdout_chain],
        'final_accuracies': final_accs,
        'history': history,
        'args': {k: v for k, v in vars(args).items()},
        'vocab_size': len(vocab),
        'num_params': sum(p.numel() for p in model.parameters()),
        'train_examples': len(train_data),
        'test_examples': len(test_data),
        'eval_per_chain': eval_per_chain,
        'chain_counts': chain_counts,
    }

    with open(os.path.join(output_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Final holdout: {final_accs[holdout_chain]:.1%} (best during training: {best_holdout:.1%})")
    return results


def main():
    parser = argparse.ArgumentParser(description="Balanced Symbolic Operator Benchmark")
    parser.add_argument("--num_train_per_chain", type=int, default=DEFAULT_NUM_TRAIN_PER_CHAIN)
    parser.add_argument("--num_test_per_chain", type=int, default=DEFAULT_NUM_TEST_PER_CHAIN)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--embedding_dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--num_layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--num_heads", type=int, default=DEFAULT_NUM_HEADS)
    parser.add_argument("--feedforward_dim", type=int, default=DEFAULT_FEEDFORWARD_DIM)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--holdout", type=str, default=None,
                        help="Single holdout chain (e.g. '^|'). If not set, runs all 4 default holdouts.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Single seed. If not set, runs all default seeds.")
    parser.add_argument("--opaque", action="store_true", help="Use opaque symbol remapping")
    parser.add_argument("--label_only", action="store_true", help="Label-only target (op1 op2 only)")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cpu, mps, cuda). Default: auto-detect.")
    args = parser.parse_args()

    holdouts = [args.holdout] if args.holdout else DEFAULT_HOLDOUTS
    seeds = [args.seed] if args.seed else DEFAULT_SEEDS

    all_results = []
    for holdout in holdouts:
        for seed in seeds:
            result = train_single(args, holdout, seed,
                                  use_opaque=args.opaque,
                                  label_only=args.label_only)
            all_results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for holdout in holdouts:
        holdout_results = [r for r in all_results if r['holdout_chain'] == holdout]
        accs = [r['best_holdout_accuracy'] for r in holdout_results]
        if accs:
            mean_acc = sum(accs) / len(accs)
            min_acc = min(accs)
            max_acc = max(accs)
            print(f"  {holdout}: mean={mean_acc:.1%}, min={min_acc:.1%}, max={max_acc:.1%} (n={len(accs)})")



if __name__ == "__main__":
    main()
