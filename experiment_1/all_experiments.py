"""Run all experiments.

Usage:
    python all_experiments.py              # Run pending experiments
    python all_experiments.py --dry-run    # Show what would run without running
    python all_experiments.py --rerun      # Ignore existing results and rerun all
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parallel_experiment_runner import runner
from experiments import rule30_soft
from experiments import rule30_hard
from experiments import rule30_knn
from experiments import rule30_pattern4_extended
from experiments import rule150_soft
from experiments import rule150_soft_extended
from experiments import rule106_soft
from experiments import radius2_rule_d_k8_soft
from experiments import radius2_rule_d_k8_hard
from experiments import radius2_rule_d_k16_soft
from experiments import radius2_rule_d_k27_soft
from experiments import baseline_rule150_interpolation
from experiments import baseline_rule_d_interpolation
from experiments import mechanistic_signature_pattern13
from experiments import never_seen_vs_indirect
from experiments import rule150_circuit_analysis
from experiments import rule30_circuit_analysis
from experiments import radius2_k_sweep_soft
from experiments import radius2_rule_g_k8_soft
from experiments import radius2_rule_g_k_sweep_soft
from experiments import baseline_no_unroll
from experiments import baseline_leaky_mask
from experiments import baseline_mlp
from experiments import baseline_temporal_interpolation
from experiments import constraint_solver_identifiability


ALL_EXPERIMENTS = [
    # Main training experiments
    rule30_soft,
    rule30_hard,
    rule30_knn,
    rule30_pattern4_extended,
    rule150_soft,
    rule150_soft_extended,
    rule106_soft,
    radius2_rule_d_k8_soft,
    radius2_rule_d_k8_hard,
    radius2_rule_d_k16_soft,
    radius2_rule_d_k27_soft,
    radius2_k_sweep_soft,  # K-sweep: characterize performance cliff across k values
    # Rule G (decomposable structure, higher-k success)
    radius2_rule_g_k8_soft,  # Baseline k=8 for Rule G (direct comparison with Rule D)
    radius2_rule_g_k_sweep_soft,  # K-sweep: Rule G succeeds at much higher k than Rule D
    # Ablation baselines (isolating constraint propagation mechanism)
    baseline_no_unroll,  # num_steps=1: proves multi-step unrolling is necessary
    baseline_leaky_mask,  # mask only t+1: proves no-leak masking at all steps is essential
    baseline_mlp,  # MLP instead of transformer: isolates whether attention matters
    # Baseline interpolation experiments (depend on trained models)
    baseline_rule150_interpolation,
    baseline_rule_d_interpolation,  # Rule D interpolation baselines (complements Rule 150)
    baseline_temporal_interpolation,  # Temporal baseline: same input/supervision as transformer
    constraint_solver_identifiability,  # Identifiability proof: constraints uniquely determine hidden outputs
    # Mechanistic signature experiments (learning vs hallucination)
    mechanistic_signature_pattern13,
    never_seen_vs_indirect,
    # Mechanistic interpretability (circuit analysis on successful models)
    rule150_circuit_analysis,  # Comprehensive circuit isolation for Rule 150
    rule30_circuit_analysis,  # Comprehensive circuit isolation for Rule 30
]


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    dry_run = '--dry-run' in sys.argv

    mode_str = ""
    if rerun:
        mode_str = " (rerun mode)"
    elif dry_run:
        mode_str = " (dry-run mode)"

    print("Registering experiments..." + mode_str)
    for experiment in ALL_EXPERIMENTS:
        experiment.register(runner, rerun=rerun)

    if not runner.runs:
        print("\nAll experiments complete. Use --rerun to re-run.")
    else:
        print(f"\nExperiments: {len(runner.experiment_groups)}, Total runs: {len(runner.runs)}")
        for group in runner.experiment_groups:
            name = group['name']
            start, end = group['run_indices']
            run_names = [runner.runs[i].get('name', f'run_{i}') for i in range(start, end)]
            print(f"  {name}: {end - start} runs")
            if dry_run:
                for run_name in run_names:
                    print(f"    - {run_name}")

        if dry_run:
            print("\nDry run - not executing. Remove --dry-run to run.")
        else:
            print()
            runner.run()
