"""
Tests for experiment execution.

Tests minimal experiment runs and parameterized registration.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parallel_experiment_runner import ExperimentRunner, _run_single_experiment
from helpers import ExperimentDataReport, create_after_hook
from data import rule30


class TestExperimentConfig:
    """Test experiment configuration structures."""

    def test_minimal_run_config(self):
        """Minimal config should have required fields."""
        config = {
            'name': 'test_run',
            'rule_function': rule30,
            'radius': 1,
            'hidden_patterns': [0],
            'seed': 42,
        }

        runner = ExperimentRunner()
        runner.add_experiment(name='test', runs=[config])

        assert len(runner.runs) == 1
        run = runner.runs[0]
        assert run['name'] == 'test_run'
        assert run['rule_function'] is rule30
        assert run['radius'] == 1
        assert run['hidden_patterns'] == [0]
        assert run['seed'] == 42

    def test_defaults_applied(self):
        """Default values should be applied to config."""
        config = {
            'name': 'test_run',
            'rule_function': rule30,
            'radius': 1,
            'hidden_patterns': [0],
            'seed': 42,
        }

        runner = ExperimentRunner()
        runner.add_experiment(name='test', runs=[config])

        run = runner.runs[0]
        assert 'num_epochs' in run
        assert 'num_steps' in run
        assert 'width' in run
        assert 'batch_size' in run
        assert 'unroll_mode' in run


def build_test_experiment_runs(
    rule_function=rule30,
    radius=1,
    hidden_patterns=None,
    seeds=None,
    num_epochs=1,
    num_steps=2,
    width=21,
):
    """
    Build run configurations for testing.

    Args:
        rule_function: CA rule function
        radius: Neighborhood radius
        hidden_patterns: Patterns to hide (default: [0])
        seeds: List of seeds (default: [42])
        num_epochs: Training epochs (default: 1 for fast tests)
        num_steps: Unroll steps (default: 2 for fast tests)
        width: Grid width (default: 21 for fast tests)

    Returns:
        List of run configurations
    """
    if hidden_patterns is None:
        hidden_patterns = [0]
    if seeds is None:
        seeds = [42]

    runs = []
    for seed in seeds:
        pattern_str = '_'.join(map(str, hidden_patterns))
        runs.append({
            'name': f'test_{rule_function.__name__}_p{pattern_str}_s{seed}',
            'rule_function': rule_function,
            'radius': radius,
            'hidden_patterns': hidden_patterns,
            'seed': seed,
            'num_epochs': num_epochs,
            'num_steps': num_steps,
            'width': width,
        })
    return runs


def register_test_experiment(
    runner: ExperimentRunner,
    name: str,
    rule_function=rule30,
    radius=1,
    hidden_patterns=None,
    seeds=None,
    num_epochs=1,
    num_steps=2,
    width=21,
    with_hooks=False,
    output_dir=None,
):
    """
    Register a test experiment with parameterized configuration.

    Args:
        runner: ExperimentRunner instance
        name: Experiment name
        rule_function: CA rule function
        radius: Neighborhood radius
        hidden_patterns: Patterns to hide
        seeds: List of seeds
        num_epochs: Training epochs
        num_steps: Unroll steps
        width: Grid width
        with_hooks: Whether to add once/after hooks
        output_dir: Output directory for results

    Returns:
        The runner (for chaining)
    """
    if hidden_patterns is None:
        hidden_patterns = [0]
    if seeds is None:
        seeds = [42]
    if output_dir is None:
        output_dir = f'/tmp/test_experiments/{name}'

    runs = build_test_experiment_runs(
        rule_function=rule_function,
        radius=radius,
        hidden_patterns=hidden_patterns,
        seeds=seeds,
        num_epochs=num_epochs,
        num_steps=num_steps,
        width=width,
    )

    once_hook = None
    after_hook = None

    if with_hooks:
        def once_hook():
            return ExperimentDataReport(
                rule_function=rule_function,
                radius=radius,
                hidden_patterns=hidden_patterns,
                num_steps=num_steps,
                width=width,
            )

        after_hook = create_after_hook(name, output_dir)

    runner.add_experiment(
        name=name,
        runs=runs,
        once_per_experiment=once_hook,
        after_last_run=after_hook,
    )

    return runner


class TestSingleRun:
    """Test single minimal experiment run."""

    def test_single_run_executes(self, tmp_path):
        """Single run with minimal config should execute."""
        runner = ExperimentRunner()
        register_test_experiment(
            runner,
            name='single_run_test',
            hidden_patterns=[0],
            seeds=[42],
            num_epochs=1,
            num_steps=2,
            width=21,
        )

        assert len(runner.runs) == 1

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
        )

        assert len(results) == 1
        assert 'error' not in results[0]
        assert 'final_holdout_accuracy' in results[0]

    def test_single_run_with_hooks(self, tmp_path):
        """Single run with hooks should execute both."""
        runner = ExperimentRunner()
        output_dir = str(tmp_path / 'hook_test')

        register_test_experiment(
            runner,
            name='hook_test',
            hidden_patterns=[0],
            seeds=[42],
            num_epochs=1,
            num_steps=2,
            width=21,
            with_hooks=True,
            output_dir=output_dir,
        )

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
        )

        assert len(results) == 1
        assert 'error' not in results[0]

        # Check that after hook created results file
        results_file = os.path.join(output_dir, 'results.md')
        assert os.path.exists(results_file)


class TestMultiSeedExperiment:
    """Test experiment with multiple seeds."""

    def test_two_seed_experiment(self, tmp_path):
        """Rule 30 with 2 seeds should produce 2 results."""
        runner = ExperimentRunner()
        register_test_experiment(
            runner,
            name='rule30_2seeds',
            rule_function=rule30,
            hidden_patterns=[0],
            seeds=[42, 123],
            num_epochs=1,
            num_steps=2,
            width=21,
        )

        assert len(runner.runs) == 2

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
        )

        assert len(results) == 2
        for result in results:
            assert 'error' not in result

    def test_multi_seed_different_results(self, tmp_path):
        """Different seeds should (potentially) produce different results."""
        runner = ExperimentRunner()
        register_test_experiment(
            runner,
            name='rule30_multi',
            rule_function=rule30,
            hidden_patterns=[0],
            seeds=[42, 123, 456],
            num_epochs=2,  # Slightly more epochs for differentiation
            num_steps=2,
            width=21,
        )

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
        )

        assert len(results) == 3
        # All should complete without error
        for result in results:
            assert 'error' not in result
            assert 'final_holdout_accuracy' in result


class TestRunsOnlyMode:
    """Test runs_only execution mode."""

    def test_runs_only_skips_hooks(self, tmp_path):
        """runs_only should skip once and after hooks."""
        runner = ExperimentRunner()
        hook_calls = []

        def once_hook():
            hook_calls.append('once')
            return 'data'

        def after_hook(once_output, outputs):
            hook_calls.append('after')

        runner.add_experiment(
            name='test',
            runs=build_test_experiment_runs(seeds=[42], num_epochs=1),
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
            runs_only=True,
        )

        assert len(results) == 1
        assert 'error' not in results[0]
        assert hook_calls == []  # No hooks called


class TestOnceOnlyMode:
    """Test once_only execution mode."""

    def test_once_only_skips_runs(self, tmp_path):
        """once_only should only run once hooks, skip runs and after."""
        runner = ExperimentRunner()
        hook_calls = []

        def once_hook():
            hook_calls.append('once')
            return 'data'

        def after_hook(once_output, outputs):
            hook_calls.append('after')

        runner.add_experiment(
            name='test',
            runs=build_test_experiment_runs(seeds=[42], num_epochs=1),
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )

        results = runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
            once_only=True,
        )

        assert results == []  # No run results
        assert hook_calls == ['once']  # Only once called

    def test_once_only_runs_all_once_hooks(self, tmp_path):
        """once_only should run once hook for each experiment."""
        runner = ExperimentRunner()
        hook_calls = []

        def make_once(name):
            def once_hook():
                hook_calls.append(f'once:{name}')
                return f'data:{name}'
            return once_hook

        runner.add_experiment(
            name='exp1',
            runs=build_test_experiment_runs(seeds=[42]),
            once_per_experiment=make_once('exp1'),
        )
        runner.add_experiment(
            name='exp2',
            runs=build_test_experiment_runs(seeds=[42]),
            once_per_experiment=make_once('exp2'),
        )

        runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
            once_only=True,
        )

        assert 'once:exp1' in hook_calls
        assert 'once:exp2' in hook_calls


class TestExperimentIsolation:
    """Test that experiments don't interfere with each other."""

    def test_separate_results(self, tmp_path):
        """Each experiment should get its own results."""
        runner = ExperimentRunner()
        exp1_results = []
        exp2_results = []

        def after1(once_output, outputs):
            exp1_results.extend(outputs)

        def after2(once_output, outputs):
            exp2_results.extend(outputs)

        runner.add_experiment(
            name='exp1',
            runs=build_test_experiment_runs(seeds=[42, 123], num_epochs=1),
            after_last_run=after1,
        )
        runner.add_experiment(
            name='exp2',
            runs=build_test_experiment_runs(seeds=[456], num_epochs=1),
            after_last_run=after2,
        )

        runner.run(
            parallel=1,
            output_base=str(tmp_path),
            verbose=False,
        )

        assert len(exp1_results) == 2
        assert len(exp2_results) == 1


class TestErrorHandling:
    """Test error handling in experiments."""

    def test_invalid_config_raises(self):
        """Missing required config should raise error."""
        runner = ExperimentRunner()

        with pytest.raises(ValueError, match="Missing required key"):
            runner.add_experiment(
                name='bad',
                runs=[{'name': 'incomplete'}],  # Missing required fields
            )

    def test_conflicting_modes_raises(self, tmp_path):
        """runs_only and once_only together should raise."""
        runner = ExperimentRunner()
        register_test_experiment(runner, name='test')

        with pytest.raises(ValueError, match="Cannot specify both"):
            runner.run(
                parallel=1,
                output_base=str(tmp_path),
                runs_only=True,
                once_only=True,
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
