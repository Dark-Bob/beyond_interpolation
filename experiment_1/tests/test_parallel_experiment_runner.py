"""
Tests for the parallel experiment runner.

Tests the TaskProcessor directly with mocked dependencies to verify
correct task sequencing and state management.
"""

import os
import sys
import queue
import threading
import pytest
from unittest.mock import Mock, MagicMock, call

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parallel_experiment_runner import (
    TaskProcessor,
    ExperimentState,
    PrioritizedTask,
    ExperimentRunner,
    PRIORITY_AFTER,
    PRIORITY_RUN,
    PRIORITY_ONCE,
)
from data import rule30


def create_experiment_state(
    name='test_exp',
    expected_tasks=2,
    once_per_experiment=None,
    after_last_run=None,
):
    """Helper to create ExperimentState for testing."""
    return ExperimentState(
        name=name,
        experiment_sequence=0,
        expected_tasks=expected_tasks,
        once_per_experiment=once_per_experiment,
        after_last_run=after_last_run,
    )


def create_task_processor(
    experiment_states,
    run_configs=None,
    run_executor=None,
):
    """Helper to create TaskProcessor for testing."""
    if run_configs is None:
        run_configs = []
    if run_executor is None:
        run_executor = Mock(return_value={'name': 'test', 'final_holdout_accuracy': 1.0})

    return TaskProcessor(
        experiment_states=experiment_states,
        run_configs=run_configs,
        task_queue=queue.PriorityQueue(),
        results=[],
        lock=threading.Lock(),
        run_executor=run_executor,
        verbose=False,
    )


class TestTaskProcessorRunTask:
    """Test processing of run tasks."""

    def test_run_task_calls_executor(self):
        """Processing a run task should call the run executor."""
        executor = Mock(return_value={'name': 'r1', 'final_holdout_accuracy': 0.95})
        config = {'name': 'r1', 'seed': 42}

        state = create_experiment_state(expected_tasks=1)
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[config],
            run_executor=executor,
        )

        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})

        executor.assert_called_once_with(config)

    def test_run_task_increments_completed_tasks(self):
        """Run task should increment completed_tasks."""
        state = create_experiment_state(expected_tasks=2)
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        assert state.completed_tasks == 0
        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})
        assert state.completed_tasks == 1

    def test_run_task_appends_to_run_outputs(self):
        """Run task should append result to run_outputs."""
        result = {'name': 'r1', 'final_holdout_accuracy': 0.95}
        executor = Mock(return_value=result)

        state = create_experiment_state(expected_tasks=1)
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
            run_executor=executor,
        )

        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})

        assert len(state.run_outputs) == 1
        assert state.run_outputs[0] == result

    def test_run_does_not_queue_once(self):
        """Run tasks should not queue once (once is queued upfront by runner)."""
        once_hook = Mock(return_value='data')
        state = create_experiment_state(
            expected_tasks=2,  # 1 run + 1 once
            once_per_experiment=once_hook,
        )
        state.once_queued = True  # Simulating upfront queueing
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        new_tasks = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })

        # Run should NOT queue once (it's already queued upfront)
        assert not any(t.task['type'] == 'once' for t in new_tasks)

    def test_no_once_hook_means_no_once_task(self):
        """If no once_per_experiment hook, no once task should be queued."""
        state = create_experiment_state(
            expected_tasks=1,
            once_per_experiment=None,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        new_tasks = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })

        assert not any(t.task['type'] == 'once' for t in new_tasks)


class TestTaskProcessorOnceTask:
    """Test processing of once tasks."""

    def test_once_task_calls_hook(self):
        """Processing once task should call the once_per_experiment hook."""
        once_hook = Mock(return_value='report_data')
        state = create_experiment_state(
            expected_tasks=1,
            once_per_experiment=once_hook,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
        )

        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})

        once_hook.assert_called_once()

    def test_once_task_stores_output(self):
        """Once task should store output in state."""
        once_hook = Mock(return_value={'report': 'data'})
        state = create_experiment_state(
            expected_tasks=1,
            once_per_experiment=once_hook,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
        )

        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})

        assert state.once_output == {'report': 'data'}

    def test_once_task_increments_completed_tasks(self):
        """Once task should increment completed_tasks."""
        once_hook = Mock(return_value='data')
        state = create_experiment_state(
            expected_tasks=1,
            once_per_experiment=once_hook,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
        )

        assert state.completed_tasks == 0
        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})
        assert state.completed_tasks == 1


class TestTaskProcessorAfterTask:
    """Test processing of after tasks."""

    def test_after_task_calls_hook_with_outputs(self):
        """After task should call hook with once_output and run_outputs."""
        after_hook = Mock()
        state = create_experiment_state(
            expected_tasks=0,  # Already complete
            after_last_run=after_hook,
        )
        state.once_output = {'report': 'data'}
        state.run_outputs = [{'name': 'r1'}, {'name': 'r2'}]

        processor = create_task_processor(
            experiment_states={'test_exp': state},
        )

        processor.process_task({'type': 'after', 'experiment_name': 'test_exp'})

        after_hook.assert_called_once_with(
            {'report': 'data'},
            [{'name': 'r1'}, {'name': 'r2'}]
        )

    def test_after_task_receives_none_if_no_once(self):
        """After hook should receive None for once_output if no once hook."""
        after_hook = Mock()
        state = create_experiment_state(
            expected_tasks=0,
            after_last_run=after_hook,
        )
        state.run_outputs = [{'name': 'r1'}]
        # once_output is None by default

        processor = create_task_processor(
            experiment_states={'test_exp': state},
        )

        processor.process_task({'type': 'after', 'experiment_name': 'test_exp'})

        after_hook.assert_called_once_with(None, [{'name': 'r1'}])


class TestTaskProcessorAfterQueueing:
    """Test when after task gets queued."""

    def test_after_queued_when_all_tasks_complete(self):
        """After should be queued when completed_tasks == expected_tasks."""
        after_hook = Mock()
        state = create_experiment_state(
            expected_tasks=2,  # 1 run + 1 once
            once_per_experiment=Mock(return_value='data'),
            after_last_run=after_hook,
        )
        state.once_queued = True  # Once is queued upfront
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        # First: once completes fast
        new_tasks_1 = processor.process_task({
            'type': 'once', 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 1
        assert not any(t.task['type'] == 'after' for t in new_tasks_1)

        # Second: run completes (should queue after since all done)
        new_tasks_2 = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 2
        assert any(t.task['type'] == 'after' for t in new_tasks_2)

    def test_after_not_queued_if_tasks_remaining(self):
        """After should NOT be queued if tasks remain."""
        after_hook = Mock()
        state = create_experiment_state(
            expected_tasks=3,  # 2 runs + 1 once
            once_per_experiment=Mock(return_value='data'),
            after_last_run=after_hook,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}],
        )

        # First run
        new_tasks = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })

        assert state.completed_tasks == 1
        assert not any(t.task['type'] == 'after' for t in new_tasks)

    def test_after_has_priority_zero(self):
        """After task should have priority 0 (highest)."""
        after_hook = Mock()
        state = create_experiment_state(
            expected_tasks=1,
            after_last_run=after_hook,
        )
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        new_tasks = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })

        after_task = next(t for t in new_tasks if t.task['type'] == 'after')
        assert after_task.priority == PRIORITY_AFTER
        assert after_task.priority == 0


class TestTaskProcessorSequence:
    """Test full task sequences."""

    def test_full_sequence_once_completes_first(self):
        """Test sequence where once (fast) completes before run (slow)."""
        once_hook = Mock(return_value='report')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=2,  # 1 run + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True  # Once is queued upfront
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}],
        )

        # 1. Process once task (fast, completes first)
        once_result = processor.process_task({
            'type': 'once', 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 1
        assert state.once_output == 'report'
        # After NOT queued yet - run still pending
        assert 'after' not in [t.task['type'] for t in once_result]

        # 2. Process run task
        run_result = processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 2
        # Now after is queued
        assert 'after' in [t.task['type'] for t in run_result]

        # 3. Process after task
        processor.process_task({
            'type': 'after', 'experiment_name': 'test_exp'
        })
        after_hook.assert_called_once_with('report', processor.results)

    def test_once_completes_while_runs_in_progress(self):
        """Test: once completes first, then runs, then after."""
        once_hook = Mock(return_value='report')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=3,  # 2 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True  # Once is queued upfront
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}],
        )

        # Once completes fast (before runs)
        processor.process_task({
            'type': 'once', 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 1
        assert state.after_queued == False  # Still waiting for runs

        # Run 1 completes
        processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 2
        assert state.after_queued == False  # Still waiting for run 2

        # Run 2 completes - now all 3 done
        result = processor.process_task({
            'type': 'run', 'run_idx': 1, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 3
        assert state.after_queued == True
        assert any(t.task['type'] == 'after' for t in result)


class TestAfterWaitsForAllTasks:
    """Critical tests: after hook waits for ALL tasks (runs + once) to complete."""

    def test_after_waits_even_if_once_completes_first(self):
        """
        Key behavior test: once can complete before runs,
        but after still waits for ALL tasks to complete.

        Scenario: 5 runs + 1 once, once completes in milliseconds
        Expected: after only runs after all 5 runs AND once complete
        """
        once_hook = Mock(return_value='data')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=6,  # 5 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True

        configs = [{'name': f'r{i}'} for i in range(5)]
        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=configs,
        )

        # Once completes first (fast)
        result = processor.process_task({
            'type': 'once', 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 1
        assert not any(t.task['type'] == 'after' for t in result)

        # Runs 0-3 complete
        for i in range(4):
            result = processor.process_task({
                'type': 'run', 'run_idx': i, 'experiment_name': 'test_exp'
            })
            assert state.completed_tasks == i + 2  # +1 for once
            assert not any(t.task['type'] == 'after' for t in result)

        # Last run completes - NOW after should be queued
        result = processor.process_task({
            'type': 'run', 'run_idx': 4, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 6
        assert any(t.task['type'] == 'after' for t in result)

    def test_after_waits_for_once_even_if_runs_complete_first(self):
        """
        After must wait for once too, not just runs.
        """
        once_hook = Mock(return_value='data')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=3,  # 2 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True

        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}],
        )

        # Both runs complete first
        processor.process_task({
            'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'
        })
        result = processor.process_task({
            'type': 'run', 'run_idx': 1, 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 2
        # After NOT queued - still waiting for once
        assert not any(t.task['type'] == 'after' for t in result)

        # Once completes - NOW after should be queued
        result = processor.process_task({
            'type': 'once', 'experiment_name': 'test_exp'
        })
        assert state.completed_tasks == 3
        assert any(t.task['type'] == 'after' for t in result)


class TestAfterReceivesAllOutputs:
    """Verify after hook receives ALL outputs regardless of completion order."""

    def test_after_receives_all_outputs_when_once_first(self):
        """After receives once_output and ALL run_outputs when once completes first."""
        once_hook = Mock(return_value='report_data')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=3,  # 2 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True

        run_results = [
            {'name': 'r1', 'final_holdout_accuracy': 0.95},
            {'name': 'r2', 'final_holdout_accuracy': 0.98},
        ]
        executor = Mock(side_effect=run_results)

        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}],
            run_executor=executor,
        )

        # Once completes first
        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})

        # Then runs complete
        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})
        processor.process_task({'type': 'run', 'run_idx': 1, 'experiment_name': 'test_exp'})

        # Now process the after task
        processor.process_task({'type': 'after', 'experiment_name': 'test_exp'})

        # Verify after hook received ALL outputs
        after_hook.assert_called_once()
        call_args = after_hook.call_args
        once_output = call_args[0][0]
        run_outputs = call_args[0][1]

        assert once_output == 'report_data'
        assert len(run_outputs) == 2
        assert run_outputs[0]['name'] == 'r1'
        assert run_outputs[1]['name'] == 'r2'

    def test_after_receives_all_outputs_when_once_last(self):
        """After receives once_output and ALL run_outputs when once completes last."""
        once_hook = Mock(return_value='report_data')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=3,  # 2 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True

        run_results = [
            {'name': 'r1', 'final_holdout_accuracy': 0.95},
            {'name': 'r2', 'final_holdout_accuracy': 0.98},
        ]
        executor = Mock(side_effect=run_results)

        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}],
            run_executor=executor,
        )

        # Runs complete first
        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})
        processor.process_task({'type': 'run', 'run_idx': 1, 'experiment_name': 'test_exp'})

        # Then once completes
        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})

        # Now process the after task
        processor.process_task({'type': 'after', 'experiment_name': 'test_exp'})

        # Verify after hook received ALL outputs
        after_hook.assert_called_once()
        call_args = after_hook.call_args
        once_output = call_args[0][0]
        run_outputs = call_args[0][1]

        assert once_output == 'report_data'
        assert len(run_outputs) == 2
        assert run_outputs[0]['name'] == 'r1'
        assert run_outputs[1]['name'] == 'r2'

    def test_after_receives_all_outputs_mixed_order(self):
        """After receives all outputs with interleaved completion order."""
        once_hook = Mock(return_value='report')
        after_hook = Mock()

        state = create_experiment_state(
            expected_tasks=4,  # 3 runs + 1 once
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )
        state.once_queued = True

        run_results = [
            {'name': 'r1', 'acc': 0.9},
            {'name': 'r2', 'acc': 0.95},
            {'name': 'r3', 'acc': 0.99},
        ]
        executor = Mock(side_effect=run_results)

        processor = create_task_processor(
            experiment_states={'test_exp': state},
            run_configs=[{'name': 'r1'}, {'name': 'r2'}, {'name': 'r3'}],
            run_executor=executor,
        )

        # Interleaved order: run1, once, run2, run3
        processor.process_task({'type': 'run', 'run_idx': 0, 'experiment_name': 'test_exp'})
        processor.process_task({'type': 'once', 'experiment_name': 'test_exp'})
        processor.process_task({'type': 'run', 'run_idx': 1, 'experiment_name': 'test_exp'})
        processor.process_task({'type': 'run', 'run_idx': 2, 'experiment_name': 'test_exp'})

        # Process after
        processor.process_task({'type': 'after', 'experiment_name': 'test_exp'})

        # Verify after hook received ALL outputs
        after_hook.assert_called_once()
        once_output, run_outputs = after_hook.call_args[0]

        assert once_output == 'report'
        assert len(run_outputs) == 3
        assert [r['name'] for r in run_outputs] == ['r1', 'r2', 'r3']


class TestMultiExperimentOrdering:
    """Test behavior with multiple experiments."""

    def test_experiment1_after_completes_before_experiment2_runs(self):
        """
        Critical test: With 2 experiments, experiment 1's after hook
        should complete before experiment 2's after hook, even if
        experiment 2's runs complete first.

        Order should be:
        - Exp1 runs + once complete -> Exp1 after
        - Exp2 runs + once complete -> Exp2 after
        """
        runner = ExperimentRunner()
        call_order = []

        def mock_executor(config):
            call_order.append(f"run:{config['_experiment_name']}:{config['name']}")
            return {'name': config['name'], 'final_holdout_accuracy': 1.0}

        def exp1_once():
            call_order.append('once:exp1')
            return 'exp1_data'

        def exp2_once():
            call_order.append('once:exp2')
            return 'exp2_data'

        def exp1_after(once_output, outputs):
            call_order.append(f'after:exp1:{len(outputs)}')

        def exp2_after(once_output, outputs):
            call_order.append(f'after:exp2:{len(outputs)}')

        runner.add_experiment(
            name='exp1',
            runs=[
                {'name': 'e1r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 42},
                {'name': 'e1r2', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 123},
            ],
            once_per_experiment=exp1_once,
            after_last_run=exp1_after,
        )

        runner.add_experiment(
            name='exp2',
            runs=[
                {'name': 'e2r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [1], 'seed': 42},
                {'name': 'e2r2', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [1], 'seed': 123},
            ],
            once_per_experiment=exp2_once,
            after_last_run=exp2_after,
        )

        results = runner.run(
            parallel=1,  # Single worker to make order deterministic
            output_base='/tmp/test_multi',
            verbose=False,
            run_executor=mock_executor,
        )

        assert len(results) == 4

        # Both after hooks should have been called
        assert 'after:exp1:2' in call_order
        assert 'after:exp2:2' in call_order

        # Each experiment's after should come after ALL its tasks
        exp1_after_idx = call_order.index('after:exp1:2')
        exp2_after_idx = call_order.index('after:exp2:2')

        # All exp1 tasks should be before exp1's after
        for item in call_order[:exp1_after_idx]:
            if 'exp1' in item:
                assert item.startswith(('run:exp1', 'once:exp1'))

        # All exp2 tasks should be before exp2's after
        for item in call_order[:exp2_after_idx]:
            if 'exp2' in item:
                assert item.startswith(('run:exp2', 'once:exp2'))

    def test_after_hooks_called_for_both_experiments(self):
        """Verify both experiments get their after hooks called."""
        runner = ExperimentRunner()
        after_calls = []

        def mock_executor(config):
            return {'name': config['name'], 'final_holdout_accuracy': 1.0}

        runner.add_experiment(
            name='exp1',
            runs=[{'name': 'r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 42}],
            after_last_run=lambda o, r: after_calls.append('exp1'),
        )

        runner.add_experiment(
            name='exp2',
            runs=[{'name': 'r2', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [1], 'seed': 42}],
            after_last_run=lambda o, r: after_calls.append('exp2'),
        )

        runner.run(
            parallel=2,
            output_base='/tmp/test_multi',
            verbose=False,
            run_executor=mock_executor,
        )

        assert 'exp1' in after_calls
        assert 'exp2' in after_calls


class TestExperimentRunnerIntegration:
    """Integration tests using the full runner with mock executor."""

    def test_runner_with_mock_executor(self):
        """Test full runner with injected mock executor."""
        runner = ExperimentRunner()
        call_order = []

        def mock_executor(config):
            call_order.append(f"run:{config['name']}")
            return {'name': config['name'], 'final_holdout_accuracy': 1.0}

        def once_hook():
            call_order.append('once')
            return 'data'

        def after_hook(once_output, outputs):
            call_order.append(f'after:{len(outputs)}')

        runner.add_experiment(
            name='test',
            runs=[
                {'name': 'r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 42},
                {'name': 'r2', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 123},
            ],
            once_per_experiment=once_hook,
            after_last_run=after_hook,
        )

        results = runner.run(
            parallel=1,
            output_base='/tmp/test_runner',
            verbose=False,
            run_executor=mock_executor,
        )

        assert len(results) == 2

        # Verify: all runs completed, once completed, after is last
        run_calls = [c for c in call_order if c.startswith('run:')]
        assert len(run_calls) == 2
        assert 'once' in call_order

        after_idx = next(i for i, c in enumerate(call_order) if c.startswith('after:'))
        # After is last
        assert after_idx == len(call_order) - 1
        # After received both run outputs
        assert 'after:2' in call_order

    def test_runs_only_mode(self):
        """runs_only should skip once and after hooks."""
        runner = ExperimentRunner()
        call_order = []

        def mock_executor(config):
            call_order.append(f"run:{config['name']}")
            return {'name': config['name'], 'final_holdout_accuracy': 1.0}

        runner.add_experiment(
            name='test',
            runs=[
                {'name': 'r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 42},
            ],
            once_per_experiment=lambda: call_order.append('once'),
            after_last_run=lambda o, r: call_order.append('after'),
        )

        runner.run(
            parallel=1,
            output_base='/tmp/test_runner',
            verbose=False,
            runs_only=True,
            run_executor=mock_executor,
        )

        assert 'run:r1' in call_order
        assert 'once' not in call_order
        assert 'after' not in call_order

    def test_once_only_mode(self):
        """once_only should only run once hooks."""
        runner = ExperimentRunner()
        call_order = []

        runner.add_experiment(
            name='test',
            runs=[
                {'name': 'r1', 'rule_function': rule30, 'radius': 1, 'hidden_patterns': [0], 'seed': 42},
            ],
            once_per_experiment=lambda: call_order.append('once') or 'data',
            after_last_run=lambda o, r: call_order.append('after'),
        )

        runner.run(
            parallel=1,
            output_base='/tmp/test_runner',
            verbose=False,
            once_only=True,
        )

        assert 'once' in call_order
        assert 'after' not in call_order


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
