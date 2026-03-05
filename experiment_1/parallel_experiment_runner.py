"""
Parallel experiment runner for cellular automata experiments.

Uses a priority queue for optimal worker occupancy:
- Priority 0 (highest): after_last_run hooks - jump the queue when experiment completes
- Priority 1: training runs
- Priority 2 (lowest): once_per_experiment hooks - picked last but can complete fast

Experiments register via add_experiment() with lifecycle hooks:
- once_per_experiment: Runs in parallel with training runs, returns data (e.g., data report)
- runs: List of individual training runs
- after_last_run: Called after ALL tasks (runs + once) complete, receives (once_output, run_outputs)

Usage:
    from parallel_experiment_runner import runner
    from data import rule30

    def once_hook():
        return generate_data_report()

    def after_hook(once_output, outputs):
        write_results_markdown(once_output, outputs)

    runner.add_experiment(
        name='rule30_soft',
        runs=[{...}, {...}],
        once_per_experiment=once_hook,
        after_last_run=after_hook,
    )

    runner.run()
"""

import json
import os
import queue
import threading
import multiprocessing as mp
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from constants import (
    DEFAULT_EPOCHS, DEFAULT_NUM_STEPS, DEFAULT_WIDTH,
    DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE,
    DEFAULT_GUMBEL_START_TEMP, DEFAULT_GUMBEL_END_TEMP,
)


# Task types for the priority queue
PRIORITY_AFTER = 0      # Highest priority - after hooks jump the queue
PRIORITY_RUN = 1        # Training runs
PRIORITY_ONCE = 2       # Once-per-experiment hooks


@dataclass(order=True)
class PrioritizedTask:
    """Task wrapper for priority queue ordering.

    Ordering: (priority, experiment_sequence, task_sequence)
    - Lower priority number = higher priority (runs first)
    - Within same priority, lower sequence = runs first (FIFO)
    """
    priority: int
    experiment_sequence: int
    task_sequence: int
    task: Any = field(compare=False)


@dataclass
class ExperimentState:
    """Tracks state for a single experiment's lifecycle."""
    name: str
    output_dir: str
    experiment_sequence: int
    expected_tasks: int
    once_per_experiment: Optional[Callable]
    after_last_run: Optional[Callable]
    once_output: Any = None
    run_outputs: List[Any] = field(default_factory=list)
    completed_tasks: int = 0
    once_queued: bool = False
    after_queued: bool = False


class TaskProcessor:
    """
    Processes tasks from the queue. Extracted for testability.

    This class handles the logic of processing each task type and
    managing state transitions. It can be tested in isolation.
    """

    def __init__(
        self,
        experiment_states: Dict[str, ExperimentState],
        run_configs: List[Dict],
        task_queue: queue.PriorityQueue,
        results: List[Dict],
        lock: threading.Lock,
        run_executor: Callable[[Dict], Dict],
        verbose: bool = False,
    ):
        self.experiment_states = experiment_states
        self.run_configs = run_configs
        self.task_queue = task_queue
        self.results = results
        self.lock = lock
        self.run_executor = run_executor
        self.verbose = verbose
        self.completed_run_count = 0
        self.total_runs = sum(
            1 for s in experiment_states.values()
            for _ in range(s.expected_tasks - (1 if s.once_per_experiment else 0))
        )

    def process_task(self, task_data: Dict) -> List[PrioritizedTask]:
        """
        Process a single task and return any new tasks to queue.

        Args:
            task_data: The task dict with 'type' and 'experiment_name'

        Returns:
            List of new PrioritizedTask to add to queue
        """
        task_type = task_data['type']
        experiment_name = task_data['experiment_name']
        new_tasks = []

        if task_type == 'once':
            new_tasks = self._process_once(experiment_name)
        elif task_type == 'run':
            new_tasks = self._process_run(task_data['run_idx'], experiment_name)
        elif task_type == 'after':
            self._process_after(experiment_name)

        return new_tasks

    def _process_once(self, experiment_name: str) -> List[PrioritizedTask]:
        """Process a once_per_experiment task."""
        new_tasks = []
        state = self.experiment_states[experiment_name]

        if not state.once_per_experiment:
            return new_tasks

        if self.verbose:
            print(f"[once] {experiment_name}")

        output = state.once_per_experiment()

        with self.lock:
            state.once_output = output
            state.completed_tasks += 1

            # Check if all tasks complete - queue after hook
            if self._should_queue_after(state):
                state.after_queued = True
                new_tasks.append(self._create_after_task(state, experiment_name))

        return new_tasks

    def _process_run(self, run_idx: int, experiment_name: str) -> List[PrioritizedTask]:
        """Process a training run task."""
        new_tasks = []
        config = self.run_configs[run_idx]

        # Execute the run (this is the slow part)
        result = self.run_executor(config)

        with self.lock:
            self.completed_run_count += 1
            count = self.completed_run_count
            self.results.append(result)

            state = self.experiment_states[experiment_name]
            state.run_outputs.append(result)
            state.completed_tasks += 1

            # Check if all tasks complete - queue after hook
            if self._should_queue_after(state):
                state.after_queued = True
                new_tasks.append(self._create_after_task(state, experiment_name))

        if self.verbose:
            holdout = result.get('final_holdout_accuracy', 0)
            print(f"[{count}/{self.total_runs} done] {config['name']}: Holdout={holdout:.1%}")

        return new_tasks

    def _process_after(self, experiment_name: str):
        """Process an after_last_run task."""
        state = self.experiment_states[experiment_name]

        if not state.after_last_run:
            return

        if self.verbose:
            print(f"[after] {experiment_name}")

        state.after_last_run(state.name, state.output_dir, state.once_output, state.run_outputs)
        state.run_outputs = []
        state.once_output = None

    def _should_queue_after(self, state: ExperimentState) -> bool:
        """Check if after hook should be queued."""
        return (
            state.completed_tasks == state.expected_tasks and
            state.after_last_run is not None and
            not state.after_queued
        )

    def _create_once_task(self, state: ExperimentState, experiment_name: str) -> PrioritizedTask:
        """Create a once task."""
        return PrioritizedTask(
            priority=PRIORITY_ONCE,
            experiment_sequence=state.experiment_sequence,
            task_sequence=0,
            task={'type': 'once', 'experiment_name': experiment_name},
        )

    def _create_after_task(self, state: ExperimentState, experiment_name: str) -> PrioritizedTask:
        """Create an after task."""
        return PrioritizedTask(
            priority=PRIORITY_AFTER,
            experiment_sequence=state.experiment_sequence,
            task_sequence=0,
            task={'type': 'after', 'experiment_name': experiment_name},
        )

    def is_all_done(self) -> bool:
        """Check if all experiments are complete."""
        with self.lock:
            return all(
                state.completed_tasks == state.expected_tasks and
                (state.after_last_run is None or state.after_queued)
                for state in self.experiment_states.values()
            )


class ExperimentRunner:
    """Manages and runs registered experiments with priority queue parallelism."""

    def __init__(self):
        self.runs: List[Dict] = []
        self.experiment_groups: List[Dict] = []
        self.results: List[Dict] = []
        self._experiment_sequence_counter = 0

    def add_experiment(
        self,
        name: str,
        runs: List[Dict],
        output_dir: str,
        once_per_experiment: Optional[Callable[[], Any]] = None,
        after_last_run: Optional[Callable[[str, str, Any, List[Any]], None]] = None,
        completed_run_outputs: Optional[List[Any]] = None,
    ):
        """Register an experiment with lifecycle hooks.

        Args:
            name: Experiment name
            runs: List of run configurations to execute
            output_dir: Output directory for this experiment
            once_per_experiment: Hook called once, returns data for after_last_run
            after_last_run: Hook called after all runs complete, receives
                           (experiment_name, output_dir, once_output, run_outputs)
            completed_run_outputs: Pre-collected results for runs that already completed.
                                   Used when runs=[] but after hook still needs to run.
        """
        run_indices_start = len(self.runs)

        for run_config in runs:
            run_config = run_config.copy()
            run_config['_experiment_name'] = name
            self._add_run(run_config)

        run_indices_end = len(self.runs)

        self.experiment_groups.append({
            'name': name,
            'output_dir': output_dir,
            'run_indices': (run_indices_start, run_indices_end),
            'once_per_experiment': once_per_experiment,
            'after_last_run': after_last_run,
            'completed_run_outputs': completed_run_outputs,
            'sequence': self._experiment_sequence_counter,
        })
        self._experiment_sequence_counter += 1

    def _add_run(self, config: Dict):
        """Add a single run config."""
        # Custom executors handle their own config validation
        if '_run_executor' in config:
            if 'name' not in config:
                raise ValueError("Custom executor requires 'name'")
            # Auto-generate output_dir if not provided
            if 'output_dir' not in config:
                experiment_name = config.get('_experiment_name', 'default')
                config['output_dir'] = os.path.join('results', experiment_name, config['name'])
            self.runs.append(config)
            return

        # Standard CA training runs require full config
        required = ['name', 'rule_function', 'radius', 'hidden_patterns', 'seed']
        for key in required:
            if key not in config:
                raise ValueError(f"Missing required key: {key}")

        config['_rule_function_name'] = config['rule_function'].__name__
        config.setdefault('unroll_mode', 'gumbel')
        config.setdefault('num_steps', DEFAULT_NUM_STEPS)
        config.setdefault('num_epochs', DEFAULT_EPOCHS)
        config.setdefault('width', DEFAULT_WIDTH)
        config.setdefault('batch_size', DEFAULT_BATCH_SIZE)
        config.setdefault('learning_rate', DEFAULT_LEARNING_RATE)
        config.setdefault('gumbel_start_temp', DEFAULT_GUMBEL_START_TEMP)
        config.setdefault('gumbel_end_temp', DEFAULT_GUMBEL_END_TEMP)
        # Output dir: results/<experiment_name>/<run_name>/
        experiment_name = config.get('_experiment_name', 'default')
        config.setdefault('output_dir', os.path.join('results', experiment_name, config['name']))

        self.runs.append(config)

    def clear(self):
        """Clear all registered experiments."""
        self.runs = []
        self.experiment_groups = []
        self.results = []
        self._experiment_sequence_counter = 0

    def run(
        self,
        parallel: Optional[int] = None,
        output_base: str = 'results',
        verbose: bool = True,
        runs_only: bool = False,
        once_only: bool = False,
        run_executor: Optional[Callable[[Dict], Dict]] = None,
    ):
        """
        Run all registered experiments.

        Args:
            parallel: Number of workers (default: half CPUs)
            output_base: Base directory for results
            verbose: Print progress
            runs_only: Only execute runs (skip hooks)
            once_only: Only execute once hooks (skip runs)
            run_executor: Custom run executor (for testing)
        """
        if runs_only and once_only:
            raise ValueError("Cannot specify both runs_only and once_only")

        if not self.runs and not once_only:
            print("No experiments registered.")
            return []

        if parallel is None:
            parallel = max(1, mp.cpu_count() // 2)

        if verbose:
            mode = "runs only" if runs_only else "once only" if once_only else "full"
            print(f"Running {len(self.runs)} runs across {len(self.experiment_groups)} experiments with {parallel} workers ({mode})")

        for run_config in self.runs:
            if not run_config['output_dir'].startswith(output_base):
                run_config['output_dir'] = os.path.join(output_base, run_config['name'])

        if run_executor is None:
            run_executor = _run_single_experiment

        self.results = self._run_with_priority_queue(
            parallel, verbose, runs_only, once_only, run_executor
        )

        if not once_only:
            self._save_summary(output_base)
            if verbose:
                self._print_summary()

        return self.results

    def _run_with_priority_queue(
        self,
        num_workers: int,
        verbose: bool,
        runs_only: bool,
        once_only: bool,
        run_executor: Callable[[Dict], Dict],
    ) -> List[Dict]:
        """Execute experiments using priority queue."""
        task_queue = queue.PriorityQueue()
        results_lock = threading.Lock()
        all_results = []

        # Initialize experiment states
        experiment_states: Dict[str, ExperimentState] = {}
        task_sequence = 0

        for group in self.experiment_groups:
            name = group['name']
            start_idx, end_idx = group['run_indices']
            run_count = end_idx - start_idx

            if runs_only:
                expected_tasks = run_count
            elif once_only:
                expected_tasks = 1 if group['once_per_experiment'] else 0
            else:
                expected_tasks = run_count + (1 if group['once_per_experiment'] else 0)

            # Initialize run_outputs with any pre-completed results
            initial_run_outputs = group.get('completed_run_outputs') or []

            experiment_states[name] = ExperimentState(
                name=name,
                output_dir=group['output_dir'],
                experiment_sequence=group['sequence'],
                expected_tasks=expected_tasks,
                once_per_experiment=group['once_per_experiment'] if not runs_only else None,
                after_last_run=group['after_last_run'] if not runs_only and not once_only else None,
                run_outputs=list(initial_run_outputs),  # Copy to avoid mutation
            )

            # Queue runs first (they have higher priority, will be picked first)
            if not once_only:
                for run_idx in range(start_idx, end_idx):
                    task = PrioritizedTask(
                        priority=PRIORITY_RUN,
                        experiment_sequence=group['sequence'],
                        task_sequence=task_sequence,
                        task={'type': 'run', 'experiment_name': name, 'run_idx': run_idx},
                    )
                    task_queue.put(task)
                    task_sequence += 1

            # Queue once hook (lower priority, picked after runs, but can complete fast)
            if group['once_per_experiment'] and not runs_only:
                task = PrioritizedTask(
                    priority=PRIORITY_ONCE,
                    experiment_sequence=group['sequence'],
                    task_sequence=task_sequence,
                    task={'type': 'once', 'experiment_name': name},
                )
                task_queue.put(task)
                experiment_states[name].once_queued = True
                task_sequence += 1

        # Create task processor
        processor = TaskProcessor(
            experiment_states=experiment_states,
            run_configs=self.runs,
            task_queue=task_queue,
            results=all_results,
            lock=results_lock,
            run_executor=run_executor,
            verbose=verbose,
        )

        def worker():
            """Worker that pulls and processes tasks."""
            while True:
                try:
                    prioritized_task = task_queue.get(timeout=0.1)
                except queue.Empty:
                    if processor.is_all_done():
                        break
                    continue

                try:
                    new_tasks = processor.process_task(prioritized_task.task)
                    for new_task in new_tasks:
                        task_queue.put(new_task)
                except Exception as e:
                    if verbose:
                        print(f"Error processing task: {e}")
                finally:
                    task_queue.task_done()

        # Start workers
        threads = []
        for _ in range(num_workers):
            t = threading.Thread(target=worker, daemon=True)
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        return all_results

    def _save_summary(self, output_base: str):
        """Save summary of all results."""
        os.makedirs(output_base, exist_ok=True)
        summary_path = os.path.join(output_base, 'run_summary.json')

        summary = {
            'timestamp': datetime.now().isoformat(),
            'num_experiments': len(self.experiment_groups),
            'num_runs': len(self.runs),
            'results': self.results,
        }

        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, cls=NumpyEncoder)

    def _print_summary(self):
        """Print summary of results."""
        print("\n" + "=" * 60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)

        for i, result in enumerate(self.results):
            name = result.get('name', f'run_{i}')
            if 'error' in result:
                print(f"  {name}: ERROR - {result['error']}")
            elif 'final_holdout_accuracy' in result:
                holdout = result.get('final_holdout_accuracy', 0)
                print(f"  {name}: Holdout={holdout:.1%}")
            elif 'accuracies' in result:
                # Custom executor results (e.g., mechanistic signature)
                accs = result['accuracies']
                print(f"  {name}: visible={accs.get('visible', 0):.1%}, indirect={accs.get('indirect', 0):.1%}, never_seen={accs.get('never_seen', 0):.1%}")
            else:
                print(f"  {name}: completed")


def _run_single_experiment(config: Dict) -> Dict:
    """Run a single experiment.

    If config contains '_run_executor', uses that function instead of default trainer.
    """
    # Check for custom executor in config
    if '_run_executor' in config:
        custom_executor = config['_run_executor']
        return custom_executor(config)

    from trainer import CATrainer
    from data import CADataGenerator

    try:
        rule_function = config['rule_function']

        data_gen = CADataGenerator(
            rule_function=rule_function,
            radius=config['radius'],
            width=config['width'],
            num_steps=config['num_steps'],
        )
        train_sequences = data_gen.get_train_data(seed=42)
        test_sequences = data_gen.get_test_data(seed=999)

        trainer = CATrainer(
            rule_function=rule_function,
            radius=config['radius'],
            hidden_patterns=config['hidden_patterns'],
            num_steps=config['num_steps'],
            unroll_mode=config['unroll_mode'],
            width=config['width'],
            batch_size=config['batch_size'],
            learning_rate=config['learning_rate'],
            num_epochs=config['num_epochs'],
            gumbel_anneal_epochs=config.get('gumbel_anneal_epochs'),
            gumbel_start_temp=config['gumbel_start_temp'],
            gumbel_end_temp=config['gumbel_end_temp'],
            mask_all_steps=config.get('mask_all_steps', True),
            model_class=config.get('model_class'),
            model_kwargs=config.get('model_kwargs'),
        )

        results = trainer.train(
            train_sequences=train_sequences,
            test_sequences=test_sequences,
            seed=config['seed'],
            verbose=True,
            early_stopping_threshold=config.get('early_stopping_threshold'),
        )

        os.makedirs(config['output_dir'], exist_ok=True)
        trainer.save_model(os.path.join(config['output_dir'], 'model.pt'))
        trainer.save_metrics(os.path.join(config['output_dir'], 'metrics.json'), results)

        results['name'] = config['name']
        return results

    except Exception as e:
        return {
            'name': config['name'],
            'error': str(e),
        }


# Global runner instance
runner = ExperimentRunner()
