"""Run independent, DB-free fit functions in worker processes.

Every PyMC fit in this pipeline is independent of the others and deterministic
given its own seed, so a set of fits can run side by side without changing a
single draw. This module is the one place that knows how:

* tasks are mapped over a spawn-based :class:`~concurrent.futures.ProcessPoolExecutor`
  (Windows has no fork; spawn also keeps compiled PyTensor state out of children);
* results come back in task order, as soon as the next one in order is ready,
  so a caller can write each result to the database while later fits still run;
* an exception in a worker is re-raised in the parent as :class:`ParallelTaskError`
  naming the task;
* ``max_workers <= 1`` runs inline in this process with no pool and no
  pickling, which is exactly the sequential path (and what the tests use).

Only the parent may touch the database. A task function must be a module-level
function, take one picklable task and rebuild its model from plain arrays; it
must set its own seeds from the task, never from process state.

Peak thread use is ``max_workers`` times the sampler's chains (nutpie runs
chains as threads), so size ``max_workers`` against ``cores`` of the machine.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, TypeVar

import structlog

__all__ = ["ParallelTaskError", "map_ordered", "resolve_workers"]

logger = structlog.get_logger()

T = TypeVar("T")
R = TypeVar("R")


class ParallelTaskError(RuntimeError):
    """A worker raised; the message names the task and the original exception."""


def resolve_workers(value: Any, default: int) -> int:
    """Read a ``max_workers``-style setting.

    Args:
        value: The configured value; None means ``default``.
        default: Used when ``value`` is None.

    Returns:
        At least 1.
    """
    return max(1, int(default if value is None else value))


def _init_worker() -> None:
    """Give a spawned worker the parent's structlog setup (spawn starts unconfigured)."""
    from pipeline.logging_config import configure  # noqa: PLC0415 - worker-side import

    configure()


def map_ordered(
    fn: Callable[[T], R],
    tasks: Sequence[T],
    *,
    max_workers: int,
    describe: Callable[[T], str] = repr,
) -> Generator[R, None, None]:
    """Apply ``fn`` to every task and yield the results in task order.

    Args:
        fn: A module-level function of one picklable task. Must not use the
            database or any other shared state.
        tasks: The independent tasks.
        max_workers: Processes to use; 1 (or a single task) runs inline.
        describe: Names a task in a worker's error message.

    Yields:
        ``fn(task)`` for each task, in order. Later tasks keep running while an
        earlier result is being consumed.

    Raises:
        ParallelTaskError: A worker raised (pool mode only; inline mode lets
            the original exception through). Tasks not yet started are
            cancelled first.
    """
    if max_workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield fn(task)
        return

    workers = min(max_workers, len(tasks))
    logger.info("parallel_pool_start", workers=workers, tasks=len(tasks))
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
    )
    futures: list[Future[R]] = []
    try:
        futures = [pool.submit(fn, task) for task in tasks]
        for task, future in zip(tasks, futures, strict=True):
            try:
                result = future.result()
            except Exception as exc:
                raise ParallelTaskError(
                    f"task {describe(task)} failed: {type(exc).__name__}: {exc}"
                ) from exc
            yield result
    finally:
        # Also runs when the consumer stops early: unstarted tasks must not run.
        for future in futures:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
