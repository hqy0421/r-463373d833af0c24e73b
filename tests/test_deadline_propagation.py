"""Tests for deadline inheritance across nested resilient calls.

A protected call that runs inside another protected call uses the earlier of
its own total deadline and the enclosing call's remaining budget. Bulkhead
waits, retry sleeps and the start of new attempts follow that effective
deadline; independent calls see no deadline; a timed-out sync worker keeps
its bulkhead slot until it exits.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from pyresilience import (
    BulkheadConfig,
    BulkheadFullError,
    FallbackConfig,
    ResilienceTimeoutError,
    RetryConfig,
    TimeoutConfig,
    resilient,
)
from pyresilience._deadline import deadline_var


class TestNestedDeadlineSync:
    def test_inner_retry_sleep_stops_at_the_outer_deadline(self) -> None:
        inner_calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0),
        )
        def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        def outer() -> str:
            time.sleep(0.3)
            return inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            outer()
        # The 2s retry sleep never happens: only ~0.2s was left for the inner call
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    def test_inner_without_timeout_config_stops_at_the_outer_deadline(self) -> None:
        inner_calls = 0

        @resilient(retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False))
        def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        def outer() -> str:
            time.sleep(0.3)
            return inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            outer()
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    def test_inner_fallback_answers_inside_the_outer_deadline(self) -> None:
        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            fallback=FallbackConfig(handler="degraded"),
        )
        def inner() -> str:
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        def outer() -> str:
            time.sleep(0.3)
            return inner()

        start = time.monotonic()
        # The fallback answers now; it is not delayed by the 2s retry sleep
        assert outer() == "degraded"
        assert time.monotonic() - start < 1.5

    def test_inner_own_deadline_wins_when_tighter(self) -> None:
        inner_calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=0.2),
        )
        def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        def outer() -> str:
            return inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            outer()
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    def test_result_retry_stops_at_the_outer_deadline(self) -> None:
        @resilient(
            retry=RetryConfig(
                max_attempts=5, delay=2.0, jitter=False, retry_on_result=lambda r: True
            )
        )
        def inner() -> str:
            return "pending"

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        def outer() -> str:
            time.sleep(0.3)
            return inner()

        start = time.monotonic()
        # The deadline stops the result-driven retry: the latest result is returned
        assert outer() == "pending"
        assert time.monotonic() - start < 1.5

    def test_nested_success(self) -> None:
        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        def inner() -> str:
            return "inner"

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        def outer() -> str:
            return inner()

        assert outer() == "inner"

    def test_timeout_message_names_the_inherited_budget(self) -> None:
        @resilient(retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False))
        def inner() -> str:
            raise ConnectionError("down")

        token = deadline_var.set((time.monotonic() + 0.1, 0.1))
        try:
            with pytest.raises(ResilienceTimeoutError) as exc_info:
                inner()
        finally:
            deadline_var.reset(token)
        message = str(exc_info.value)
        assert "total timeout budget" in message
        # The inner call has no timeout of its own: the ~0.1s budget it names
        # (recomputed at entry, so 0.1 or a hair less) is the inherited one
        assert "budget of 0." in message


class TestNestedDeadlineAsync:
    async def test_inner_retry_sleep_stops_at_the_outer_deadline(self) -> None:
        inner_calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0),
        )
        async def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        async def outer() -> str:
            await asyncio.sleep(0.3)
            return await inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            await outer()
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    async def test_inner_without_timeout_config_stops_at_the_outer_deadline(self) -> None:
        inner_calls = 0

        @resilient(retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False))
        async def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        async def outer() -> str:
            await asyncio.sleep(0.3)
            return await inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            await outer()
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    async def test_inner_fallback_answers_inside_the_outer_deadline(self) -> None:
        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            fallback=FallbackConfig(handler="degraded"),
        )
        async def inner() -> str:
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        async def outer() -> str:
            await asyncio.sleep(0.3)
            return await inner()

        start = time.monotonic()
        assert await outer() == "degraded"
        assert time.monotonic() - start < 1.5

    async def test_inner_own_deadline_wins_when_tighter(self) -> None:
        inner_calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=5, delay=2.0, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=0.2),
        )
        async def inner() -> str:
            nonlocal inner_calls
            inner_calls += 1
            raise ConnectionError("down")

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        async def outer() -> str:
            return await inner()

        start = time.monotonic()
        with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
            await outer()
        assert time.monotonic() - start < 1.5
        assert inner_calls == 1

    async def test_result_retry_stops_at_the_outer_deadline(self) -> None:
        @resilient(
            retry=RetryConfig(
                max_attempts=5, delay=2.0, jitter=False, retry_on_result=lambda r: True
            )
        )
        async def inner() -> str:
            return "pending"

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=0.5))
        async def outer() -> str:
            await asyncio.sleep(0.3)
            return await inner()

        start = time.monotonic()
        assert await outer() == "pending"
        assert time.monotonic() - start < 1.5


class TestSpentInheritedDeadline:
    def test_no_real_attempt_starts_after_the_deadline(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0),
        )
        def inner() -> str:
            nonlocal calls
            calls += 1
            return "real"

        token = deadline_var.set((time.monotonic() - 1.0, 0.0))
        try:
            with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
                inner()
        finally:
            deadline_var.reset(token)
        assert calls == 0

    def test_fallback_answers_without_a_real_attempt(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            fallback=FallbackConfig(handler="degraded"),
        )
        def inner() -> str:
            nonlocal calls
            calls += 1
            return "real"

        token = deadline_var.set((time.monotonic() - 1.0, 0.0))
        try:
            assert inner() == "degraded"
        finally:
            deadline_var.reset(token)
        assert calls == 0

    def test_fast_path_makes_no_attempt_after_the_deadline(self) -> None:
        calls = 0

        @resilient
        def inner() -> str:
            nonlocal calls
            calls += 1
            return "real"

        token = deadline_var.set((time.monotonic() - 1.0, 0.0))
        try:
            with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
                inner()
        finally:
            deadline_var.reset(token)
        assert calls == 0

    async def test_no_real_attempt_starts_after_the_deadline_async(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0),
        )
        async def inner() -> str:
            nonlocal calls
            calls += 1
            return "real"

        token = deadline_var.set((time.monotonic() - 1.0, 0.0))
        try:
            with pytest.raises(ResilienceTimeoutError, match="total timeout budget"):
                await inner()
        finally:
            deadline_var.reset(token)
        assert calls == 0

    async def test_fallback_answers_without_a_real_attempt_async(self) -> None:
        calls = 0

        @resilient(
            retry=RetryConfig(max_attempts=3, delay=0.01, jitter=False),
            fallback=FallbackConfig(handler="degraded"),
        )
        async def inner() -> str:
            nonlocal calls
            calls += 1
            return "real"

        token = deadline_var.set((time.monotonic() - 1.0, 0.0))
        try:
            assert await inner() == "degraded"
        finally:
            deadline_var.reset(token)
        assert calls == 0


class TestDeadlineContextIsolation:
    def test_independent_calls_do_not_inherit(self) -> None:
        seen: list[tuple[float, float]] = []

        @resilient(retry=RetryConfig(max_attempts=1, delay=0.01, jitter=False))
        def inner() -> str:
            seen.append(deadline_var.get())
            return "inner"

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        def outer() -> str:
            inner()
            return "outer"

        assert outer() == "outer"
        assert seen[-1][0] > 0.0  # the nested call saw the outer deadline

        assert inner() == "inner"
        assert seen[-1] == (0.0, 0.0)  # a later independent call sees no deadline
        assert deadline_var.get() == (0.0, 0.0)

    def test_context_cleared_on_exception(self) -> None:
        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        def outer() -> str:
            raise ValueError("boom")

        with pytest.raises(ValueError):
            outer()
        assert deadline_var.get() == (0.0, 0.0)

    async def test_independent_calls_do_not_inherit_async(self) -> None:
        seen: list[tuple[float, float]] = []

        @resilient(retry=RetryConfig(max_attempts=1, delay=0.01, jitter=False))
        async def inner() -> str:
            seen.append(deadline_var.get())
            return "inner"

        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        async def outer() -> str:
            await inner()
            return "outer"

        assert await outer() == "outer"
        assert seen[-1][0] > 0.0

        assert await inner() == "inner"
        assert seen[-1] == (0.0, 0.0)
        assert deadline_var.get() == (0.0, 0.0)

    async def test_context_cleared_on_exception_async(self) -> None:
        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        async def outer() -> str:
            raise ValueError("boom")

        with pytest.raises(ValueError):
            await outer()
        assert deadline_var.get() == (0.0, 0.0)

    async def test_context_cleared_on_cancellation(self) -> None:
        @resilient(timeout=TimeoutConfig(seconds=5.0, total_seconds=30.0))
        async def outer() -> str:
            await asyncio.sleep(10.0)
            return "done"

        task = asyncio.ensure_future(outer())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert deadline_var.get() == (0.0, 0.0)


class TestBulkheadWaitBoundedByDeadline:
    def test_bulkhead_wait_is_bounded_by_the_inherited_deadline(self) -> None:
        @resilient(
            bulkhead=BulkheadConfig(max_concurrent=1, max_wait=10.0),
            fallback=FallbackConfig(handler="degraded"),
        )
        def inner() -> str:
            return "real"

        bulkhead = inner._executor._bulkhead  # type: ignore[attr-defined]
        assert bulkhead.acquire()
        token = deadline_var.set((time.monotonic() + 0.2, 0.2))
        try:
            start = time.monotonic()
            assert inner() == "degraded"
            elapsed = time.monotonic() - start
        finally:
            deadline_var.reset(token)
            bulkhead.release()
        # The wait gave up at the deadline instead of waiting the full 10s
        assert elapsed < 5.0

    def test_bulkhead_wait_bounded_raises_without_fallback(self) -> None:
        @resilient(bulkhead=BulkheadConfig(max_concurrent=1, max_wait=10.0))
        def inner() -> str:
            return "real"

        bulkhead = inner._executor._bulkhead  # type: ignore[attr-defined]
        assert bulkhead.acquire()
        token = deadline_var.set((time.monotonic() + 0.2, 0.2))
        try:
            start = time.monotonic()
            with pytest.raises(BulkheadFullError):
                inner()
            elapsed = time.monotonic() - start
        finally:
            deadline_var.reset(token)
            bulkhead.release()
        assert elapsed < 5.0

    async def test_bulkhead_wait_is_bounded_by_the_inherited_deadline_async(self) -> None:
        @resilient(
            bulkhead=BulkheadConfig(max_concurrent=1, max_wait=10.0),
            fallback=FallbackConfig(handler="degraded"),
        )
        async def inner() -> str:
            return "real"

        bulkhead = inner._executor._bulkhead  # type: ignore[attr-defined]
        assert await bulkhead.acquire()
        token = deadline_var.set((time.monotonic() + 0.2, 0.2))
        try:
            start = time.monotonic()
            assert await inner() == "degraded"
            elapsed = time.monotonic() - start
        finally:
            deadline_var.reset(token)
            bulkhead.release()
        assert elapsed < 5.0


class TestBulkheadSlotHandoff:
    def test_timed_out_worker_keeps_its_bulkhead_slot_until_it_exits(self) -> None:
        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_exited = threading.Event()
        outcomes: list[BaseException] = []

        @resilient(
            timeout=TimeoutConfig(seconds=0.1),
            bulkhead=BulkheadConfig(max_concurrent=1),
        )
        def work(block: bool) -> str:
            if block:
                worker_started.set()
                try:
                    release_worker.wait(timeout=10.0)
                finally:
                    worker_exited.set()
                return "done"
            return "quick"

        def call_blocking() -> None:
            try:
                work(True)
            except BaseException as exc:
                outcomes.append(exc)

        t = threading.Thread(target=call_blocking)
        t.start()
        assert worker_started.wait(timeout=5.0)
        # The call times out at 0.1s while the worker keeps running
        t.join(timeout=5.0)
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], ResilienceTimeoutError)
        # The worker is still running: it honestly keeps the only slot
        with pytest.raises(BulkheadFullError):
            work(False)
        # Once the worker exits, the slot comes back
        release_worker.set()
        assert worker_exited.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while True:
            try:
                assert work(False) == "quick"
                break
            except BulkheadFullError:
                assert time.monotonic() < deadline
                time.sleep(0.01)

    def test_slot_released_normally_after_success(self) -> None:
        @resilient(
            timeout=TimeoutConfig(seconds=1.0),
            bulkhead=BulkheadConfig(max_concurrent=1),
        )
        def work() -> str:
            return "ok"

        assert work() == "ok"
        # No handoff happened and no slot leaked: the next call goes through
        assert work() == "ok"
