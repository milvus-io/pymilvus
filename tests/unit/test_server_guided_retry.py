"""Unit tests for Phase 1 Server-Guided Retry (Status.retriable + retry_after_ms)."""

from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import pytest
from pymilvus.decorators import retry_on_rpc_failure
from pymilvus.exceptions import ErrorCode, MilvusException
from pymilvus.grpc_gen import common_pb2


class _MockUnavailableError(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "transient unavailable"


class TestMilvusExceptionExtraInfo:
    def test_from_status_extracts_extra_info_and_retry_fields(self):
        status = common_pb2.Status(
            code=503,
            reason="cluster compute nodes are starting",
            retriable=True,
            extra_info={
                "retry_after_ms": "3000",
                "retry_reason": "waiting_for_resources",
                "stage": "starting_compute",
                "progress": "35",
            },
        )
        exc = MilvusException.from_status(status)
        assert exc.code == 503
        assert exc.retriable is True
        assert exc.is_input_error is False
        assert exc.retry_after_ms == 3000
        assert exc.retry_reason == "waiting_for_resources"
        assert exc.extra_info["stage"] == "starting_compute"
        assert exc.extra_info["progress"] == "35"

    @pytest.mark.parametrize("raw_value", ["-10", "not-an-int", ""])
    def test_invalid_retry_after_ms_returns_none(self, raw_value):
        exc = MilvusException(
            code=1,
            message="err",
            retriable=True,
            extra_info={"retry_after_ms": raw_value},
        )
        assert exc.retry_after_ms is None

    def test_zero_retry_after_ms_is_valid(self):
        exc = MilvusException(
            code=1,
            message="err",
            retriable=True,
            extra_info={"retry_after_ms": "0"},
        )
        assert exc.retry_after_ms == 0

    def test_extra_info_returns_defensive_copy(self):
        exc = MilvusException(extra_info={"retry_after_ms": "100"})
        info = exc.extra_info
        info["retry_after_ms"] = "999"
        assert exc.retry_after_ms == 100

    def test_subclass_bypassing_init_has_safe_defaults(self):
        class LegacySubclass(MilvusException):
            def __init__(self):
                Exception.__init__(self, "legacy")
                self._code = 1
                self._message = "legacy"
                self._compatible_code = common_pb2.UnexpectedError

        exc = LegacySubclass()
        assert exc.is_input_error is False
        assert exc.retriable is False
        assert exc.extra_info == {}
        assert exc.retry_after_ms is None
        assert exc.retry_reason == ""

    def test_from_status_with_magic_mock_status_defaults_non_retriable(self):
        mock_status = MagicMock()
        mock_status.code = 500
        mock_status.reason = "internal error"
        mock_status.error_code = 0
        exc = MilvusException.from_status(mock_status)
        assert exc.retriable is False
        assert exc.is_input_error is False
        assert exc.extra_info == {}
        assert exc.retry_after_ms is None


class TestSyncServerGuidedRetry:
    def test_retries_on_retriable_status_with_server_retry_after_ms(self):
        calls = 0
        sleeps = []
        callbacks = []

        @retry_on_rpc_failure(retry_times=5, initial_back_off=0.01, max_back_off=1.0)
        def rpc_call(self_arg, timeout=None):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise MilvusException.from_status(
                    common_pb2.Status(
                        code=2001,
                        reason="resources warming up",
                        retriable=True,
                        extra_info={
                            "retry_after_ms": "250",
                            "retry_reason": "waiting_for_resources",
                        },
                    )
                )
            return "ok"

        with patch("pymilvus.decorators.time.sleep", side_effect=sleeps.append):
            result = rpc_call(
                None,
                on_retry=lambda attempt, exc, sleep_s: callbacks.append(
                    (attempt, exc.retry_reason, sleep_s)
                ),
            )

        assert result == "ok"
        assert calls == 3
        assert sleeps == [0.25, 0.25]
        assert callbacks == [
            (1, "waiting_for_resources", 0.25),
            (2, "waiting_for_resources", 0.25),
        ]

    def test_does_not_retry_input_error_even_if_retriable_true(self):
        calls = 0

        @retry_on_rpc_failure(retry_times=3, initial_back_off=0.001)
        def rpc_call(self_arg):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=1100,
                message="bad filter",
                is_input_error=True,
                retriable=True,
                extra_info={"is_input_error": "true", "retry_after_ms": "10"},
            )

        with pytest.raises(MilvusException, match="bad filter"):
            rpc_call(None)
        assert calls == 1

    def test_opt_out_via_retry_on_retriable_false(self):
        calls = 0

        @retry_on_rpc_failure(retry_times=3, initial_back_off=0.001)
        def rpc_call(self_arg):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=2001,
                message="warming up",
                retriable=True,
                extra_info={"retry_after_ms": "10"},
            )

        with pytest.raises(MilvusException, match="warming up"):
            rpc_call(None, retry_on_retriable=False)
        assert calls == 1

    def test_rate_limit_honors_retry_on_rate_limit_false_even_if_retriable(self):
        calls = 0

        @retry_on_rpc_failure(retry_times=3, initial_back_off=0.001)
        def rpc_call(self_arg, retry_on_rate_limit=True):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=ErrorCode.RATE_LIMIT,
                message="rate limited",
                compatible_code=common_pb2.RateLimit,
                retriable=True,
                extra_info={"retry_after_ms": "10"},
            )

        with pytest.raises(MilvusException, match="rate limited"):
            rpc_call(None, retry_on_rate_limit=False)
        assert calls == 1

    def test_fails_fast_when_retry_after_exceeds_remaining_timeout(self):
        calls = 0
        sleeps = []

        @retry_on_rpc_failure(retry_times=5, initial_back_off=0.01)
        def rpc_call(self_arg, timeout=None):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=2001,
                message="resuming",
                retriable=True,
                extra_info={"retry_after_ms": "5000", "retry_reason": "waiting_for_resources"},
            )

        with patch("pymilvus.decorators.time.sleep", side_effect=sleeps.append):
            with pytest.raises(MilvusException) as exc_info:
                rpc_call(None, timeout=1.0)

        assert calls == 1
        assert sleeps == []
        assert "Retry timeout" in exc_info.value.message
        assert exc_info.value.retriable is True
        assert exc_info.value.retry_after_ms == 5000

    def test_on_retry_callback_invoked_for_grpc_rpc_error(self):
        calls = 0
        events = []

        @retry_on_rpc_failure(retry_times=2, initial_back_off=0.001)
        def rpc_call(self_arg):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _MockUnavailableError
            return "recovered"

        with patch("pymilvus.decorators.time.sleep"):
            result = rpc_call(
                None,
                on_retry=lambda attempt, exc, sleep_s: events.append((attempt, type(exc), sleep_s)),
            )

        assert result == "recovered"
        assert len(events) == 1
        assert events[0][0] == 1
        assert events[0][1] is _MockUnavailableError


class TestAsyncServerGuidedRetry:
    @pytest.mark.asyncio
    async def test_async_retries_with_retry_after_ms_and_async_callback(self):
        calls = 0
        sleeps = []
        cb_events = []

        async def _record_sleep(sec):
            sleeps.append(sec)

        async def _on_retry(attempt, exc, sleep_s):
            cb_events.append((attempt, exc.retry_reason, sleep_s))

        @retry_on_rpc_failure(retry_times=5, initial_back_off=0.01, max_back_off=1.0)
        async def rpc_call(self_arg, timeout=None):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise MilvusException.from_status(
                    common_pb2.Status(
                        code=2001,
                        reason="loading collection",
                        retriable=True,
                        extra_info={
                            "retry_after_ms": "400",
                            "retry_reason": "collection_loading",
                        },
                    )
                )
            return "async_ok"

        with patch("pymilvus.decorators.asyncio.sleep", side_effect=_record_sleep):
            result = await rpc_call(None, on_retry=_on_retry)

        assert result == "async_ok"
        assert calls == 3
        assert sleeps == [0.4, 0.4]
        assert cb_events == [
            (1, "collection_loading", 0.4),
            (2, "collection_loading", 0.4),
        ]

    @pytest.mark.asyncio
    async def test_async_does_not_retry_input_error(self):
        calls = 0

        @retry_on_rpc_failure(retry_times=3, initial_back_off=0.001)
        async def rpc_call(self_arg):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=1100,
                message="invalid dim",
                is_input_error=True,
                retriable=True,
                extra_info={"is_input_error": "true"},
            )

        with pytest.raises(MilvusException, match="invalid dim"):
            await rpc_call(None)
        assert calls == 1

    @pytest.mark.asyncio
    async def test_async_fails_fast_when_retry_after_exceeds_remaining_timeout(self):
        calls = 0
        mock_sleep = AsyncMock()

        @retry_on_rpc_failure(retry_times=5, initial_back_off=0.01)
        async def rpc_call(self_arg, timeout=None):
            nonlocal calls
            calls += 1
            raise MilvusException(
                code=2001,
                message="resuming",
                retriable=True,
                extra_info={"retry_after_ms": "10000"},
            )

        with patch("pymilvus.decorators.asyncio.sleep", mock_sleep):
            with pytest.raises(MilvusException, match="Retry timeout") as exc_info:
                await rpc_call(None, timeout=0.5)

        assert calls == 1
        mock_sleep.assert_not_called()
        assert exc_info.value.extra_info["retry_after_ms"] == "10000"
