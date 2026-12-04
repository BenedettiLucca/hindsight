import asyncio

import pytest

from hindsight_api.engine.aiohttp_session import UpstreamHTTPError
from hindsight_api.engine.remote_retry import RetryPolicy, acall_with_retry, is_transient_remote_error

TERMINAL_CIRCUIT_OPEN = UpstreamHTTPError(
    503,
    '{"error":{"code":"circuit_open"}}',
    {"X-Hindsight-Circuit-Open": "true"},
    "https://upstream.example/v1/systemone",
)


def test_circuit_open_marker_is_permanent_but_plain_503_is_retryable():
    assert not is_transient_remote_error(TERMINAL_CIRCUIT_OPEN)
    assert is_transient_remote_error(
        UpstreamHTTPError(503, "service unavailable", {}, "https://upstream.example/v1/systemone")
    )


def test_circuit_open_stops_decision_retry_loop_after_one_attempt():
    calls = 0
    policy = RetryPolicy(max_retries=4, initial_backoff=0, max_backoff=0, budget_seconds=1)

    async def fail_open():
        nonlocal calls
        calls += 1
        raise TERMINAL_CIRCUIT_OPEN

    with pytest.raises(UpstreamHTTPError, match="HTTP 503"):
        asyncio.run(
            acall_with_retry(
                fail_open,
                policy=policy,
                budget=policy.new_budget(),
                provider="decision_model:synthetic",
            )
        )

    assert calls == 1


def test_transient_429_keeps_retry_behavior():
    calls = 0
    policy = RetryPolicy(max_retries=2, initial_backoff=0, max_backoff=0, budget_seconds=1)

    async def rate_limit_twice_then_succeed():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise UpstreamHTTPError(429, "rate limited", {}, "https://upstream.example/v1/systemone")
        return "ok"

    result = asyncio.run(
        acall_with_retry(
            rate_limit_twice_then_succeed,
            policy=policy,
            budget=policy.new_budget(),
            provider="decision_model:synthetic",
        )
    )

    assert result == "ok"
    assert calls == 3
