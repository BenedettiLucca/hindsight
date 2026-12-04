from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from hindsight_api.engine import llm_trace
from hindsight_api.engine.llm_trace import LLMResponseUsage, LLMTraceRecorder, stash_response_usage
from hindsight_api.engine.llm_wrapper import LLMProvider
from hindsight_api.engine.providers.openai_compatible_llm import (
    OpenAICompatibleLLM,
    _is_openrouter,
    _usage_from_openai_response,
)
from hindsight_api.tracing import GenAIAttributes, LLMSpanRecorder, register_span_recorder, unregister_span_recorder


class _JsonReply(BaseModel):
    ok: bool


def _response(content: str, generation_id: str, cost: float):
    return SimpleNamespace(
        id=generation_id,
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=7,
            total_tokens=19,
            prompt_tokens_details=SimpleNamespace(cached_tokens=2),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=3),
            cost=cost,
        ),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content, tool_calls=None, refusal=None),
            )
        ],
    )


class _CapturingTraceRecorder(LLMTraceRecorder):
    def __init__(self):
        super().__init__(pool_getter=lambda: None, schema_getter=lambda: "public", enabled=True, allowed_scopes=[])
        self.records = []

    def _record_fire_and_forget(self, record):
        self.records.append(record)


def test_openrouter_usage_captures_generation_id_cost_and_attempt():
    response = _response("synthetic response", "gen-synthetic-001", 0.0123)

    usage = _usage_from_openai_response(response, is_openrouter=True, attempt_number=3)

    assert usage.generation_id == "gen-synthetic-001"
    assert usage.cost_usd == pytest.approx(0.0123)
    assert usage.attempt_number == 3
    assert usage.input_tokens == 12
    assert usage.output_tokens == 4
    assert usage.cached_tokens == 2


def test_openrouter_cost_is_read_from_sdk_model_extra():
    response = _response("synthetic response", "gen-synthetic-002", 0.0)
    response.usage.cost = None
    response.usage.model_extra = {"cost": 0.005}

    usage = _usage_from_openai_response(response, is_openrouter=True, attempt_number=1)

    assert usage.cost_usd == pytest.approx(0.005)
    assert usage.generation_id == "gen-synthetic-002"


def test_openrouter_generation_id_survives_missing_usage():
    response = SimpleNamespace(id="gen-synthetic-no-usage", usage=None)

    usage = _usage_from_openai_response(response, is_openrouter=True, attempt_number=1)

    assert usage.generation_id == "gen-synthetic-no-usage"
    assert usage.cost_usd is None
    assert usage.attempt_number == 1


def test_non_openrouter_usage_does_not_keep_openrouter_billing_fields():
    response = _response("synthetic response", "gen-synthetic-other", 0.005)

    usage = _usage_from_openai_response(response)

    assert usage.generation_id is None
    assert usage.cost_usd is None
    assert usage.attempt_number is None
    assert usage.is_openrouter is False


def test_openrouter_detection_covers_provider_and_custom_base_url():
    assert _is_openrouter("openrouter", None)
    assert _is_openrouter("openai", "https://openrouter.ai/api/v1")
    assert not _is_openrouter("openai", "https://api.openai.com/v1")


@pytest.mark.asyncio
async def test_openai_compatible_custom_openrouter_url_requests_usage():
    llm = OpenAICompatibleLLM(
        provider="openai",
        api_key="unused",
        base_url="https://openrouter.ai/api/v1",
        model="synthetic/model",
    )
    create = AsyncMock(return_value=_response("synthetic completion", "gen-synthetic-003", 0.002))
    llm._client.chat.completions.create = create
    usage_token = llm_trace.set_response_usage(None)
    try:
        with patch("hindsight_api.engine.providers.openai_compatible_llm.get_metrics_collector"):
            result = await llm.call(messages=[{"role": "user", "content": "synthetic prompt"}], max_retries=0)
    finally:
        llm_trace.reset_response_usage(usage_token)

    assert result.content == "synthetic completion"
    assert create.call_args.kwargs["usage"] == {"include": True}


@pytest.mark.asyncio
async def test_openrouter_retries_keep_per_attempt_cost_and_never_persist_content(monkeypatch):
    llm = OpenAICompatibleLLM(
        provider="openrouter",
        api_key="unused",
        base_url="",
        model="synthetic/model",
    )
    create = AsyncMock(
        side_effect=[
            _response("not json", "gen-synthetic-101", 0.0012),
            _response('{"ok": true}', "gen-synthetic-102", 0.0034),
        ]
    )
    llm._client.chat.completions.create = create
    recorder = _CapturingTraceRecorder()
    monkeypatch.setattr(llm_trace, "_llm_requests_persistable", lambda: True)
    register_span_recorder(recorder)
    usage_token = llm_trace.set_response_usage(None)
    try:
        with patch("hindsight_api.engine.providers.openai_compatible_llm.get_metrics_collector"):
            result = await llm.call(
                messages=[{"role": "user", "content": "synthetic prompt"}],
                response_format=_JsonReply,
                max_retries=1,
                initial_backoff=0,
                max_backoff=0,
            )
    finally:
        llm_trace.reset_response_usage(usage_token)
        unregister_span_recorder(recorder)

    assert result.content.ok is True
    assert create.await_count == 2
    assert [call.kwargs["usage"] for call in create.call_args_list] == [{"include": True}, {"include": True}]
    assert [record.metadata["attempt_number"] for record in recorder.records] == [1, 2]
    assert [record.metadata["or_generation_id"] for record in recorder.records] == [
        "gen-synthetic-101",
        "gen-synthetic-102",
    ]
    assert [record.metadata["or_cost_usd"] for record in recorder.records] == pytest.approx([0.0012, 0.0034])
    assert all(record.input is None and record.output is None for record in recorder.records)
    assert all(record.input_tokens == 12 for record in recorder.records)


@patch("hindsight_api.tracing.time")
def test_openrouter_otel_span_omits_prompt_and_completion(mock_time):
    mock_time.time_ns.return_value = 1_000_000_000
    span = MagicMock()
    tracer = MagicMock()
    tracer.start_as_current_span.return_value.__enter__.return_value = span
    recorder = LLMSpanRecorder(tracer)

    recorder.record_llm_call(
        provider="openrouter",
        model="synthetic/model",
        scope="synthetic",
        messages=[{"role": "user", "content": "SYNTHETIC_PROMPT_CANARY"}],
        response_content="SYNTHETIC_OUTPUT_CANARY",
        input_tokens=12,
        output_tokens=4,
        duration=0.1,
        trace_metadata={"or_generation_id": "gen-synthetic-otel", "or_cost_usd": 0.002, "attempt_number": 1},
        omit_input_output=True,
    )

    attrs = span.add_event.call_args.kwargs["attributes"]
    span_attrs = {call.args[0]: call.args[1] for call in span.set_attribute.call_args_list}
    assert GenAIAttributes.INPUT_MESSAGES not in attrs
    assert GenAIAttributes.OUTPUT_MESSAGES not in attrs
    assert GenAIAttributes.SYSTEM_INSTRUCTIONS not in attrs
    assert span_attrs["hindsight.llm.or_generation_id"] == "gen-synthetic-otel"
    assert span_attrs["hindsight.llm.or_cost_usd"] == pytest.approx(0.002)
    assert span_attrs["hindsight.llm.attempt_number"] == 1


@pytest.mark.asyncio
async def test_wrapper_error_path_keeps_openrouter_metadata_without_content(monkeypatch):
    provider = LLMProvider(
        provider="openrouter",
        api_key="unused",
        base_url="",
        model="synthetic/model",
    )
    usage = LLMResponseUsage(
        input_tokens=8,
        output_tokens=3,
        generation_id="gen-synthetic-error",
        cost_usd=0.0042,
        attempt_number=2,
        is_openrouter=True,
    )

    async def fail(**_kwargs):
        stash_response_usage(usage)
        raise ValueError("synthetic parse failure")

    provider._provider_impl.call = fail
    recorder = _CapturingTraceRecorder()
    monkeypatch.setattr(llm_trace, "_llm_requests_persistable", lambda: True)
    register_span_recorder(recorder)
    try:
        with pytest.raises(ValueError, match="synthetic parse failure"):
            await provider.call(
                messages=[{"role": "user", "content": "synthetic prompt"}],
                max_retries=0,
            )
    finally:
        unregister_span_recorder(recorder)

    assert len(recorder.records) == 1
    record = recorder.records[0]
    assert record.status == "error"
    assert record.metadata["or_generation_id"] == "gen-synthetic-error"
    assert record.metadata["or_cost_usd"] == pytest.approx(0.0042)
    assert record.metadata["attempt_number"] == 2
    assert record.input is None and record.output is None
