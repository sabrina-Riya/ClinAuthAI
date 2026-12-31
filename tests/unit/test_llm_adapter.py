"""Invalid model output and API errors."""
from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from helpers import document, note
from src.common.document_templates import FIELD_ORDER
from src.extraction.llm_adapter import (AnthropicAdapter, GeminiAdapter, LLMError,
                                        MockLLMAdapter, OpenAIAdapter, adapter_from_env)
from src.extraction.llm_extractor import LLMExtractor, LLMOutputError

NULL = {"value": None, "status": "missing", "page_number": None, "quote": None}


def reply(**changes) -> str:
    return json.dumps({"fields": {**{n: NULL for n in FIELD_ORDER}, **changes}})


@pytest.mark.parametrize("bad", [
    "not json", "{}", json.dumps({"fields": {}}),
    reply(sex={**NULL, "value": "female"}),
    reply(sex={"value": "female", "status": "explicit", "page_number": 1, "quote": None}),
    reply(sex={"value": ["female"], "status": "explicit", "page_number": 1, "quote": "x"}),
    reply(sex={**NULL, "confidence": 1}),
    reply(diagnosis=NULL),
])
def test_invalid_output_raises(bad: str) -> None:
    with pytest.raises(LLMOutputError):
        LLMExtractor(MockLLMAdapter(bad)).extract(document(note()))


def test_fenced_json_is_accepted() -> None:
    adapter = MockLLMAdapter(f"```json\n{reply()}\n```")
    result = LLMExtractor(adapter).extract(document(note()))
    assert result.information.sex.status == "missing"


def test_env_selection() -> None:
    assert isinstance(adapter_from_env({}), MockLLMAdapter)
    for env in ({"CLINAUTH_LLM_PROVIDER": "other"}, {"CLINAUTH_LLM_PROVIDER": "openai"}):
        with pytest.raises(LLMError):
            adapter_from_env(env)


@pytest.mark.parametrize("cls,payload", [
    (OpenAIAdapter, {"choices": [{"message": {"content": "ok"}}]}),
    (AnthropicAdapter, {"content": [{"type": "text", "text": "ok"}]}),
    (GeminiAdapter, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
])
def test_provider_parsing_and_errors(monkeypatch, cls, payload) -> None:
    adapter = cls("test-model", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps(payload).encode()))
    assert adapter.complete("s", "u") == "ok"
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"{}"))
    with pytest.raises(LLMError):
        adapter.complete("s", "u")

    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("u", 401, "no", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(LLMError, match="HTTP 401") as error:
        adapter.complete("s", "u")
    assert "test-key" not in str(error.value)
