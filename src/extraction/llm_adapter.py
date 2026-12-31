"""Pluggable LLM back ends. Keys come from environment variables and are never logged.

CLINAUTH_LLM_PROVIDER = mock (default) | openai | anthropic | gemini
CLINAUTH_LLM_MODEL    = model name (required for real providers)
OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY

Real providers send document text to a third party: use synthetic data only.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping

from src.common.document_templates import FIELD_ORDER

PAGE_BLOCK = re.compile(r'<page number="(\d+)">\n(.*?)\n</page>', re.DOTALL)


class LLMError(Exception):
    """The provider could not be configured or did not return a usable reply."""


class LLMAdapter(ABC):
    name: str

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Return the model's raw text reply."""


class MockLLMAdapter(LLMAdapter):
    """Offline test double, NOT a language model.

    With `response`, returns it unchanged. Otherwise reads only single-line
    "Label: value" statements, so its scores say nothing about any real model.
    """
    name = "mock"
    LABELS = {
        "patient_name": "Patient name", "patient_id": "Patient ID",
        "date_of_birth": "Date of birth", "sex": "Sex",
        "encounter_date": "Most recent encounter date", "encounter_type": "Encounter type",
        "recent_procedure": "Most recent procedure", "bmi": "BMI (latest recorded)",
        "blood_pressure": "Blood pressure (latest recorded)",
        "chief_complaint": "Chief complaint", "symptom_duration": "Symptom duration",
        "snoring": "Snoring history", "witnessed_apneas": "Observed breathing",
        "epworth_score": "Epworth Sleepiness Scale score",
        "previous_treatment": "Previous treatment", "prior_sleep_study": "Prior sleep study",
        "suspected_condition": "Suspected condition", "requested_test": "Requested test"}

    def __init__(self, response: str | None = None) -> None:
        self.response = response

    def complete(self, system: str, user: str) -> str:
        if self.response is not None:
            return self.response
        null = {"value": None, "status": "missing", "page_number": None, "quote": None}
        fields = {name: dict(null) for name in FIELD_ORDER}
        for number, text in PAGE_BLOCK.findall(user):
            for name, label in self.LABELS.items():
                match = re.search(rf"^{re.escape(label)}: (.+)$", text, re.MULTILINE)
                if match and fields[name]["value"] is None:
                    value = match.group(1).rstrip(".")
                    hedged = re.search(r"possibly|may |unclear|approximately|cannot", value)
                    fields[name] = {"value": value, "page_number": int(number),
                                    "status": "uncertain" if hedged else "explicit",
                                    "quote": match.group(0)}
            for name, label in (("active_conditions", "Active conditions on record:"),
                                ("active_medications", "Active medications on record:")):
                match = re.search(rf"^{label}\n+((?:- .+\n*)+)", text, re.MULTILINE)
                if match:
                    fields[name] = {
                        "value": [line[2:] for line in match.group(1).split("\n") if line],
                        "status": "explicit", "page_number": int(number),
                        "quote": match.group(0).strip()}
        return json.dumps({"fields": fields})


class HTTPAdapter(LLMAdapter):
    """Common JSON-over-HTTPS handling for the real providers."""

    def __init__(self, model: str, api_key: str, timeout: float = 60.0,
                 max_tokens: int = 8000) -> None:
        if not model or not api_key:
            raise LLMError(f"{self.name}: model and API key are required")
        self.model, self.timeout, self.max_tokens = model, timeout, max_tokens
        self._api_key = api_key

    def _post(self, url: str, headers: dict[str, str], body: dict) -> dict:
        request = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise LLMError(f"{self.name}: HTTP {error.code}") from error
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            raise LLMError(f"{self.name}: request failed: {error}") from error

    def complete(self, system: str, user: str) -> str:
        try:
            return self._complete(system, user)
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError(f"{self.name}: unexpected response shape") from error

    @abstractmethod
    def _complete(self, system: str, user: str) -> str: ...


class OpenAIAdapter(HTTPAdapter):
    name = "openai"

    def _complete(self, system: str, user: str) -> str:
        data = self._post("https://api.openai.com/v1/chat/completions",
                          {"Authorization": f"Bearer {self._api_key}"},
                          {"model": self.model, "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]})
        return data["choices"][0]["message"]["content"]


class AnthropicAdapter(HTTPAdapter):
    name = "anthropic"

    def _complete(self, system: str, user: str) -> str:
        data = self._post("https://api.anthropic.com/v1/messages",
                          {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
                          {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                           "messages": [{"role": "user", "content": user}]})
        return "".join(b["text"] for b in data["content"] if b["type"] == "text")


class GeminiAdapter(HTTPAdapter):
    name = "gemini"

    def _complete(self, system: str, user: str) -> str:
        data = self._post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {"x-goog-api-key": self._api_key},
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"responseMimeType": "application/json"}})
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


PROVIDERS = {"openai": (OpenAIAdapter, "OPENAI_API_KEY"),
             "anthropic": (AnthropicAdapter, "ANTHROPIC_API_KEY"),
             "gemini": (GeminiAdapter, "GEMINI_API_KEY")}


def adapter_from_env(env: Mapping[str, str] | None = None) -> LLMAdapter:
    env = os.environ if env is None else env
    provider = env.get("CLINAUTH_LLM_PROVIDER", "mock").lower()
    if provider == "mock":
        return MockLLMAdapter()
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown CLINAUTH_LLM_PROVIDER: {provider}")
    adapter, key_name = PROVIDERS[provider]
    return adapter(env.get("CLINAUTH_LLM_MODEL", ""), env.get(key_name, ""))
