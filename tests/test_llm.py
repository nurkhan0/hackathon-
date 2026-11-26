import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from validator.llm import GeminiClient
from validator.segment import Segments


@pytest.mark.parametrize("status", [429, 503])
def test_rate_limit_retry_cache_and_model_isolation(tmp_path, monkeypatch, status):
    class APIError(Exception):
        code = status

    api = ModuleType("google.genai.errors")
    api.APIError = APIError
    monkeypatch.setitem(sys.modules, "google.genai.errors", api)
    calls = []
    pauses = []
    monkeypatch.setattr(time, "sleep", pauses.append)

    def generate(**kwargs):
        calls.append(kwargs)
        if len(calls) <= 2:
            raise APIError()
        return SimpleNamespace(text='{"items":[]}')

    client = GeminiClient.__new__(GeminiClient)
    client.service = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    client.cache_dir = tmp_path
    client.model = "test"
    client.interval = 15
    client.last_request = 0
    for _ in range(2):
        assert not client.request("segment", "Задание", [], Segments).items
    assert len(calls) == 3 and pauses[1::2][:2] == [15, 30]
    assert calls[0]["config"]["temperature"] == 0
    client.model = "test2"
    client.request("segment", "Задание", [], Segments)
    assert len(calls) == 4


def gemini_with_fallback(tmp_path, monkeypatch, failures_by_model):
    class APIError(Exception):
        def __init__(self, code):
            self.code = code

    api = ModuleType("google.genai.errors")
    api.APIError = APIError
    monkeypatch.setitem(sys.modules, "google.genai.errors", api)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = []

    def generate(model, **kwargs):
        calls.append(model)
        queue = failures_by_model.get(model, [])
        if queue:
            raise APIError(queue.pop(0))
        return SimpleNamespace(text='{"items":[]}')

    client = GeminiClient.__new__(GeminiClient)
    client.service = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    client.cache_dir = tmp_path
    client.model = client.primary = "main"
    client.fallbacks = ["lite", "lite2"]
    client.interval = 15
    client.last_request = 0
    return client, calls


def test_overloaded_model_switches_to_fallback_and_stays_there(tmp_path, monkeypatch):
    client, calls = gemini_with_fallback(tmp_path, monkeypatch, {"main": [503, 503]})
    client.request("segment", "Задание", [], Segments)
    client.request("segment", "Другое", [], Segments)
    assert calls == ["main", "main", "lite", "lite"]
    assert client.model == "lite" and "main → lite" in client.label


def test_retired_model_switches_at_once_and_all_down_fails(tmp_path, monkeypatch):
    import pytest

    client, calls = gemini_with_fallback(
        tmp_path, monkeypatch, {"main": [404], "lite": [503, 503], "lite2": [503] * 5}
    )
    with pytest.raises(RuntimeError, match="503"):
        client.request("segment", "Задание", [], Segments)
    assert calls == ["main", "lite", "lite"] + ["lite2"] * 5


def test_preflight_check_reports_working_fallback(tmp_path, monkeypatch):
    client, calls = gemini_with_fallback(tmp_path, monkeypatch, {"main": [503]})

    def generate(model, **kwargs):
        calls.append(model)
        if model == "main":
            error = RuntimeError("busy")
            error.code = 503
            raise error
        return SimpleNamespace(text="ОК")

    client.service = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    client.check()
    assert calls == ["main", "lite"] and client.model == "lite"
