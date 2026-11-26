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
