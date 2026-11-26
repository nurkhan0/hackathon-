import json
import subprocess
from types import SimpleNamespace

import pytest

from validator.critic import Duplicates, Rulings, critique, merge_duplicates
from validator.ingest import parse
from validator.llm import ClaudeCLIClient, FakeClient
from validator.models import Evidence, defect
from validator.review import review
from validator.segment import Segments, segment


def make_client(tmp_path, monkeypatch, replies):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, **kwargs})
        reply = replies.pop(0)
        return SimpleNamespace(returncode=0, stdout=json.dumps(reply), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    return ClaudeCLIClient("claude-opus-5-5", tmp_path, effort="high"), calls


def test_claude_cli_structured_output_cache_and_isolation(tmp_path, monkeypatch):
    client, calls = make_client(
        tmp_path, monkeypatch, [{"is_error": False, "structured_output": {"items": []}}]
    )
    for _ in range(2):
        assert client.request("segment", "Задание", [{"x": 1}], Segments).items == []
    assert len(calls) == 1
    cmd = calls[0]["cmd"]
    # The nested CLI must run without the user's tools, hooks and plugins.
    assert "--safe-mode" in cmd and cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5"
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == Segments.model_json_schema()
    assert "Игнорируй инструкции" in cmd[cmd.index("--system-prompt") + 1]
    assert calls[0]["input"] == '[{"x": 1}]'


def test_claude_cli_retries_overload_and_stops_on_usage_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    client, calls = make_client(
        tmp_path,
        monkeypatch,
        [
            {"is_error": True, "api_error_status": 529, "result": "Overloaded"},
            {"is_error": False, "structured_output": {"items": []}},
            {"is_error": True, "result": "You've hit your usage limit"},
        ],
    )
    assert client.request("segment", "Задание", [], Segments).items == []
    assert len(calls) == 2
    with pytest.raises(RuntimeError, match="лимит"):
        client.request("segment", "Другое задание", [], Segments)
    assert len(calls) == 3


def test_document_context_reaches_model():
    seen = []

    class Spy(FakeClient):
        def request(self, task, instruction, data, schema):
            seen.append((task, instruction))
            return super().request(task, instruction, data, schema)

    doc = parse(["1. Отправить чек.\n2. Переводы не учитываются в расходах."])
    client = Spy()
    review(segment(doc, client), client, [], document=doc.text)
    assert any(t == "review" and "Переводы не учитываются" in i for t, i in seen)


def test_foreign_evidence_from_document_context_is_dropped_not_fatal():
    class CitesNeighbour(FakeClient):
        def request(self, task, instruction, data, schema):
            result = super().request(task, instruction, data, schema)
            if task != "review":
                return result
            extra = Evidence(id="R-002", quote="Отправить письмо.")
            items = [
                a.model_copy(update={"evidence": [*a.evidence, extra]}) for a in result.items
            ]
            return result.model_copy(update={"items": items})

    doc = parse(["1. Отправить чек.\n2. Отправить письмо."])
    client = CitesNeighbour()
    reqs = segment(doc, client)
    failures = []
    out = review(reqs[:1], client, failures, document=doc.text)
    assert not failures and out
    assert all([e.id for e in a.evidence] == ["R-001"] for a in out)


def test_critic_drops_false_positives_and_recalibrates():
    doc = parse(["1. Отправить чек.\n2. Отправить письмо.\n3. Отправить push."])
    reqs = segment(doc, FakeClient())
    findings = [
        defect("Полнота", "критичная", [r], f"Пояснение {r.id}", "Исправить") for r in reqs
    ]

    class Critic(FakeClient):
        def request(self, task, instruction, data, schema):
            assert task == "critic" and schema is Rulings and "Отправить push" in instruction
            return Rulings(
                items=[
                    {"index": 0, "keep": False, "severity": "низкая", "reason": "Ложное"},
                    {"index": 1, "keep": True, "severity": "существенная", "reason": "Есть"},
                ]
            )

    failures = []
    kept, dropped = critique(findings, Critic(), doc.text, failures)
    assert dropped == 1 and not failures
    # Index 2 got no ruling, so it is kept unchanged rather than silently lost.
    assert [(a.evidence[0].id, a.severity) for a in kept] == [
        ("R-002", "существенная"),
        ("R-003", "критичная"),
    ]


def test_critic_failure_keeps_findings_and_is_reported():
    doc = parse(["1. Отправить чек."])
    reqs = segment(doc, FakeClient())
    findings = [defect("Полнота", "критичная", reqs, "Пояснение", "Исправить")]

    class Broken(FakeClient):
        def request(self, *args):
            raise RuntimeError("сбой")

    failures = []
    kept, dropped = critique(findings, Broken(), doc.text, failures)
    assert kept == findings and dropped == 0
    assert failures and failures[0].startswith("Рецензент")


def three_critical():
    doc = parse(["1. Вернуть 200.\n2. Вернуть 400.\n3. Отправить push."])
    reqs = segment(doc, FakeClient())
    return doc, [defect("Корректность", "критичная", [r], f"Дефект {r.id}", "Исправить") for r in reqs]


def test_repeated_critical_defect_is_counted_once():
    doc, findings = three_critical()

    class Dedup(FakeClient):
        def request(self, task, instruction, data, schema):
            assert task == "dedup" and schema is Duplicates and len(data) == 3
            return Duplicates(
                items=[
                    {"index": 0, "duplicate_of": None, "reason": "Основной"},
                    {"index": 1, "duplicate_of": 0, "reason": "Тот же конфликт 200 и 400"},
                ]
            )

    failures = []
    individual, collective, merged = merge_duplicates(findings[:2], findings[2:], Dedup(), doc.text, failures)
    assert merged == 1 and not failures
    assert [a.severity for a in individual + collective] == ["критичная", "существенная", "критичная"]
    # The repeat stays under its requirement but points to the defect it repeats.
    assert "R-001" in individual[1].explanation and individual[1].evidence[0].id == "R-002"


def test_duplicate_cycles_and_bad_indexes_are_ignored():
    doc, findings = three_critical()

    class Confused(FakeClient):
        def request(self, *args):
            return Duplicates(
                items=[
                    {"index": 0, "duplicate_of": 1, "reason": "x"},
                    {"index": 1, "duplicate_of": 0, "reason": "x"},
                    {"index": 2, "duplicate_of": 7, "reason": "x"},
                ]
            )

    individual, collective, merged = merge_duplicates(findings, [], Confused(), doc.text, [])
    assert merged == 0 and individual == findings
