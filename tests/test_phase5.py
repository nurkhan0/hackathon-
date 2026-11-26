import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from main import run
from validator.ingest import parse
from validator.interface import interface_checks
from validator.lint import lint
from validator.llm import FakeClient, GeminiClient
from validator.report import fenced
from validator.review import review
from validator.segment import segment
from validator.setlevel import set_batches
from validator.verify import verify


def units(text):
    doc = parse([text])
    return doc, segment(doc, FakeClient())


def test_structural_units_and_example_context():
    doc, items = units("""# API
## Правила
1. Вернуть ключ.
## Критерии приёмки
| Шаг | Результат |
| --- | --- |
| Нажать | Получен ключ |
## Ответ
| Field | Type |
| --- | --- |
| key | string |
| code | integer |

````json
{
  "key": "```"
}
````
""")
    assert [r.kind for r in items] == [
        "requirement",
        "acceptance_case",
        "interface_spec",
        "example",
    ]
    assert all(doc.text[r.start : r.start + len(r.quote)] == r.quote for r in items)
    assert items[-1].quote.count("\n") == 4
    assert len(fenced(items[-1].quote).splitlines()[0]) == 5
    assessments = review(items, FakeClient())
    assert {a.criterion for a in assessments if a.evidence[0].id == items[1].id} == {
        "Проверяемость",
        "Трассируемость",
    }
    assert not any(a.evidence[0].id == items[-1].id for a in assessments)
    assert any(items[2] in b and items[3] in b for b in set_batches(items)[0])


def test_sibling_status_headings_and_contract_findings():
    doc, items = units("""# Контракт
## Общие параметры
| Поле | Значение |
| Метод | GET |
| Цель | Создать запись |
## Параметры запроса
| Field | Type |
| account | integer |
### Request body
Content-Type: application/json
Тело не используется.
## Ответ
| Field | Type |
| account | string |
## Статусы
### 201. Created
**409.** Запись существует.
### 418. Error
Клиенту возвращается 422.
""")
    out = interface_checks(items)
    assert {a.criterion for a in out} == {
        "Код статуса",
        "Семантика GET",
        "Тело запроса",
        "Тип поля",
    }
    assert len(out) == 5
    assert verify(out, doc, items) == out
    assert "201." not in items[-1].block.section
    assert items[-1].block.section.endswith("418. Error")


@pytest.mark.parametrize(
    "text,criterion",
    [
        ("1. Допускаются A, B и далее.", "Открытое перечисление"),
        ("1. Вернуть коды A и т.д.", "Открытое перечисление"),
        ("1. Вернуть коды B и др.", "Открытое перечисление"),
        ("# API\n| Поле | Значение |\n| Адрес | — |", "Плейсхолдер значения"),
        ("# API\n| Поле | Значение |\n| Адрес |  |", "Плейсхолдер значения"),
        ("# API\n| Поле | Значение |\n| Адрес | TBD |", "Плейсхолдер значения"),
        ("1. Ответ передаётся в течение секунды.", "Условия измерения"),
    ],
)
def test_lint_evidence(text, criterion):
    doc, items = units(text)
    findings = [a for r in items for a in lint(r) if a.criterion == criterion]
    assert findings and verify(findings, doc, items) == findings


def test_performance_complete_conditions():
    _, (item,) = units(
        "1. Время отклика p95 на стороне клиента при нагрузке 100 RPS не более 20 мс."
    )
    assert not any(a.criterion == "Условия измерения" for a in lint(item))


@pytest.mark.parametrize("failed", [True, False])
def test_incomplete_review_and_mock_overwrite_guard(tmp_path, failed):
    class Stub(FakeClient):
        model = "offline-test"

        def request(self, task, *args):
            if failed and task == "review":
                raise RuntimeError("сбой")
            return super().request(task, *args)

    src, dst = tmp_path / "in.txt", tmp_path / "report.md"
    src.write_text("1. Отправить чек.")
    run(src, dst, Stub())
    report = dst.read_text()
    assert "Неполная проверка, решение не принимается" in report
    assert ("Ревью: R-001" in report) == failed
    with pytest.raises(ValueError, match="отдельный файл"):
        run(src, dst, FakeClient())
    assert dst.read_text() == report


@pytest.mark.parametrize(
    "code,reason",
    [(400, "Ключ"), (401, "Ключ"), (404, "Модель"), (429, "квота"), (None, "сеть"), (200, "")],
)
def test_single_preflight_call(code, reason):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        if code == 200:
            return SimpleNamespace(text="ОК")
        error = RuntimeError("invalid key: confidential-test-marker")
        error.code = code
        raise error

    client = GeminiClient.__new__(GeminiClient)
    client.model = "offline-test"
    client.service = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    if reason:
        with pytest.raises(RuntimeError, match=reason) as exc:
            client.check()
        assert "confidential-test-marker" not in str(exc.value)
    else:
        client.check()
    assert len(calls) == 1 and calls[0]["model"] == client.model


def test_missing_key_and_missing_sdk(monkeypatch, tmp_path):
    env = dict(
        os.environ, GEMINI_API_KEY="", GEMINI_MODEL="offline-test", PYTHON_DOTENV_DISABLED="1"
    )
    proc = subprocess.run(
        [sys.executable, "main.py", "--check-llm"], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 1 and "Нет ключа" in proc.stderr and "offline-test" in proc.stdout
    monkeypatch.setitem(sys.modules, "google", None)
    with pytest.raises(RuntimeError, match="выполните pip install -r requirements.txt"):
        GeminiClient("test", "offline-test", tmp_path)


def test_json_example_is_evidence_for_contract():
    doc, items = units(
        '# Кошельки\n## Ответ\n| Field | Type |\n| count | integer |\n\n```json\n{"count":"5"}\n```'
    )
    (finding,) = interface_checks(items)
    assert finding.criterion == "Пример и контракт"
    assert {e.id for e in finding.evidence} == {r.id for r in items}
    assert verify([finding], doc, items) == [finding]


def test_estimate_precedes_requests_and_includes_set_batches(tmp_path, capsys):
    class Stub(GeminiClient):
        model = "offline-test"

        def __init__(self):
            self.calls = 0

        def request(self, *args):
            if self.calls == 0:
                assert "около 3 запросов" in capsys.readouterr().out
            self.calls += 1
            return FakeClient().request(*args)

    src, dst = tmp_path / "in.md", tmp_path / "out.md"
    src.write_text("1. Проверить баланс.")
    client = Stub()
    run(src, dst, client)
    # 3 analyst requests plus 1 reviewer request for the lint findings.
    assert client.calls == 4


def test_markdown_uses_literal_quotes(tmp_path):
    src, dst = tmp_path / "in.md", tmp_path / "out.md"
    src.write_text('# API\n## Ответ\n| Header | Value |\n| Quoted | "a&b" |')
    run(src, dst, FakeClient())
    result = dst.read_text()
    assert r'\| Quoted \| "a&b" \|' in result
    assert '\n| Quoted | "a&b" |\n```' in result
    assert (
        result.startswith("ЧЕРНОВИК ИМИТАЦИИ") and "можно" not in result.partition("## 6. Итог")[2]
    )
