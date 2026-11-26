from validator.ingest import parse
from validator.lint import lint
from validator.llm import FakeClient
from validator.models import Evidence, defect
from validator.segment import segment
from validator.verify import verify


def test_lint_independent_rules():
    doc = parse(
        ["1. Выполняется быстро. Сервис должен читать и записывать в Redis, может вернуть TBD."]
    )
    (r,) = segment(doc, FakeClient())
    findings = lint(r)
    assert len(findings) == 7
    assert verify(findings, doc, [r]) == findings


def test_invented_quote_and_wrong_location_are_logged(caplog):
    doc = parse(["1. Проверить  сумму.\n2. Вернуть чек."])
    a, b = segment(doc, FakeClient())
    item = defect("Полнота", "существенная", [a], "Описание", "Правка")
    for q in ["Придуманная цитата", b.quote, "  "]:
        item.evidence = [Evidence(id=a.id, quote=q)]
        assert verify([item], doc, [a, b]) == []
    assert caplog.text.count("цитата не подтверждена") == 3
    item.evidence = [Evidence(id=a.id, quote="Проверить сумму.")]
    assert verify([item], doc, [a, b]) == [item]


def test_objects_joined_with_and_are_not_multiple_actions():
    doc = parse(["1. Вернуть прежнее состояние и результат ERROR."])
    (r,) = segment(doc, FakeClient())
    assert not lint(r)
