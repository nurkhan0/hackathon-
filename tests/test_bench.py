from bench import GOLDEN, score
from validator.ingest import parse
from validator.llm import FakeClient, Usage
from validator.models import defect
from validator.segment import segment


def findings_for(*explanations, severity="критичная"):
    doc = parse(["1. Вернуть ответ."])
    (req,) = segment(doc, FakeClient())
    return [defect("Непротиворечивость", severity, [req], text, "Исправить") for text in explanations]


def test_score_counts_known_defects_and_critical_precision():
    found = findings_for(
        "Неверная сумма описана и как 200 с ERROR, и как 400.",
        "Для чужой карты раздел 403 требует 404.",
        "Шрифт заголовка не указан.",
    ) + findings_for("Не указан Prod URL.", severity="низкая")
    result = score(found)
    assert result["found"] == 3 and result["critical_found"] == 2
    assert result["critical"] == 3 and result["critical_precision"] == 2 / 3
    assert result["hits"]["200 с ERROR против 400"] == "критичная"
    assert result["hits"]["Не указан Prod URL"] == "низкая"
    assert len(result["hits"]) == len(GOLDEN)


def test_usage_accumulates_and_counts_cache_hits():
    usage = Usage()
    usage.add(input_tokens=100, output_tokens=20, cost_usd=0.5)
    usage.add(input_tokens=10, output_tokens=5)
    usage.hit()
    assert (usage.requests, usage.cached, usage.input_tokens, usage.output_tokens) == (2, 1, 110, 25)
    assert usage.cost_usd == 0.5
    usage.add(input_tokens=1_000_000)
    assert usage.summary().startswith("3 к модели, 1 из кэша; токены: вход 1 000 110, выход 25")
    assert FakeClient().usage.requests == 0
