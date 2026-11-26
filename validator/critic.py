"""Second model pass: a reviewer re-reads the analyst's findings against the whole document."""

from typing import Literal

from .models import Schema
from .review import doc_context, parallel

CHUNK = 30
INSTRUCTION = (
    "Ты рецензент отчёта о статическом ревью требований по ISO/IEC/IEEE 29148:2018 и IEEE 830-1998. "
    "Пиши по-русски. Тебе переданы пронумерованные замечания аналитика. Сверь каждое с полным текстом "
    "документа. Отклони замечание (keep=false), если это ложное срабатывание: документ в другом месте "
    "явно закрывает вопрос, замечание неверно читает текст или требует того, чего нет в стандартах. "
    "Отклони дубль, если более раннее замечание в списке описывает тот же дефект тех же требований. "
    "Для оставленных выставь серьёзность заново: критичная — поведение нельзя однозначно реализовать "
    "или проверить, либо требования противоречат друг другу; существенная — дефект нужно исправить до "
    "разработки; низкая — оформление и стиль. Верни решение для каждого номера с кратким основанием."
)


class Ruling(Schema):
    index: int
    keep: bool
    severity: Literal["критичная", "существенная", "низкая"]
    reason: str


class Rulings(Schema):
    items: list[Ruling]


def critique(findings, client, document, failures):
    """Return (kept findings with recalibrated severity, number dropped)."""
    # Neighbouring findings about the same requirement land in one chunk, so duplicates are visible.
    ordered = sorted(findings, key=lambda a: (a.evidence[0].id, a.criterion))
    chunks = [ordered[i : i + CHUNK] for i in range(0, len(ordered), CHUNK)]
    results = parallel(
        client,
        [
            lambda start=i * CHUNK, part=part: [judge(client, part, start, document, failures)]
            for i, part in enumerate(chunks)
        ],
    )
    kept = [a for part, _ in results for a in part]
    return kept, sum(dropped for _, dropped in results)


def judge(client, part, start, document, failures):
    rows = [
        {
            "index": i,
            "criterion": a.criterion,
            "severity": a.severity,
            "evidence": [e.model_dump() for e in a.evidence],
            "explanation": a.explanation,
        }
        for i, a in enumerate(part)
    ]
    try:
        response = client.request("critic", INSTRUCTION + doc_context(document), rows, Rulings)
    except (ValueError, RuntimeError, OSError) as exc:
        failures.append(
            f"Рецензент: замечания {start + 1}–{start + len(part)} не пересмотрены — {exc}"
        )
        return part, 0
    rulings = {r.index: r for r in response.items}
    kept = []
    for i, a in enumerate(part):
        ruling = rulings.get(i)
        if ruling is None:  # no ruling: keep as is rather than lose a confirmed finding
            kept.append(a)
        elif ruling.keep:
            kept.append(a.model_copy(update={"severity": ruling.severity}))
    return kept, len(part) - len(kept)
