from collections import Counter

from .models import Assessment, Schema

INDIVIDUAL = (
    "Необходимость",
    "Независимость от реализации",
    "Однозначность",
    "Полнота",
    "Единичность",
    "Реализуемость",
    "Проверяемость",
    "Корректность",
    "Соответствие шаблону",
    "Ранжирование по важности",
    "Модифицируемость",
    "Трассируемость",
)
COLLECTIVE = (
    "Полнота набора",
    "Непротиворечивость",
    "Реализуемость набора",
    "Понятность",
    "Валидируемость",
    "Ранжирование по важности",
    "Трассируемость",
)


class Assessments(Schema):
    items: list[Assessment]


ACCEPTANCE = ("Проверяемость", "Трассируемость")


def evaluate(client, reqs, criteria, task, context=()):
    grouped = task == "set"
    rows = [
        {
            "id": r.id,
            "section": r.block.section,
            "doc_id": r.doc_id,
            "quote": r.quote,
            "kind": r.kind,
        }
        for r in reqs
    ]
    instruction = (
        "Проведи статическое ревью по ISO/IEC/IEEE 29148:2018 и IEEE 830-1998. "
        "Пиши по-русски. Для каждого критерия верни вердикт, серьёзность, "
        "объяснение, исправление и непустую дословную цитату с ID. "
        "Серьёзность для вердиктов без нарушения — нет. Критичная означает, что "
        "нельзя однозначно реализовать или проверить поведение. При нехватке "
        "контекста укажи недостаточно данных. Критерии: " + ", ".join(criteria)
    )
    if grouped:
        instruction += (
            " Оцени группу целиком по каждому критерию. Для противоречия укажи "
            "две разные цитаты с исходными ID и одинаковые условия. Сравни примеры с правилами."
        )
    else:
        instruction += " Для каждого ID верни ровно одну оценку на каждый критерий."
    if context:
        for row in rows:
            row["requirements"] = context
        instruction += " Сопоставь сценарий с указанными требованиями и назови связанный ID в пояснении либо поясни пробел. В доказательстве процитируй проверяемый сценарий."
    items = client.request(task, instruction, rows, Assessments).items
    ids = {r.id for r in reqs}
    seen = Counter()
    for a in items:
        links = {e.id for e in a.evidence}
        if not links <= ids or (not grouped and len(links) != 1):
            raise ValueError("Ответ модели содержит неверную привязку к требованию.")
        if (a.verdict == "нарушение") == (a.severity == "нет"):
            raise ValueError("Серьёзность несовместима с вердиктом.")
        if (
            grouped
            and a.criterion == "Непротиворечивость"
            and a.verdict == "нарушение"
            and len({(e.id, e.quote) for e in a.evidence}) < 2
        ):
            raise ValueError("Для противоречия нужны ссылки на обе стороны.")
        seen[("" if grouped else next(iter(links)), a.criterion)] += 1
    expected = {(rid, c) for rid in ([""] if grouped else ids) for c in criteria}
    if set(seen) != expected or (not grouped and any(v != 1 for v in seen.values())):
        raise ValueError("Ответ модели не покрывает запрошенные критерии или содержит лишние.")
    return items


def batch_review(client, batch, criteria, task, failures, context=()):
    try:
        return evaluate(client, batch, criteria, task, context)
    except (ValueError, RuntimeError, OSError):
        if failures is None:
            raise
        failures.append(
            f"{'Набор' if task == 'set' else 'Ревью'}: " + ", ".join(r.id for r in batch)
        )
        return []


CRITERIA_BY_KIND = {
    "requirement": INDIVIDUAL,
    "acceptance_case": ACCEPTANCE,
    "interface_spec": ("Полнота", "Однозначность", "Проверяемость"),
}


def review_batches(reqs):
    for kind, criteria in CRITERIA_BY_KIND.items():
        units = [r for r in reqs if r.kind == kind]
        for i in range(0, len(units), 3):
            yield units[i : i + 3], criteria


def review(reqs, client, failures=None):
    context = [{"id": r.id, "quote": r.quote} for r in reqs if r.kind == "requirement"]
    return [
        a
        for batch, criteria in review_batches(reqs)
        for a in batch_review(
            client, batch, criteria, "review", failures, context if criteria == ACCEPTANCE else ()
        )
    ]
