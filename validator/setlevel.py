import re
from collections import defaultdict
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import combinations

from .models import defect
from .review import COLLECTIVE, batch_review, parallel
from .interface import interface_checks, scoped_section

TOPICS = {
    "безопасность": r"безопасн|шифрован|защит|авторизац|bearer",
    "аудит и логирование": r"аудит|журнал|логирован",
    "производительность": r"задержк|в течение|нагрузк|производительност",
    "доступность": r"доступност[ьи]|отказоустойчив|uptime|восстановлени",
    "регуляторика и комплаенс": r"регулятор|комплаенс|закон|нормативн",
    "хранение данных": r"храни|хранен|хранить|удален|ретенц",
    "обработка ошибок": r"ошибк|неуспеш|error|отклон",
    "роли и доступ": r"принадлежност|владел|прав[ао] доступа|авторизац|роли",
    "интеграции": r"процессинг|интеграц|api|событи",
    "локализация": r"локализац|язык|перевод интерфейса|часов\w* пояс",
}
LIMIT = re.compile(
    r"(?P<op>не более|не менее|максимум|минимум|в течение|не позднее|за|составляет|равен|равна|равно)"
    r"\s+(?P<n>\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?|одной|одного|двух|тр[её]х)?\s*"
    r"(?P<unit>секунд\w*|минут\w*|час\w*|дн\w*|день|рубл\w*|тенге|₸|%)",
    re.IGNORECASE,
)
NUMBER = {"одной": 1, "одного": 1, "двух": 2, "трёх": 3, "трех": 3}


def limits(req):
    s = req.quote.casefold()
    for m in LIMIT.finditer(s):
        unit = m["unit"]
        scale = next(
            (
                v
                for k, v in [
                    ("секунд", 1),
                    ("минут", 60),
                    ("час", 3600),
                    ("дн", 86400),
                    ("день", 86400),
                ]
                if unit.startswith(k)
            ),
            None,
        )
        n = m["n"] or "одной"
        value = Decimal("".join(str(NUMBER.get(n, n)).split()).replace(",", ".")) * (scale or 1)
        entity = re.sub(r"[^\w\s]", " ", s[: m.start()] + " " + s[m.end() :])
        key = (
            " ".join(entity.split()),
            "время" if scale else ("KZT" if unit in {"₸", "тенге"} else unit[:3]),
            "мин"
            if m["op"] in {"минимум", "не менее"}
            else "точно"
            if m["op"] in {"равен", "равна", "равно", "составляет"}
            else "макс",
        )
        if key[0]:
            yield key, value


def check_set(reqs, client, failures=None, document=""):
    if not reqs:
        raise ValueError("В документе не выделено требований.")
    all_units = reqs
    out = interface_checks(reqs)
    reqs = [r for r in reqs if r.kind != "example"]
    values = defaultdict(list)
    for r in reqs:
        for key, value in limits(r):
            for other, prior in values[key]:
                if prior != value:
                    out.append(
                        defect(
                            "Непротиворечивость",
                            "критичная",
                            [other, r],
                            "Для одного действия при одинаковых условиях указаны разные нормативы.",
                            "Согласовать единый норматив и обновить обе формулировки.",
                        )
                    )
            values[key].append((r, value))
    for a, b in combinations(reqs, 2):
        x, y = (" ".join(r.quote.casefold().split()) for r in (a, b))
        if x == y or min(len(x), len(y)) >= 28 and SequenceMatcher(None, x, y).ratio() >= 0.84:
            out.append(
                defect(
                    "Модифицируемость",
                    "низкая",
                    [a, b],
                    "Формулировки совпадают или существенно пересекаются.",
                    "Сверить контексты и сослаться на единое правило, если обязательство общее.",
                )
            )
    for term, variant in [(r"\bпуш\w*", r"\bpush\b"), (r"\bлогин\w*", r"имя пользователя")]:
        pair = [
            next((r for r in reqs if re.search(pattern, r.quote, re.IGNORECASE)), None)
            for pattern in (term, variant)
        ]
        if all(pair):
            out.append(
                defect(
                    "Понятность",
                    "низкая",
                    pair,
                    "Встречаются разные обозначения одного понятия.",
                    "Выбрать термин и добавить его в глоссарий.",
                )
            )
    if reqs and not any(
        re.search(
            r"приоритет|важност|критичност|must have|should have|\bP[0-3]\b", r.quote, re.IGNORECASE
        )
        for r in reqs
    ):
        out.append(
            defect(
                "Ранжирование по важности",
                "существенная",
                [reqs[0]],
                "При проверке выделенных пунктов не найдено обозначений приоритета. Приведён пример пункта.",
                "Указать шкалу и присвоить приоритет требованиям.",
            )
        )
    assigned = [r for r in reqs if r.doc_id.startswith("А-")]
    if assigned:
        out.append(
            defect(
                "Трассируемость",
                "низкая",
                assigned[:2],
                "У этих пунктов отсутствуют собственные идентификаторы источника.",
                "Назначить устойчивые ID и использовать их в ссылках на критерии приёмки.",
            )
        )
    batches, coverage = set_batches(all_units)
    out.extend(
        parallel(
            client,
            [
                lambda batch=batch: batch_review(
                    client, batch, COLLECTIVE, "set", failures, document=document
                )
                for batch in batches
            ],
        )
    )
    return out, coverage


def set_batches(reqs):
    groups = defaultdict(list)
    for r in reqs:
        groups[r.block.section].append(r)
    # Attach examples to matching behavior and interface contracts.
    for r in reqs:
        if r.kind == "example":
            nearby = [
                x
                for x in reqs
                if x.kind in {"interface_spec", "requirement"}
                and scoped_section(x) == scoped_section(r)
            ]
            nearby.sort(key=lambda x: (x.kind != "interface_spec", abs(x.start - r.start)))
            if nearby:
                groups[r.id] = [r, *nearby[:10]]
    batches = list(groups.values())
    coverage = {}
    for topic, pattern in TOPICS.items():
        matches = [r for r in reqs if re.search(pattern, r.quote, re.IGNORECASE)]
        coverage[topic] = [r.id for r in matches]
        if len({r.block.section for r in matches}) > 1:
            batches.append(matches)
    for pattern in (r"порог|amount", r"push|пуш", r"\b40[134]\b", r"месяц|январ|феврал"):
        related = [r for r in reqs if re.search(pattern, r.quote, re.IGNORECASE)]
        if related:
            batches.append(related)
    seen = set()
    result = []
    for batch in batches:
        for i in range(0, len(batch), 12):
            chunk = batch[i : i + 12]
            key = tuple(r.id for r in chunk)
            if key not in seen and any(r.kind != "example" for r in chunk):
                seen.add(key)
                result.append(chunk)
    return result, coverage
