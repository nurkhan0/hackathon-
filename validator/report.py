import subprocess
from collections import defaultdict
from datetime import UTC, datetime, timezone
import re
from collections import Counter
from pathlib import Path

from .review import COLLECTIVE, CRITERIA_BY_KIND


def commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def cell(text):
    return " ".join(text.split()).replace("|", r"\|")


def fenced(text):
    ticks = "`" * max(3, 1 + max((len(x) for x in re.findall(r"`+", text)), default=0))
    return f"{ticks}\n{text}\n{ticks}"


KINDS = {
    "requirement": "Требование",
    "acceptance_case": "Сценарий приёмки",
    "interface_spec": "Спецификация интерфейса",
    "example": "Пример",
}


def unique(items):
    result = {}
    for item in items:
        key = (
            item.criterion,
            item.verdict,
            tuple(sorted((e.id, " ".join(e.quote.split())) for e in item.evidence)),
            item.explanation,
        )
        result.setdefault(key, item)
    return list(result.values())


def render(
    path, model, reqs, individual, collective, coverage, failures=(), review_note=None, usage=None
):
    lookup = {r.id: r for r in reqs}
    collective = unique(collective)
    findings = unique([a for a in individual + collective if a.verdict == "нарушение"])
    critical = [a for a in findings if a.severity == "критичная"]
    lines = [
        "# Отчёт о проверке требований",
        "",
        "## 1. Паспорт прогона",
        "",
        f"- Документ — {cell(str(path))}",
        f"- Дата (UTC) — {datetime.now(UTC):%Y-%m-%d %H:%M:%S}",
        f"- Модель — {cell(model)}",
        f"- Коммит — `{commit()}`",
        *([f"- Рецензент — {review_note}"] if review_note else []),
        *([f"- Запросы — {usage}"] if usage else []),
    ]
    mock = model == "FakeClient"
    if mock:
        lines[:0] = ["ЧЕРНОВИК ИМИТАЦИИ — не для сдачи, семантическое ревью не выполнено", ""]
        lines.append("- Режим имитации. Семантическое ревью требует запуска с Gemini.")
    lines += [
        "",
        "## 2. Нарезка требований",
        "",
        "| ID отчёта | ID документа | Тип | Краткая формулировка |",
        "|---|---|---|---|",
    ]
    for r in reqs:
        short = " ".join(r.quote.split())
        lines.append(
            f"| {r.id} | {r.doc_id} | {KINDS[r.kind]} | {cell(short[:110])}{'…' if len(short) > 110 else ''} |"
        )

    def describe(a):
        lines.append(
            f"- **{cell(a.criterion)}** · {a.verdict} · {a.severity}. {cell(a.explanation)} "
            f"{cell(a.suggestion)}"
        )
        for e in a.evidence:
            r = lookup[e.id]
            index = r.quote.find(e.quote)
            location = r.location
            if index >= 0:
                line = (
                    r.block.line
                    + r.block.text.count("\n", 0, r.start - r.block.start)
                    + r.quote.count("\n", 0, index)
                )
                location = re.sub(r"строка \d+$", f"строка {line}", location)
            lines.extend([f"{r.id}, {location}", "", fenced(e.quote), ""])

    by_id = defaultdict(list)
    for a in individual:
        by_id[a.evidence[0].id].append(a)
    lines += ["", "## 3. Проверка каждого требования", ""]
    if mock:
        for kind, criteria in CRITERIA_BY_KIND.items():
            lines.append(f"- {KINDS[kind]}: недостаточно данных — {', '.join(criteria)}.")
    for r in reqs:
        lines += [
            "",
            f"### {r.id} · {cell(r.doc_id)}",
            "",
            cell(r.location),
            "",
            fenced(r.quote),
            "",
        ]
        if r.kind == "example":
            lines.append("Пример для сверки с контрактом.")
            continue
        assessments = by_id[r.id]
        for a in assessments:
            if not mock or a.verdict == "нарушение":
                describe(a)
        if mock and not any(a.verdict == "нарушение" for a in assessments):
            lines.append("Правила линтера не выявили нарушений.")
    lines += [
        "",
        "## 4. Проверка набора требований",
        "",
        "### Финтех-чек-лист",
        "",
        "Совпадение указывает, где искать требования по теме. Для подтверждения полноты требуется ревью.",
        "",
        "| Тема | Пункты с признаками темы |",
        "|---|---|",
    ]
    for topic, ids in coverage.items():
        lines.append(f"| {topic} | {', '.join(ids) or 'В выделенных требованиях совпадений нет'} |")
    lines += ["", "### Оценка набора", ""]
    if mock:
        lines.append(
            "Семантический вердикт по группам — недостаточно данных. " + ", ".join(COLLECTIVE) + "."
        )
    for a in collective:
        if not mock or a.verdict == "нарушение":
            describe(a)
    counts = Counter(r.kind for r in reqs)
    lines += [
        "",
        "## 5. Сводка",
        "",
        f"- Число требований — {counts['requirement']}",
        *(f"- {label} ({kind}) — {counts[kind]}" for kind, label in KINDS.items()),
        f"- Подтверждённых нарушений — {len(findings)}",
        f"- Критичных дефектов — {len(critical)}",
    ]
    for a in critical:
        lines.append(
            f"  - {a.criterion} ({', '.join(dict.fromkeys(e.id for e in a.evidence))}) — {cell(a.explanation)}"
        )
    lines += ["", "## 6. Итог", ""]
    incomplete = failures or any(
        a.verdict == "недостаточно данных" for a in individual + collective
    )
    if mock:
        lines.append("Решение не принимается.")
    elif critical:
        # Unchecked parts can only add defects, so a confirmed critical one settles "no".
        lines.append(
            f"Начинать разработку и тестирование нельзя: подтверждено критичных дефектов — {len(critical)}."
        )
        if incomplete:
            lines.append("Часть проверки не выполнена, перечень дефектов может быть неполным:")
            lines.extend(f"- {x}" for x in failures or ["есть вердикты «недостаточно данных»"])
    elif incomplete:
        lines.append("Неполная проверка, решение не принимается.")
        lines.append("Упавшие пачки:")
        lines.extend(f"- {x}" for x in failures or ["нет"])
    else:
        lines.append("По правилу допуска начинать разработку и тестирование можно.")
    if findings:
        lines += ["", "Исправить в первую очередь:", ""]
        # Within a severity, contradictions between requirements come first: they block both sides.
        ordered = sorted(
            findings,
            key=lambda a: (
                ["критичная", "существенная", "низкая"].index(a.severity),
                a.criterion != "Непротиворечивость",
            ),
        )
        for a in ordered[:3]:
            lines.append(f"- {', '.join(dict.fromkeys(e.id for e in a.evidence))} — {cell(a.suggestion)}")
    return "\n".join(lines) + "\n"
