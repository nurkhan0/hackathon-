import json
import re
from collections import defaultdict

from .models import Evidence, defect


def scoped_section(unit):
    parts = unit.block.section.split(" / ")
    for i, part in enumerate(parts):
        if re.search(
            r"^(?:общие параметры|логика работы|особые правила|параметры запроса|query|path|request|response|ответ|статусы|тело запроса|заголовки)",
            part,
            re.I,
        ):
            return tuple(parts[:i])
    return tuple(parts)


def interface_checks(units):
    out = []
    groups = defaultdict(list)

    def add(name, proofs, reason, fix):
        a = defect(name, "существенная", [r for r, _ in proofs], reason, fix)
        a.evidence = [Evidence(id=r.id, quote=q) for r, q in proofs]
        out.append(a)

    for r in units:
        groups[scoped_section(r)].append(r)
        title = r.block.section.split(" / ")[-1]
        heading = re.match(r"(?:(?:HTTP|статус|status)\s+)?([1-5]\d\d)\b", title, re.I)
        code = re.search(
            r"^(?:\*\*)?([1-5]\d\d)\b|(?:возвраща\w*|вернуть|код ответа)\s+(?:код\s+)?([1-5]\d\d)\b",
            r.quote,
            re.I,
        )
        if heading and code and r.kind == "requirement":
            actual = code[1] or code[2]
            if actual != heading[1]:
                add(
                    "Код статуса",
                    [(r, r.quote)],
                    f"В заголовке указан {heading[1]}, в описании — {actual}.",
                    "Согласовать код и поместить описание под соответствующим заголовком.",
                )
    for group in groups.values():
        methods, writes, content, no_body = [], [], [], []
        fields = defaultdict(dict)
        for r in group:
            for line in r.quote.splitlines():
                if re.search(
                    r"(?:REST type|HTTP method|метод|method)[^\n]*\bGET\b|\bcurl\b[^\n]*(?:\s-G\b|--get\b|-X\s+GET\b)",
                    line,
                    re.I,
                ):
                    methods.append((r, line))
                if r.kind != "example" and re.search(
                    r"\b(?:сохранени\w*|сохранить|заменить|создать|удалить)\b", line, re.I
                ):
                    writes.append((r, line))
                if re.search(r"Content-Type\b[^\n]*(?:application|text|multipart)/", line, re.I):
                    content.append((r, line))
                if re.search(
                    r"(?:тело|body)\s+(?:не используется|отсутствует|not used)", line, re.I
                ):
                    no_body.append((r, line))
            if r.kind != "interface_spec":
                continue
            side = (
                "ответ"
                if re.search(r"ответ|response", r.block.section, re.I)
                else "запрос"
                if re.search(r"запрос|request|query|path", r.block.section, re.I)
                else None
            )
            rows = [line for line in r.quote.splitlines() if line.strip().startswith("|")]
            if not side or not rows:
                continue

            def cells(line):
                return [c.strip(" *`").casefold() for c in line.strip().strip("|").split("|")]

            header = cells(rows[0])
            names = [
                i
                for i, c in enumerate(header)
                if c in {"parameter", "параметр", "поле", "field", "name", "имя"}
            ]
            types = [i for i, c in enumerate(header) if c in {"format", "формат", "type", "тип"}]
            if not names or not types:
                continue
            for line in rows[1:]:
                row = cells(line)
                if len(row) > max(names[0], types[0]) and re.search(r"\w", row[names[0]]):
                    fields[row[names[0]]][side] = (row[types[0]], r, line)
        if methods and writes:
            add(
                "Семантика GET",
                [writes[0], *methods],
                "Для операции изменения состояния указан GET.",
                "Согласовать назначение операции, HTTP-метод и пример вызова.",
            )
        if content and no_body:
            add(
                "Тело запроса",
                [content[0], no_body[0]],
                "Заявлен Content-Type при отсутствии тела.",
                "Уточнить контракт тела и необходимость заголовка.",
            )
        for example in group:
            if example.kind != "example":
                continue
            body = example.quote.strip().splitlines()
            if body and re.match(r"^(?:`{3,}|~{3,})", body[0]):
                body = body[1:-1]
            try:
                payload = json.loads("\n".join(body))
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            side = (
                "запрос" if re.search(r"запрос|request", example.block.section, re.I) else "ответ"
            )
            for name, value in payload.items():
                definition = fields.get(name.casefold(), {}).get(side)
                if not definition:
                    continue
                actual = {
                    str: "string",
                    int: "integer",
                    float: "number",
                    bool: "boolean",
                    list: "array",
                    dict: "object",
                }.get(type(value))
                declared, spec, line = definition
                if (
                    declared in {"string", "integer", "number", "boolean", "array", "object"}
                    and actual != declared
                ):
                    if actual == "integer" and declared == "number":
                        continue
                    add(
                        "Пример и контракт",
                        [(example, example.quote), (spec, line)],
                        f"Тип поля {name} в примере расходится с типом {declared} в контракте.",
                        "Согласовать тип в описании и примере.",
                    )
        for name, sides in fields.items():
            if len(sides) == 2:
                a, b = sides["запрос"], sides["ответ"]
                if a[0] != b[0]:
                    add(
                        "Тип поля",
                        [(a[1], a[2]), (b[1], b[2])],
                        f"Поле {name} имеет тип {a[0]} в запросе и {b[0]} в ответе.",
                        "Согласовать тип либо документировать преобразование.",
                    )
    return out
