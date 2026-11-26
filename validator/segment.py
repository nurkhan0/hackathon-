import re

from dataclasses import replace

from .models import Document, Requirement, Schema

PREFIX = re.compile(
    r"^\s*(?:[-*+]\s+)?(?:\*\*)?((?:[А-ЯA-Z]+[-‐])?\d+(?:\.\d+)*)(?:[.)]|\s*:|(?=\s|\*\*))\s*(?:\*\*)?\s*",
    re.IGNORECASE,
)
NORM = re.compile(r"\b(?:долж\w*|обяза\w*|shall|must|следует|требуется)\b", re.IGNORECASE)


class Extract(Schema):
    block: int
    quote: str


class Segments(Schema):
    items: list[Extract]


def candidate(block):
    section = block.section.lower()
    s = block.text
    if re.search("ревью требований|согласующих|общие сведения|тестирование требований", section):
        return False
    if re.fullmatch(r"\*{0,2}\d+\*{0,2}", s):
        return False
    return bool(
        PREFIX.match(s)
        or NORM.search(s)
        or re.search(
            "функциональные требования|требования к (?:данным|интеграции)|критерии приемки|"
            "параметры запроса|request body|ответ|статусы|дизайн процесса",
            section,
        )
        and s.lower() != "или"
    )


def structural_kind(b):
    text = b.text.lstrip()
    section = b.section.casefold()
    if text.startswith(("```", "~~~", "{")):
        return "example"
    if re.search("ревью требований|согласующих|общие сведения", section):
        return "skip"
    if text.startswith("|"):
        if re.search(r"при[её]мк|acceptance", section):
            return "acceptance_case"
        return "interface_spec"
    if re.search(r"request body|тело запроса|параметры$|заголовки$", section):
        return "interface_spec"
    return "prose"


def segment(doc: Document, client, failures=None) -> list[Requirement]:
    units = []
    prose = []
    for b in doc.blocks:
        kind = structural_kind(b)
        if kind == "skip":
            continue
        if kind == "prose":
            prose.append(b)
            continue
        if kind == "acceptance_case":
            # The first row of each source table contains column names.
            last = doc.blocks[b.index - 1] if b.index else None
            if (
                not last
                or last.section != b.section
                or not last.text.lstrip().startswith("|")
                or re.search(r"\n[ \t]*\n", doc.text[last.start + len(last.text) : b.start])
            ):
                continue
        if kind == "interface_spec" and units:
            prev, prev_kind, _, _ = units[-1]
            gap = doc.text[prev.start + len(prev.text) : b.start]
            if (
                prev_kind == kind
                and prev.section == b.section
                and prev.page == b.page
                and bool(prev.text.lstrip().startswith("|"))
                == bool(b.text.lstrip().startswith("|"))
                and re.fullmatch(r"[\s:|-]*", gap)
                and not re.search(r"\n\s*\n", gap)
            ):
                combined = doc.text[prev.start : b.start + len(b.text)]
                units[-1] = (replace(prev, text=combined), kind, combined, None)
                continue
        units.append((b, kind, b.text, None))
    for i in range(0, len(prose), 20):
        blocks = prose[i : i + 20]
        rows = [
            dict(block=b.index, section=b.section, text=b.text, candidate=candidate(b))
            for b in blocks
        ]
        try:
            answer = client.request(
                "segment",
                "Выдели нормативные утверждения. Верни дословные "
                "непересекающиеся цитаты с номерами блоков.",
                rows,
                Segments,
            )
        except (ValueError, RuntimeError, OSError):
            if failures is None:
                raise
            failures.append(f"Нарезка, строки {blocks[0].line}–{blocks[-1].line}")
            answer = Segments(items=[])
        for b in blocks:
            prefix = PREFIX.match(b.text)
            quotes = {
                x.quote
                for x in answer.items
                if x.block == b.index and x.quote.strip() and x.quote in b.text
            }
            if not quotes and candidate(b):
                quotes = {
                    b.text[prefix.end() :] if prefix and b.text[prefix.end() :].strip() else b.text
                }
            for q in sorted(quotes, key=lambda q: (b.text.index(q), -len(q))):
                # Keep the status label in its evidence, even if the model selects only the description.
                if prefix and re.fullmatch(r"[1-5]\d\d", prefix[1]):
                    q = b.text
                units.append((b, "requirement", q, prefix[1] if prefix else None))
    selected = []
    for b, kind, q, doc_id in sorted(units, key=lambda u: u[0].start + u[0].text.index(u[2])):
        start = b.start + b.text.index(q)
        if selected and start < selected[-1].start + len(selected[-1].quote):
            continue
        n = len(selected) + 1
        selected.append(Requirement(f"R-{n:03}", doc_id or f"А-{n:03}", q, b, start, kind))
    return selected
