import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from .models import Block, Document


def parse(pages: list[str], paginated=False) -> Document:
    blocks = []
    titles = []
    offset = 0
    line = 1
    pending = []

    def flush(page_number):
        if pending:
            start, first, _ = pending[0]
            body = "".join(item[2] for item in pending).rstrip()
            blocks.append(
                Block(
                    len(blocks),
                    body,
                    start,
                    first,
                    page_number if paginated else None,
                    " / ".join(title for _, title in titles) or "Документ",
                )
            )
            pending.clear()

    for number, page in enumerate(pages, 1):
        fenced = ""

        for raw in page.splitlines(keepends=True):
            s = raw.strip()
            heading = re.match(r"^(#{1,6})\s+(.+)", s)
            boundary = re.match(r"^(?:\||[-*+]\s|(?:[\w-]+[.)]|[A-ZА-Я]+-\d+\b|\*\*)\s*|\{)", s)
            plain_heading = re.fullmatch(
                r"(?:[0-9.]+\s+)?(?:функциональные требования|нефункциональные требования|"
                r"критерии при[её]мки|требования к [\w -]+|functional requirements)",
                s,
                re.IGNORECASE,
            )
            fence = re.match(r"^(`{3,}|~{3,})", s)
            if fenced:
                pending.append((offset, line, raw))
                if s.startswith(fenced) and not s.strip(fenced[0]):
                    flush(number)
                    fenced = ""
            elif fence:
                flush(number)
                fenced = fence[1]
                pending.append((offset, line, raw))
            elif heading or plain_heading:
                flush(number)
                level = len(heading[1]) if heading else 2
                while titles and titles[-1][0] >= level:
                    titles.pop()
                titles.append((level, heading[2] if heading else s))
            elif not s or re.fullmatch(r"[-| :]+", s):
                flush(number)
            else:
                if boundary:
                    flush(number)
                pending.append((offset, line, raw))
                if s.startswith("|") or raw.rstrip("\r\n").endswith("  "):
                    flush(number)
            offset += len(raw)
            line += 1
        flush(number)
        offset += 1
        if page.endswith("\n"):
            line += 1
    return Document("\n".join(pages), blocks)


def ingest(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        if not pages or any(not p.strip() for p in pages):
            raise ValueError(
                "В PDF есть страницы без текстового слоя. Нужен PDF с распознанным текстом."
            )
        return parse(pages, True)
    if suffix == ".docx":
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        lines = []
        for item in root.findall(".//w:body/*", ns):

            def content(node):
                return "".join(t.text or "" for t in node.findall(".//w:t", ns))

            if item.tag.endswith("}tbl"):
                for row in item.findall("w:tr", ns):
                    lines.append(
                        "| " + " | ".join(content(c) for c in row.findall("w:tc", ns)) + " |"
                    )
            elif item.tag.endswith("}p"):
                style = item.find("w:pPr/w:pStyle", ns)
                name = style.get("{{{}}}val".format(ns["w"]), "") if style is not None else ""
                level = re.fullmatch(r"Heading([1-6])", name, re.IGNORECASE)
                lines.append(("#" * int(level[1]) + " " if level else "") + content(item))
        return parse(["\n\n".join(lines)])
    if suffix in {".txt", ".md"}:
        return parse([path.read_text(encoding="utf-8-sig")])
    raise ValueError(f"Неподдерживаемый формат {suffix}")
