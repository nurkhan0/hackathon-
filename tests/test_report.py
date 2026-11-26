import re

from main import run
from validator.llm import FakeClient


def test_report_structure_and_decision(tmp_path):
    src = tmp_path / "source.md"
    dst = tmp_path / "out" / "report.md"
    src.write_text("# Оплата\n1. Сервис должен вернуть TBD.\n", encoding="utf-8")
    run(src, dst, FakeClient())
    report = dst.read_text(encoding="utf-8")
    assert re.findall(r"^## (\d)\. ", report, re.MULTILINE) == list("123456")
    assert "FakeClient" in report and "строка 2" in report
    assert "Критичных дефектов — 1" in report
    assert "Решение не принимается" in report
    assert "Сервис должен вернуть TBD." in report


def test_confirmed_critical_defect_blocks_even_when_check_is_incomplete(tmp_path):
    class Stub(FakeClient):
        model = "offline-test"

        def request(self, task, *args):
            if task == "review":
                raise RuntimeError("сбой")
            return super().request(task, *args)

    src, dst = tmp_path / "source.md", tmp_path / "report.md"
    src.write_text("# Оплата\n1. Сервис должен вернуть TBD.\n", encoding="utf-8")
    run(src, dst, Stub())
    verdict = dst.read_text(encoding="utf-8").partition("## 6. Итог")[2]
    assert "Начинать разработку и тестирование нельзя" in verdict
    assert "Ревью: R-001" in verdict


def test_pdf_text_layer_and_page_positions(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    from validator.ingest import ingest
    from validator.segment import segment

    path = tmp_path / "source.pdf"
    writer = PdfWriter()
    for text in ["System shall log events.", "System must send alerts."]:
        page = writer.add_blank_page(width=400, height=200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 12 120 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    doc = ingest(path)
    reqs = segment(doc, FakeClient())
    assert [r.block.page for r in reqs] == [1, 2]
    assert reqs[1].quote == "System must send alerts."
    assert all(doc.text[r.start : r.start + len(r.quote)] == r.quote for r in reqs)


def test_contradictions_lead_the_fix_first_list():
    from validator.ingest import parse
    from validator.models import defect
    from validator.report import render
    from validator.segment import segment

    doc = parse(["1. Вернуть 200.\n2. Вернуть 400.\n3. Отправить push."])
    r1, r2, r3 = segment(doc, FakeClient())
    individual = [
        defect("Однозначность", "критичная", [r3], "Неясно", "Уточнить push"),
        defect("Полнота", "существенная", [r1], "Нет", "Дополнить"),
    ]
    collective = [defect("Непротиворечивость", "критичная", [r1, r2], "200 или 400", "Согласовать коды")]
    report = render("doc.md", "offline-test", [r1, r2, r3], individual, collective, {})
    fixes = report.partition("Исправить в первую очередь:")[2].split("\n- ")[1:]
    assert fixes[0].startswith("R-001, R-002 — Согласовать коды")
    assert fixes[1].startswith("R-003 — Уточнить push")
