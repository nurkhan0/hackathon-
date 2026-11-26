from validator.ingest import parse
from validator.llm import FakeClient
from validator.segment import Extract, Segments, segment


def test_ids_sections_and_exact_offsets():
    doc = parse(
        [
            (
                "# Карты\n## Логика\n1. Проверить сумму.\n## Правила\n1. Проверить карту.\n"
                "## Критерии приемки\n| Исходные условия | Действие |\n| 1 ₸ | Отказать |\n"
                "## Ревью требований\n| Требование должно быть полным | Да / Нет |"
            )
        ]
    )
    reqs = segment(doc, FakeClient())
    assert [r.doc_id for r in reqs] == ["1", "1", "А-003"]
    assert reqs[0].block.section != reqs[1].block.section
    assert [r.id for r in reqs] == ["R-001", "R-002", "R-003"]
    assert all(doc.text[r.start : r.start + len(r.quote)] == r.quote for r in reqs)


def test_llm_can_add_unnumbered_requirement():
    class Client(FakeClient):
        def request(self, *args):
            return Segments(items=[Extract(block=0, quote="Клиент получает чек.")])

    assert segment(parse(["Клиент получает чек."]), Client())[0].quote == "Клиент получает чек."


def test_plain_heading_and_document_id_without_period():
    doc = parse(["Функциональные требования\nREQ-12 Отправить чек.\nREQ-13 Вернуть сдачу."])
    a, b = segment(doc, FakeClient())
    assert (a.doc_id, b.doc_id) == ("REQ-12", "REQ-13")
    assert a.block.section == "Функциональные требования"
