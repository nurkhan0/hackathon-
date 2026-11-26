from validator.ingest import parse
from validator.llm import FakeClient
from validator.review import INDIVIDUAL, review
from validator.segment import segment
from validator.setlevel import check_set
from validator.verify import verify


def test_temporal_conflict_preserves_evidence_and_converts_units():
    doc = parse(
        [
            (
                "1. Отправить чек в течение 1 минуты.\n2. Отправить чек в течение 60 секунд.\n"
                "3. Отправить чек в течение 2 минут.\n4. Отправить письмо в течение 8 минут."
            )
        ]
    )
    client = FakeClient()
    reqs = segment(doc, client)
    assessments = review(reqs, client)
    assert len(assessments) == len(reqs) * len(INDIVIDUAL)
    out, coverage = check_set(reqs, client)
    conflicts = [a for a in out if a.severity == "критичная"]
    assert len(conflicts) == 2
    assert all(
        {e.id for e in a.evidence} in ({"R-001", "R-003"}, {"R-002", "R-003"}) for a in conflicts
    )
    assert verify(out, doc, reqs) == out
    assert coverage["производительность"] and not coverage["локализация"]


def test_money_conflict_between_sections():
    doc = parse(["# Основная часть\n1. Порог равен 1 000 тенге.\n# API\n2. Порог равен 500 ₸."])
    client = FakeClient()
    out, _ = check_set(segment(doc, client), client)
    (conflict,) = [a for a in out if a.severity == "критичная"]
    assert [e.id for e in conflict.evidence] == ["R-001", "R-002"]
