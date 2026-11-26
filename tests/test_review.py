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


def test_severity_on_non_violation_is_normalized_not_rejected():
    class SloppyClient(FakeClient):
        def request(self, task, instruction, data, schema):
            result = super().request(task, instruction, data, schema)
            if task == "segment":
                return result
            items = [a.model_copy(update={"severity": "низкая"}) for a in result.items]
            return result.model_copy(update={"items": items})

    doc = parse(["1. Отправить чек в течение 1 минуты."])
    client = SloppyClient()
    failures = []
    out = review(segment(doc, client), client, failures)
    assert not failures
    assert out and all(a.severity == "нет" for a in out)


def test_garbled_multi_item_batch_is_retried_one_by_one():
    class LossyClient(FakeClient):
        def request(self, task, instruction, data, schema):
            result = super().request(task, instruction, data, schema)
            if task != "review" or len(data) == 1:
                return result
            return result.model_copy(update={"items": result.items[:-1]})

    doc = parse(["1. Отправить чек.\n2. Отправить письмо.\n3. Отправить push."])
    client = LossyClient()
    failures = []
    reqs = segment(doc, client)
    out = review(reqs, client, failures)
    assert not failures
    assert len(out) == len(reqs) * len(INDIVIDUAL)


def test_money_conflict_between_sections():
    doc = parse(["# Основная часть\n1. Порог равен 1 000 тенге.\n# API\n2. Порог равен 500 ₸."])
    client = FakeClient()
    out, _ = check_set(segment(doc, client), client)
    (conflict,) = [a for a in out if a.severity == "критичная"]
    assert [e.id for e in conflict.evidence] == ["R-001", "R-002"]
