import logging

from .models import Assessment, Document, Requirement


def normalized(text):
    return " ".join(text.split())


def verify(items: list[Assessment], doc: Document, reqs: list[Requirement]):
    lookup = {r.id: r for r in reqs}
    accepted = []
    for item in items:
        for proof in item.evidence:
            r = lookup.get(proof.id)
            q = normalized(proof.quote)
            if (
                not r
                or not q
                or q not in normalized(r.quote)
                or doc.text[r.start : r.start + len(r.quote)] != r.quote
            ):
                logging.getLogger(__name__).warning(
                    "Отклонено замечание «%s»: цитата не подтверждена для %s.",
                    item.criterion,
                    proof.id,
                )
                break
        else:
            accepted.append(item)
    return accepted
