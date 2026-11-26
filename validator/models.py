from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


@dataclass(frozen=True)
class Block:
    index: int
    text: str
    start: int
    line: int
    page: int | None
    section: str


@dataclass
class Document:
    text: str
    blocks: list[Block]


@dataclass(frozen=True)
class Requirement:
    id: str
    doc_id: str
    quote: str
    block: Block
    start: int

    kind: Literal["requirement", "acceptance_case", "interface_spec", "example"] = "requirement"

    @property
    def location(self):
        line = self.block.line + self.block.text.count("\n", 0, self.start - self.block.start)
        page = f"стр. {self.block.page}, " if self.block.page else ""
        return f"{self.block.section}, {page}строка {line}"


class Evidence(Schema):
    id: str
    quote: str = Field(min_length=1)


class Assessment(Schema):
    criterion: str
    verdict: Literal["нарушение", "соответствует", "недостаточно данных"]
    severity: Literal["критичная", "существенная", "низкая", "нет"]
    evidence: list[Evidence] = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggestion: str = Field(min_length=1)


def defect(criterion, severity, refs, explanation, suggestion):
    return Assessment(
        criterion=criterion,
        verdict="нарушение",
        severity=severity,
        evidence=[Evidence(id=r.id, quote=r.quote) for r in refs],
        explanation=explanation,
        suggestion=suggestion,
    )
