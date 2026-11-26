import argparse
import os
import re
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

from validator.critic import critique, merge_duplicates
from validator.ingest import ingest
from validator.lint import lint
from validator.llm import ClaudeCLIClient, FakeClient, GeminiClient
from validator.report import render
from validator.review import review, review_batches
from validator.segment import segment
from validator.setlevel import check_set, set_batches
from validator.verify import verify


DEFAULT_FALLBACKS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"


def recheck(individual, collective, client, document, failures):
    """Send confirmed violations to the reviewer pass; other verdicts stay as they are."""
    out, dropped, total = [], 0, 0
    for part in (individual, collective):
        violations = [a for a in part if a.verdict == "нарушение"]
        kept, removed = critique(violations, client, document, failures)
        out.append([a for a in part if a.verdict != "нарушение"] + kept)
        dropped, total = dropped + removed, total + len(violations)
    individual, collective, merged = merge_duplicates(out[0], out[1], client, document, failures)
    note = (
        f"второй проход модели отклонил {dropped} из {total} замечаний и пересмотрел серьёзность; "
        f"повторов критичных дефектов объединено — {merged}"
    )
    return individual, collective, note


def run(source, target, client):
    root = Path(__file__).resolve().parent
    if target.resolve() in {source.resolve(), root / "docs/requirements.md", root / ".env"}:
        raise ValueError("Для отчёта нужен отдельный выходной файл.")
    doc = ingest(source)
    if isinstance(client, FakeClient) and target.exists():
        passport = (
            target.read_text(encoding="utf-8")
            .partition("## 1. Паспорт прогона")[2]
            .split("\n## ", 1)[0]
        )
        model = re.search(r"^- Модель — (.+)$", passport, re.M)
        if model and model[1].strip() != "FakeClient":
            raise ValueError(
                "Выберите отдельный файл для черновика: в паспорте указана реальная модель."
            )
    failures = []
    if not isinstance(client, FakeClient):
        from validator.segment import structural_kind

        baseline = segment(doc, FakeClient())
        requests = (
            ceil(sum(structural_kind(b) == "prose" for b in doc.blocks) / 20)
            + len(list(review_batches(baseline)))
            + len(set_batches(baseline)[0])
        )
        timing = (
            f"примерно {ceil(max(0, requests - 1) * 15 / 60)} мин на паузы по 15 секунд"
            if isinstance(client, GeminiClient)
            else f"до {client.workers} запросов одновременно"
        )
        print(
            f"Оценка без кэша: около {requests} запросов; {timing} плюс время ответа модели. "
            "Рецензент добавит по запросу на каждые 30 замечаний.",
            flush=True,
        )
    reqs = segment(doc, client, failures)
    if not reqs:
        raise ValueError("В документе не выделено требований.")
    individual = [a for r in reqs for a in lint(r)] + review(reqs, client, failures, doc.text)
    collective, coverage = check_set(reqs, client, failures, doc.text)
    verified = verify(individual, doc, reqs)
    verified_set = verify(collective, doc, reqs)
    if len(verified) + len(verified_set) != len(individual) + len(collective):
        failures.append("Проверка доказательств: отклонены оценки с неподтверждёнными цитатами")
    review_note = None
    if not isinstance(client, FakeClient):
        verified, verified_set, review_note = recheck(
            verified, verified_set, client, doc.text, failures
        )
    report = render(
        source,
        client.label,
        reqs,
        verified,
        verified_set,
        coverage,
        failures,
        review_note,
        None if isinstance(client, FakeClient) else client.usage.summary(),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as tmp:
        tmp.write(report)
    os.replace(tmp.name, target)
    return {"reqs": reqs, "individual": verified, "collective": verified_set, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description="Статическая проверка требований")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--check-llm", action="store_true")
    parser.add_argument("--provider", choices=("gemini", "claude-cli"))
    args = parser.parse_args()
    if args.check_llm and (args.mock or args.input or args.output):
        parser.error("--check-llm запускается отдельно.")
    if not args.check_llm and (not args.input or not args.output):
        parser.error("Укажите --input и --output.")
    try:
        if args.mock:
            client = FakeClient()
        else:
            from dotenv import load_dotenv

            root = Path(__file__).resolve().parent
            load_dotenv(root / ".env")
            provider = args.provider or os.environ.get("LLM_PROVIDER") or "gemini"
            if provider == "claude-cli":
                model = os.environ.get("CLAUDE_MODEL") or "claude-opus-5-5"
                effort = os.environ.get("CLAUDE_EFFORT") or "high"
                client = ClaudeCLIClient(model, root / ".cache", effort)
                if args.check_llm:
                    print(f"Модель — {client.label}", flush=True)
            else:
                model = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash"
                if args.check_llm:
                    print(f"Модель — {model}", flush=True)
                key = os.environ.get("GEMINI_API_KEY")
                if not key:
                    raise ValueError("Нет ключа. Задайте GEMINI_API_KEY в .env или окружении.")
                fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS") or DEFAULT_FALLBACKS
                client = GeminiClient(
                    key, model, root / ".cache", fallbacks=[m.strip() for m in fallbacks.split(",") if m.strip()]
                )
        if args.check_llm:
            client.check()
            print(f"Проверка успешна: модель ответила — {client.label}.")
            return
        run(args.input, args.output, client)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Ошибка проверки: {exc}\n")
    print(f"Отчёт записан в {args.output}")


if __name__ == "__main__":
    main()
