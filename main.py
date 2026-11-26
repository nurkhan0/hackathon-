import argparse
import os
import re
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

from validator.ingest import ingest
from validator.lint import lint
from validator.llm import FakeClient, GeminiClient
from validator.report import render
from validator.review import review, review_batches
from validator.segment import segment
from validator.setlevel import check_set, set_batches
from validator.verify import verify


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
    if isinstance(client, GeminiClient):
        from validator.segment import structural_kind

        baseline = segment(doc, FakeClient())
        requests = (
            ceil(sum(structural_kind(b) == "prose" for b in doc.blocks) / 20)
            + len(list(review_batches(baseline)))
            + len(set_batches(baseline)[0])
        )
        print(
            f"Оценка без кэша: около {requests} запросов; примерно {ceil(max(0, requests - 1) * 15 / 60)} мин "
            "на паузы по 15 секунд плюс время ответа модели.",
            flush=True,
        )
    reqs = segment(doc, client, failures)
    if not reqs:
        raise ValueError("В документе не выделено требований.")
    individual = [a for r in reqs for a in lint(r)] + review(reqs, client, failures)
    collective, coverage = check_set(reqs, client, failures)
    verified = verify(individual, doc, reqs)
    verified_set = verify(collective, doc, reqs)
    if len(verified) + len(verified_set) != len(individual) + len(collective):
        failures.append("Проверка доказательств: отклонены оценки с неподтверждёнными цитатами")
    report = render(
        source,
        client.model,
        reqs,
        verified,
        verified_set,
        coverage,
        failures,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as tmp:
        tmp.write(report)
    os.replace(tmp.name, target)


def main():
    parser = argparse.ArgumentParser(description="Статическая проверка требований")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--check-llm", action="store_true")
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
            model = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash"
            if args.check_llm:
                print(f"Модель — {model}", flush=True)
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise ValueError("Нет ключа. Задайте GEMINI_API_KEY в .env или окружении.")
            client = GeminiClient(key, model, root / ".cache")
        if args.check_llm:
            client.check()
            print("Проверка успешна: модель ответила.")
            return
        run(args.input, args.output, client)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Ошибка проверки: {exc}\n")
    print(f"Отчёт записан в {args.output}")


if __name__ == "__main__":
    main()
