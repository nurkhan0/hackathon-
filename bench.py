"""Compare models on one document: known defects found, requests, tokens, cost and time.

python bench.py --configs sonnet-high,haiku-high   # run and save reports/bench/<name>.{md,json}
python bench.py --table                             # rebuild reports/benchmark.md from saved runs
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from main import run
from validator.llm import ClaudeCLIClient, GeminiClient
from validator.report import unique

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "bench"
TABLE = ROOT / "reports" / "benchmark.md"

CONFIGS = {
    "opus-high": ("claude-cli", "claude-opus-5-5", "high"),
    "sonnet-high": ("claude-cli", "claude-sonnet-5-5", "high"),
    "haiku-high": ("claude-cli", "claude-haiku-5-5", "high"),
    "gemini-3.5-flash-lite": ("gemini", "gemini-3.5-flash-lite", None),
    "gemini-3.1-flash-lite": ("gemini", "gemini-3.1-flash-lite", None),
    "gemma-4-31b": ("gemini", "gemma-4-31b-it", None),
}

# Known defects of docs/requirements.md. shortcut: keyword patterns over the finding's explanation,
# not a semantic judge; good enough to compare runs on this document, replace for other documents.
GOLDEN = {
    "Стык месяцев: дата совершения или проведения": (r"23:58|00:03|стык", r"совершени|проведени"),
    "Ф-3 (один push) против Ф-4 (независимо от истории)": (
        r"Ф-3|один push|одного push|втор\w* push|повторн\w* push|не более одного|максимум один",
        r"Ф-4|независимо от истории",
    ),
    "200 с ERROR против 400": (r"\b200\b", r"ERROR", r"\b400\b"),
    "Нет метода чтения настроек": (
        r"метод\w*\s+чтени|чтени\w*\s+(настро|порог|сумм)|получени\w*\s+(настро|сумм)",
    ),
    "403 против 404": (r"\b403\b", r"\b404\b"),
    "GET для сохранения": (r"\bGET\b", r"сохран|saveLimit|запис|измен"),
    "amount: integer в запросе, string в ответе": (r"amount", r"string", r"integer|целы|числ"),
    "Не указан Prod URL": (r"\bProd\b",),
}
RANK = ["критичная", "существенная", "низкая"]


def matches(finding, patterns):
    return all(re.search(p, finding.explanation, re.IGNORECASE) for p in patterns)


def score(findings):
    violations = [a for a in findings if a.verdict == "нарушение"]
    hits = {}
    for name, patterns in GOLDEN.items():
        severities = [a.severity for a in violations if matches(a, patterns)]
        hits[name] = min(severities, key=RANK.index) if severities else None
    critical = [a for a in violations if a.severity == "критичная"]
    on_target = [a for a in critical if any(matches(a, p) for p in GOLDEN.values())]
    return {
        "violations": len(violations),
        "critical": len(critical),
        "found": sum(v is not None for v in hits.values()),
        "critical_found": sum(v == "критичная" for v in hits.values()),
        "critical_precision": len(on_target) / len(critical) if critical else 0.0,
        "hits": hits,
    }


def build(provider, model, effort):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if provider == "claude-cli":
        return ClaudeCLIClient(model, ROOT / ".cache", effort)
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Нет ключа. Задайте GEMINI_API_KEY в .env или окружении.")
    return GeminiClient(key, model, ROOT / ".cache")  # no fallbacks: measure the model itself


def run_config(name, source):
    client = build(*CONFIGS[name])
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        result, error = run(source, OUT / f"{name}.md", client), None
    except (OSError, ValueError, RuntimeError) as exc:
        result, error = None, str(exc)[:300]
    usage = client.usage
    row = {
        "name": name,
        "model": client.label,
        "seconds": round(time.monotonic() - started),
        "requests": usage.requests,
        "cached": usage.cached,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": round(usage.cost_usd, 4),
        "error": error,
    }
    if result:
        row["requirements"] = sum(r.kind == "requirement" for r in result["reqs"])
        row["failed_batches"] = len(result["failures"])
        row.update(score(unique(result["individual"] + result["collective"])))
    (OUT / f"{name}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name}: {row.get('found', '—')}/{len(GOLDEN)} эталонных дефектов, {error or 'ok'}", flush=True)
    return row


def cell(row, key, fmt="{}"):
    return fmt.format(row[key]) if row.get(key) is not None else "—"


def table():
    rows = [
        json.loads((OUT / f"{n}.json").read_text(encoding="utf-8"))
        for n in CONFIGS
        if (OUT / f"{n}.json").exists()
    ]
    lines = [
        "# Сравнение моделей на документе из задания",
        "",
        f"Эталон — {len(GOLDEN)} известных дефектов `docs/requirements.md`. Совпадение ищется по "
        "ключевым словам в пояснении замечания, это грубая автоматическая мера. «Точность критичных» — "
        "доля критичных замечаний, которые относятся к эталонным дефектам. Время и затраты при ответах "
        "из кэша не измеряются.",
        "",
        "| Вариант | Модель | Время, мин | Запросы (кэш) | Токены вход / выход | Стоимость по прайсу | "
        "Требований | Нарушений | Критичных | Эталон найден | Эталон критичным | Точность критичных | "
        "Сбоев пачек |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        measured = r["requests"] > 0
        lines.append(
            f"| {r['name']} | {r['model']} | {round(r['seconds'] / 60, 1) if measured else 'кэш'} | "
            f"{r['requests']} ({r['cached']}) | "
            + f"{r['input_tokens']:,} / {r['output_tokens']:,} | ".replace(",", " ")
            + (f"${r['cost_usd']:.2f}" if r["cost_usd"] else ("бесплатно" if measured else "кэш"))
            + f" | {cell(r, 'requirements')} | {cell(r, 'violations')} | {cell(r, 'critical')} | "
            f"{cell(r, 'found')}/{len(GOLDEN)} | {cell(r, 'critical_found')}/{len(GOLDEN)} | "
            f"{cell(r, 'critical_precision', '{:.0%}')} | {cell(r, 'failed_batches')} |"
        )
        if r.get("error"):
            lines.append(f"| | Прогон остановлен: {r['error']} | | | | | | | | | | | |")
    lines += ["", "## Какие эталонные дефекты нашла каждая модель", ""]
    lines.append("| Дефект | " + " | ".join(r["name"] for r in rows) + " |")
    lines.append("|---|" + "---|" * len(rows))
    for name in GOLDEN:
        cells = [(r.get("hits") or {}).get(name) or "—" for r in rows]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Таблица записана в {TABLE}")


def main():
    parser = argparse.ArgumentParser(description="Сравнение моделей на одном документе")
    parser.add_argument("--input", type=Path, default=ROOT / "docs/requirements.md")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--table", action="store_true", help="только пересобрать таблицу")
    args = parser.parse_args()
    if not args.table:
        names = [n.strip() for n in args.configs.split(",") if n.strip()]
        unknown = set(names) - set(CONFIGS)
        if unknown:
            parser.error(f"Неизвестные варианты: {', '.join(sorted(unknown))}")
        for name in names:
            run_config(name, args.input)
    table()


if __name__ == "__main__":
    main()
