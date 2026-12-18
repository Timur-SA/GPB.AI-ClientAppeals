"""Сборка и проверка поиска по фрагментам GPB-45."""

import argparse
from pathlib import Path

from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult
from pipeline.retrieval.config import DEFAULT_MODEL, INDEX_PATHS, create_encoder
from pipeline.retrieval.index import HybridSearch, build_index
from pydantic import TypeAdapter


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Первый запуск загружает выбранную модель. После изменения JSONL повторите build.",
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--model", choices=INDEX_PATHS, default=DEFAULT_MODEL)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Подготовить векторный индекс")
    search = commands.add_parser("search", help="Найти разделы документов")
    search.add_argument("query")
    search.add_argument("--product", help="Точное значение product из JSONL, например deposits")
    search.add_argument("--version", help="Редакция документа, например 1.0")
    search.add_argument(
        "--top-k", type=int, default=3, help="Сколько результатов вернуть (по умолчанию 3)"
    )
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Укажите файл чанков через --source. Файл не найден: {args.source}")
    index = args.index or INDEX_PATHS[args.model]
    if args.command == "search" and not index.is_file():
        parser.error("Сначала соберите индекс командой build")
    try:
        encoder = create_encoder(args.model)
        if args.command == "build":
            count = build_index(args.source, index, encoder)
            print(f"Проиндексировано фрагментов: {count}. Индекс: {index}")
            return
        engine = HybridSearch(args.source, index, encoder)
        results = engine.search(
            args.query, product=args.product, version=args.version, top_k=args.top_k
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(TypeAdapter(list[SearchResult]).dump_json(results, indent=2).decode())


if __name__ == "__main__":
    main()
