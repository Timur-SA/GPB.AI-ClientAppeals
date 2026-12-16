"""Лексический индекс Okapi BM25 с положительным IDF."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable

_WORDS = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    [
        "а",
        "в",
        "во",
        "где",
        "для",
        "до",
        "за",
        "и",
        "из",
        "или",
        "как",
        "какой",
        "какая",
        "какие",
        "к",
        "ли",
        "мне",
        "можно",
        "на",
        "о",
        "от",
        "по",
        "при",
        "с",
        "со",
        "то",
        "у",
        "что",
        "это",
        "я",
    ]
)


def tokenize(text: str) -> list[str]:
    words = _WORDS.findall(text.casefold().replace("ё", "е"))
    return [word for word in words if word not in _STOP_WORDS]


def tokenize_trigrams(text: str) -> list[str]:
    """Соседние тройки символов, включая границы каждого слова."""
    grams = []
    for token in tokenize(text):
        marked = f"^{token}$"
        grams.extend(marked[i : i + 3] for i in range(len(marked) - 2))
    return grams


class BM25:
    def __init__(self, texts: list[str], tokenizer: Callable[[str], list[str]] = tokenize) -> None:
        self.tokenizer = tokenizer
        counts = [Counter(tokenizer(text)) for text in texts]
        average_length = sum(row.total() for row in counts) / len(counts)
        document_frequency = Counter(term for row in counts for term in row)

        # Для заданного корпуса вклад слова в оценку документа постоянен.
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        k1, b = 1.2, 0.75
        for index, row in enumerate(counts):
            if not row:
                continue
            length_penalty = k1 * (1 - b + b * row.total() / average_length)
            for term, frequency in row.items():
                df = document_frequency[term]
                idf = math.log1p((len(counts) - df + 0.5) / (df + 0.5))
                weight = idf * frequency * (k1 + 1) / (frequency + length_penalty)
                self.postings[term].append((index, weight))

    def scores(self, query: str, candidates: set[int]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(self.tokenizer(query)):
            for index, weight in self.postings.get(term, []):
                if index in candidates:
                    scores[index] += weight
        return dict(scores)
