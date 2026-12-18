from pathlib import Path

from .bge import BGEEncoder
from .dense import E5Encoder, Encoder

INDEX_PATHS = {
    "small": Path("artifacts/retrieval/e5.npz"),
    "bge": Path("artifacts/retrieval/bge-m3.npz"),
}
DEFAULT_MODEL = "bge"


def create_encoder(name: str) -> Encoder:
    if name == "small":
        return E5Encoder()
    if name == "bge":
        return BGEEncoder()
    raise ValueError(f"Неизвестная модель поиска {name!r}. Доступны small и bge.")
