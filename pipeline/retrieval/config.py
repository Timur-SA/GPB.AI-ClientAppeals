from pathlib import Path

from .bge import BGEEncoder
from .dense import E5Encoder, Encoder, User2Encoder

INDEX_PATHS = {
    "small": Path("artifacts/retrieval/e5.npz"),
    "bge": Path("artifacts/retrieval/bge-m3.npz"),
    "user2": Path("artifacts/retrieval/user2-small.npz"),
}
DEFAULT_MODEL = "bge"


def create_encoder(name: str) -> Encoder:
    if name == "small":
        return E5Encoder()
    if name == "bge":
        return BGEEncoder()
    if name == "user2":
        return User2Encoder()
    raise ValueError(f"Неизвестная модель поиска {name!r}. Доступны {', '.join(INDEX_PATHS)}.")
