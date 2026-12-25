"""Поток внутри API: отправляет задания в Redis и забирает итоги."""

import logging
from threading import Event, Thread
from typing import Any

from pydantic import ValidationError
from redis import Redis
from redis.exceptions import RedisError

from .messages import RESULTS, JobResult
from .store import JobStore

logger = logging.getLogger(__name__)


class Dispatcher:
    def __init__(self, redis: Any, store: JobStore, *, block_ms: int = 300) -> None:
        self.redis = redis
        self.store = store
        self.block_ms = block_ms
        self._stop = Event()
        self._thread = Thread(target=self._run, name="llm-dispatcher", daemon=True)

    @classmethod
    def from_url(cls, url: str, store: JobStore) -> Dispatcher:
        redis = Redis.from_url(url, decode_responses=True, protocol=2, socket_timeout=5)
        return cls(redis, store)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self.redis.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except RedisError as error:
                # Задания остаются в базе и уйдут в очередь, когда Redis вернётся.
                logger.warning("Redis unavailable: %s", type(error).__name__)
                self._stop.wait(1)
            except Exception:
                logger.exception("LLM dispatcher step failed")
                self._stop.wait(1)

    def step(self) -> None:
        # Срок проверяем первым: он должен работать и без Redis.
        self.store.expire()
        for request_id, stream, payload in self.store.unpublished():
            self.redis.xadd(stream, {"job": payload})
            self.store.mark_published(request_id)
        # Итог удаляется только после записи в базу, поэтому перезапуск API его не теряет.
        for _, messages in self.redis.xread({RESULTS: "0"}, count=100, block=self.block_ms):
            for message_id, fields in messages:
                try:
                    self.store.finish(JobResult.model_validate_json(fields["job"]))
                except KeyError, ValidationError:
                    logger.error("Broken result dropped: %s", message_id)
                self.redis.xdel(RESULTS, message_id)
