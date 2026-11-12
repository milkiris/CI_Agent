import time
from dataclasses import dataclass

from observability.logger import logger


@dataclass
class Timer:
    event: str
    request_id: str | None = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.latency_ms = (
            time.perf_counter() - self.start
        ) * 1000

    def log(self, **extra):
        logger.info(
            f"{self.event} completed",
            extra={
                "event": self.event,
                "request_id": self.request_id,
                "latency_ms": round(self.latency_ms, 2),
                **extra,
            },
        )