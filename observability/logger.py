import json
import logging
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # 允许业务代码通过 extra={} 加字段
        extra_fields = [
            "request_id",
            "event",
            "latency_ms",
            "query",
            "retrieved_chunks",
            "reranked_chunks",
            "top_k",
        ]

        for field in extra_fields:
            if hasattr(record, field):
                log_record[field] = getattr(record, field)

        return json.dumps(
            log_record,
            ensure_ascii=False,
        )


def setup_logger(name: str = "enterprise_rag") -> logging.Logger:
    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    logger.addHandler(handler)

    return logger


logger = setup_logger()