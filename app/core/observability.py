import json
import logging
import sys

from contextvars import ContextVar
from datetime import datetime, timezone


request_id_context: ContextVar[str] = ContextVar(
    "request_id",
    default="-",
)


class JSONFormatter(logging.Formatter):

    def format(self, record):

        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),

            "level": record.levelname,

            "logger": record.name,

            "request_id": request_id_context.get(),

            "message": record.getMessage(),
        }

        allowed_fields = (
            "event",
            "method",
            "route",
            "status_code",
            "duration_ms",
            "outcome",
            "error_type",
            "retrieved_count",
            "citation_count",
            "top_k",
            "document_scoped",
        )

        for field in allowed_fields:

            if hasattr(record, field):

                payload[field] = getattr(
                    record, field
                )

        if record.exc_info:

            payload["exception_type"] = (
                record.exc_info[0].__name__
            )

        return json.dumps(
            payload,
            ensure_ascii=False,
        )


def configure_logging():

    application_logger = logging.getLogger("app")

    application_logger.setLevel(logging.INFO)

    for handler in application_logger.handlers:

        if getattr(
            handler,
            "_documind_handler",
            False,
        ):
            return

    handler = logging.StreamHandler(
        sys.stdout
    )

    handler.setFormatter(
        JSONFormatter()
    )

    handler._documind_handler = True

    application_logger.addHandler(handler)

    application_logger.propagate = False
