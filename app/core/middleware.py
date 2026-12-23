import logging
import time
import uuid

from starlette.datastructures import MutableHeaders

from app.core.observability import (
    request_id_context,
)

from app.core.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS_IN_PROGRESS,
)


logger = logging.getLogger(__name__)


ALLOWED_HTTP_METHODS = {
    "GET",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "HEAD",
    "OPTIONS",
    "TRACE",
    "CONNECT",
}


class RequestTracingMiddleware:

    def __init__(self, app):

        self.app = app

    async def __call__(
        self,
        scope,
        receive,
        send,
    ):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        # Exclude monitoring requests from
        # application traffic statistics.

        if scope.get("path") == "/metrics":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        request_id = uuid.uuid4().hex

        token = request_id_context.set(
            request_id
        )

        start = time.perf_counter()

        status_code = 500

        error_type = None

        HTTP_REQUESTS_IN_PROGRESS.inc()

        async def send_with_request_id(message):

            nonlocal status_code

            if message["type"] == (
                "http.response.start"
            ):

                status_code = message["status"]

                headers = MutableHeaders(
                    scope=message
                )

                headers["X-Request-ID"] = (
                    request_id
                )

            await send(message)

        try:

            await self.app(
                scope,
                receive,
                send_with_request_id,
            )

        except Exception as error:

            error_type = type(error).__name__

            raise

        finally:

            try:

                duration_seconds = (
                    time.perf_counter() - start
                )

                duration_ms = round(
                    duration_seconds * 1000,
                    3,
                )

                route = scope.get("route")

                route_path = getattr(
                    route,
                    "path",
                    "unmatched",
                )

                method = scope["method"]

                if method not in ALLOWED_HTTP_METHODS:

                    method = "OTHER"

                # ==========================
                # PROMETHEUS METRICS
                # ==========================

                HTTP_REQUESTS.labels(
                    method=method,
                    route=route_path,
                    status_code=str(status_code),
                ).inc()

                HTTP_REQUEST_DURATION.labels(
                    method=method,
                    route=route_path,
                ).observe(duration_seconds)

                # ==========================
                # STRUCTURED LOGGING
                # ==========================

                event = {
                    "event": "http_request_completed",

                    "method": method,

                    "route": route_path,

                    "status_code": status_code,

                    "duration_ms": duration_ms,
                }

                if error_type:

                    event["error_type"] = (
                        error_type
                    )

                if status_code >= 500 or error_type:

                    level = logging.ERROR

                elif status_code >= 400:

                    level = logging.WARNING

                else:

                    level = logging.INFO

                logger.log(
                    level,
                    "HTTP request completed",
                    extra=event,
                )

            finally:

                try:

                    HTTP_REQUESTS_IN_PROGRESS.dec()

                finally:

                    request_id_context.reset(
                        token
                    )
