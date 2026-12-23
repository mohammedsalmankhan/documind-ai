from fastapi import FastAPI, Response

from prometheus_client import CONTENT_TYPE_LATEST

from app.api.routes import router

from app.core.middleware import (
    RequestTracingMiddleware,
)

from app.core.observability import (
    configure_logging,
)

from app.core.metrics import (
    export_metrics,
)


configure_logging()


app = FastAPI(
    title="DocuMind AI",
    description=(
        "Enterprise RAG Intelligence Platform "
        "for document-based question answering."
    ),
    version="0.1.0",
)


app.add_middleware(
    RequestTracingMiddleware
)


app.include_router(router)


@app.get("/")
def root():

    return {
        "application": "DocuMind AI",
        "version": "0.1.0",
        "status": "running",
        "documentation": "/docs",
    }


@app.get(
    "/metrics",
    include_in_schema=False,
)
def metrics():

    return Response(
        content=export_metrics(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        },
    )
