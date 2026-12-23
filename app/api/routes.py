
import logging

from fastapi import APIRouter, HTTPException, UploadFile, File
from google.genai.errors import ServerError, ClientError

from app.api.schemas import (
    AskRequest,
    AskResponse,
    DocumentUploadResponse,
    DocumentListResponse,
)

from app.core.database import get_connection
from app.services.rag import RAGService
from app.services.llm import ExternalGenerationDisabled

from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
    MAX_FILE_SIZE,
)

from app.ingestion.pdf_loader import PDFIngestionError


logger = logging.getLogger(__name__)

router = APIRouter()


# ==========================================
# HEALTH CHECK
# ==========================================

@router.get("/health")
def health_check():

    try:

        with get_connection() as conn:
            conn.execute("SELECT 1").fetchone()

        return {
            "status": "healthy",
            "database": "connected",
        }

    except Exception:

        logger.error("Database health check failed")

        raise HTTPException(
            status_code=503,
            detail="Database is unavailable.",
        )


# ==========================================
# DOCUMENT-SPECIFIC RAG QUESTION ANSWERING
# ==========================================

@router.post(
    "/api/v1/ask",
    response_model=AskResponse,
)
def ask_question(request: AskRequest):

    if not request.question.strip():

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:

        rag = RAGService()

        if request.document_id is None:

            return rag.ask(
                question=request.question,
                top_k=request.top_k,
            )

        return rag.ask(
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
        )

    except ExternalGenerationDisabled:
        raise HTTPException(
            status_code=403,
            detail=(
                "External AI generation is disabled. "
                "Enable it only for approved data."
            ),
        ) from None

    except ServerError as error:

        logger.warning(
            "LLM provider server error: %s",
            error.code,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "AI generation service is temporarily "
                "unavailable. Please try again later."
            ),
        ) from error

    except ClientError as error:

        logger.warning(
            "LLM provider client error: %s",
            error.code,
        )

        if error.code == 429:

            raise HTTPException(
                status_code=429,
                detail=(
                    "AI service rate limit or quota reached. "
                    "Please try again later."
                ),
            ) from error

        raise HTTPException(
            status_code=502,
            detail="AI provider rejected the request.",
        ) from error

    except Exception:

        logger.error("RAG request failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question.",
        )


# ==========================================
# PDF UPLOAD AND INDEXING
# ==========================================

@router.post(
    "/api/v1/documents/upload",
    response_model=DocumentUploadResponse,
)
def upload_document(
    file: UploadFile = File(...),
):

    try:

        content = file.file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="File size exceeds the 10 MB limit.",
            )

        service = DocumentService()

        return service.index_pdf(
            filename=file.filename or "",
            content=content,
        )

    except HTTPException:

        raise

    except DocumentValidationError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except PDFIngestionError as error:

        raise HTTPException(
            status_code=422,
            detail="Unable to extract text from the PDF.",
        ) from error

    except Exception:

        logger.error("Document upload failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the document.",
        )

    finally:

        file.file.close()


# ==========================================
# DOCUMENT LISTING
# ==========================================

@router.get(
    "/api/v1/documents",
    response_model=DocumentListResponse,
)
def list_documents():

    try:

        service = DocumentService()

        documents = service.list_documents()

        return {
            "total_documents": len(documents),
            "documents": documents,
        }

    except Exception:

        logger.error("Document listing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents.",
        )
