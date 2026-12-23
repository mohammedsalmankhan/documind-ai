
import os

import requests


DEFAULT_API_URL = "http://127.0.0.1:8000"


class APIClientError(Exception):
    """Raised when communication with the backend fails."""


class APIClient:

    def __init__(self, base_url: str | None = None):

        self.base_url = (
            base_url
            or os.getenv("DOCUMIND_API_URL")
            or DEFAULT_API_URL
        ).rstrip("/")

    # ==========================================
    # INTERNAL HTTP REQUEST HANDLER
    # ==========================================

    def _request(
        self,
        method: str,
        endpoint: str,
        timeout: int = 30,
        **kwargs,
    ) -> dict:

        url = f"{self.base_url}{endpoint}"

        try:

            response = requests.request(
                method=method,
                url=url,
                timeout=timeout,
                **kwargs,
            )

        except requests.exceptions.Timeout as error:

            raise APIClientError(
                "The backend took too long to respond. "
                "Please try again."
            ) from error

        except requests.exceptions.ConnectionError as error:

            raise APIClientError(
                "Unable to connect to DocuMind AI. "
                "Make sure the FastAPI server is running."
            ) from error

        except requests.exceptions.RequestException as error:

            raise APIClientError(
                "Unable to communicate with the backend."
            ) from error

        # Handle unsuccessful HTTP responses
        if not response.ok:

            try:

                detail = response.json().get(
                    "detail",
                    "An unexpected backend error occurred.",
                )

            except (ValueError, AttributeError):

                detail = "An unexpected backend error occurred."

            if isinstance(detail, list):

                detail = "; ".join(
                    item.get("msg", "Invalid request")
                    for item in detail
                    if isinstance(item, dict)
                )

            raise APIClientError(
                f"HTTP {response.status_code}: {detail}"
            )

        # Parse successful JSON response
        try:

            data = response.json()

        except ValueError as error:

            raise APIClientError(
                "The backend returned an invalid response."
            ) from error

        if not isinstance(data, dict):

            raise APIClientError(
                "Unexpected response format."
            )

        return data

    # ==========================================
    # BACKEND HEALTH CHECK
    # ==========================================

    def health_check(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/health",
            timeout=5,
        )

    # ==========================================
    # LIST INDEXED DOCUMENTS
    # ==========================================

    def list_documents(self) -> dict:

        return self._request(
            method="GET",
            endpoint="/api/v1/documents",
            timeout=15,
        )

    # ==========================================
    # UPLOAD PDF DOCUMENT
    # ==========================================

    def upload_document(
        self,
        filename: str,
        content: bytes,
    ) -> dict:

        files = {
            "file": (
                filename,
                content,
                "application/pdf",
            )
        }

        return self._request(
            method="POST",
            endpoint="/api/v1/documents/upload",
            files=files,
            timeout=180,
        )

    # ==========================================
    # ASK DOCUMENT QUESTION
    # ==========================================

    def ask_question(
        self,
        question: str,
        top_k: int = 10,
        document_id: str | None = None,
    ) -> dict:

        payload = {
            "question": question,
            "top_k": top_k,
        }

        if document_id is not None:

            payload["document_id"] = document_id

        return self._request(
            method="POST",
            endpoint="/api/v1/ask",
            json=payload,
            timeout=120,
        )


    # ==========================================
    # PROMETHEUS METRICS
    # ==========================================

    def get_metrics(self) -> str:

        url = f"{self.base_url}/metrics"

        try:

            response = requests.get(
                url,
                timeout=5,
            )

            response.raise_for_status()

        except requests.exceptions.RequestException as error:

            raise APIClientError(
                "Unable to retrieve monitoring metrics."
            ) from error

        content_type = response.headers.get(
            "Content-Type",
            "",
        ).lower()

        if not (
            "text/plain" in content_type
            or "application/openmetrics-text" in content_type
        ):

            raise APIClientError(
                "Unexpected metrics response format."
            )

        if not response.text.strip():

            raise APIClientError(
                "The metrics endpoint returned no data."
            )

        return response.text
