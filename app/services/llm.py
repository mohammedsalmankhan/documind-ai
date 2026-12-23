import logging
import os
import time

from pathlib import Path

from dotenv import load_dotenv

from google import genai

from google.genai import errors, types

from app.core.metrics import (
    LLM_REQUESTS,
    LLM_REQUEST_DURATION,
)


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


logger = logging.getLogger(__name__)


# ==========================================
# PROVIDER RELIABILITY CONFIGURATION
# ==========================================

MAX_ATTEMPTS = 3

INITIAL_RETRY_DELAY = 2.0

MAX_RETRY_DELAY = 10.0

RETRY_EXP_BASE = 2.0

RETRY_JITTER = 0.5

REQUEST_TIMEOUT_MS = 30_000

RETRYABLE_STATUS_CODES = [
    500,
    502,
    503,
    504,
]


def build_http_options() -> types.HttpOptions:

    retry_options = types.HttpRetryOptions(
        attempts=MAX_ATTEMPTS,
        initial_delay=INITIAL_RETRY_DELAY,
        max_delay=MAX_RETRY_DELAY,
        exp_base=RETRY_EXP_BASE,
        jitter=RETRY_JITTER,
        http_status_codes=RETRYABLE_STATUS_CODES,
    )

    return types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=retry_options,
    )


class ExternalGenerationDisabled(RuntimeError):
    """External AI processing has not been authorised."""


def external_generation_enabled() -> bool:
    return os.getenv(
        "ALLOW_EXTERNAL_GENERATION", "false"
    ).strip().lower() == "true"


class GeminiLLM:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key or not api_key.strip():

            raise ValueError(
                "Gemini API key is missing."
            )

        self.model = os.getenv(
            "GEMINI_MODEL",
            "",
        ).strip()

        if not self.model:

            raise ValueError(
                "Gemini model is missing."
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=build_http_options(),
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str = "",
        json_mode: bool = False,
    ) -> str:

        if not prompt.strip():

            raise ValueError(
                "Prompt cannot be empty."
            )

        if not external_generation_enabled():
            raise ExternalGenerationDisabled(
                "External AI generation is disabled."
            )

        config_options = {
            "system_instruction": system_instruction,
            "temperature": 0.2,
            "max_output_tokens": 2048,
        }

        if json_mode:

            config_options["response_mime_type"] = (
                "application/json"
            )

        start = time.perf_counter()

        outcome = "failed"

        try:

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    **config_options
                ),
            )

            if not response.text:

                raise RuntimeError(
                    "Gemini returned no text."
                )

            outcome = "success"

            logger.info(
                "Gemini generation completed | "
                "model=%s | json_mode=%s | "
                "latency_seconds=%.3f",
                self.model,
                json_mode,
                time.perf_counter() - start,
            )

            return response.text

        except errors.APIError as error:

            if error.code == 429:

                outcome = "rate_limited"

            elif 500 <= error.code < 600:

                outcome = "server_error"

            elif 400 <= error.code < 500:

                outcome = "client_error"

            else:

                outcome = "failed"

            logger.warning(
                "Gemini generation failed | "
                "model=%s | status_code=%s | "
                "latency_seconds=%.3f",
                self.model,
                error.code,
                time.perf_counter() - start,
            )

            raise

        except Exception as error:

            outcome = "failed"

            logger.error(
                "Gemini generation failed | "
                "model=%s | error_type=%s | "
                "latency_seconds=%.3f",
                self.model,
                type(error).__name__,
                time.perf_counter() - start,
            )

            raise

        finally:

            LLM_REQUESTS.labels(
                outcome=outcome
            ).inc()

            LLM_REQUEST_DURATION.labels(
                outcome=outcome
            ).observe(
                time.perf_counter() - start
            )
