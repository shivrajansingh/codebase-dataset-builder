"""
openai_client.py - Thin wrapper around the OpenAI Chat Completions API.

Works with any OpenAI-compatible endpoint (OpenAI, Azure-compatible gateways,
local servers such as Ollama or vLLM) by overriding ``OPENAI_BASE_URL``.

Usage:
    from scripts.openai_client import call_openai

Environment variables (loaded from .env at the project root):
    # Primary API
    OPENAI_API_KEY   (required for LLM mode)
    OPENAI_MODEL     (optional, default: gpt-4o)
    OPENAI_BASE_URL  (optional, default: https://api.openai.com/v1)

    # Fallback API (used after a transient failure on the primary endpoint)
    FALLBACK_OPENAI_API_KEY   (optional)
    FALLBACK_OPENAI_MODEL     (optional, default: gpt-4o-mini)
    FALLBACK_OPENAI_BASE_URL  (optional, default: https://api.openai.com/v1)

The ``openai`` package is imported lazily so the rest of the project (for
example ``--mode heuristic``) works without installing it.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:  # pragma: no cover
    import openai

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 120          # seconds per request
MAX_RETRIES = 3                # max attempts on transient errors
RETRY_BASE_DELAY = 2.0         # seconds; doubles with each retry (exponential backoff)
MAX_TOKENS = 4096              # max tokens in the response

SYSTEM_PROMPT = (
    "You are an expert software engineer and technical writer. "
    "Your job is to generate high-quality question-answer training examples "
    "grounded in source code. Return ONLY valid JSON. No prose, no markdown "
    "fences around the outer JSON."
)


def _import_openai() -> Any:
    try:
        import openai as openai_module
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "The 'openai' package is required for LLM mode. "
            "Install it with 'pip install -r requirements.txt' or run with --mode heuristic."
        ) from exc
    return openai_module


def _get_client(is_fallback: bool = False) -> Optional["openai.OpenAI"]:
    """Create a fresh OpenAI client using environment variables."""
    prefix = "FALLBACK_" if is_fallback else ""
    api_key = os.environ.get(f"{prefix}OPENAI_API_KEY", "").strip()

    if not api_key:
        if is_fallback:
            return None
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Add it to the .env file at the project root "
            "or run with --mode heuristic for offline generation."
        )

    openai_module = _import_openai()
    base_url = os.environ.get(f"{prefix}OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL

    return openai_module.OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=DEFAULT_TIMEOUT,
    )


def _get_model(is_fallback: bool = False, override_model: Optional[str] = None) -> str:
    """Determine which model to use based on fallback status."""
    if not is_fallback and override_model:
        return override_model

    prefix = "FALLBACK_" if is_fallback else ""
    default = "gpt-4o-mini" if is_fallback else DEFAULT_MODEL
    return os.environ.get(f"{prefix}OPENAI_MODEL", "").strip() or default


def _is_transient(openai_module: Any, exc: Exception) -> bool:
    """Return True when *exc* is a rate limit, timeout, connection, or 5xx error."""
    if isinstance(
        exc,
        (
            openai_module.RateLimitError,
            openai_module.APITimeoutError,
            openai_module.APIConnectionError,
        ),
    ):
        return True
    if isinstance(exc, openai_module.APIStatusError):
        status = getattr(exc, "status_code", None)
        return bool(status and status >= 500)
    return False


def call_openai(
    prompt: str,
    model: Optional[str] = None,
    max_tokens: int = MAX_TOKENS,
    temperature: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Send a single-shot prompt to the OpenAI API and return the response text.

    Automatically retries transient failures with exponential backoff and
    switches to the fallback endpoint when one is configured.

    Args:
        prompt: The user prompt.
        model: Override the primary model.
        max_tokens: Maximum tokens in the completion.
        temperature: Sampling temperature (lower = more deterministic).
        sleep: Injectable sleep function (used by tests).

    Returns:
        The raw string content of the assistant message.

    Raises:
        RuntimeError: when all attempts fail.
        EnvironmentError: when the primary API key is missing.
    """
    openai_module = _import_openai()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    has_fallback_key = bool(os.environ.get("FALLBACK_OPENAI_API_KEY", "").strip())
    last_exc: Optional[Exception] = None
    delay = RETRY_BASE_DELAY

    for attempt in range(1, MAX_RETRIES + 1):
        use_fallback = bool(
            attempt > 1
            and last_exc is not None
            and has_fallback_key
            and _is_transient(openai_module, last_exc)
        )

        client_type = "Fallback" if use_fallback else "Primary"
        client = _get_client(is_fallback=use_fallback)
        effective_model = _get_model(is_fallback=use_fallback, override_model=model)

        if client is None:  # pragma: no cover - guarded by has_fallback_key
            raise EnvironmentError("Fallback OpenAI API key is not set.")

        try:
            logger.debug(
                "%s OpenAI request attempt %d/%d - model=%s",
                client_type,
                attempt,
                MAX_RETRIES,
                effective_model,
            )
            response = client.chat.completions.create(
                model=effective_model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content or ""
            logger.debug(
                "%s OpenAI response received (len=%d chars)", client_type, len(content)
            )
            return content

        except openai_module.APIStatusError as exc:
            if not _is_transient(openai_module, exc):
                raise
            logger.warning(
                "%s server error %s (attempt %d/%d). Retrying in %.1fs...",
                client_type, getattr(exc, "status_code", "?"), attempt, MAX_RETRIES, delay,
            )
            last_exc = exc
        except (
            openai_module.RateLimitError,
            openai_module.APITimeoutError,
            openai_module.APIConnectionError,
        ) as exc:
            logger.warning(
                "%s transient error %s (attempt %d/%d). Retrying in %.1fs...",
                client_type, type(exc).__name__, attempt, MAX_RETRIES, delay,
            )
            last_exc = exc

        if attempt < MAX_RETRIES:
            sleep(delay)
            if not use_fallback:
                delay *= 2

    raise RuntimeError(
        f"OpenAI calls failed after {MAX_RETRIES} attempts (primary + fallback)"
    ) from last_exc
