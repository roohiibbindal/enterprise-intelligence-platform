"""Check that the configured LLM is reachable and answers.

Usage:  python scripts\\check_llm.py
Reads LLM_PROVIDER, LLM_BASE_URL and LLM_MODEL from .env (defaults: Ollama, qwen3.5:2b).
"""

from __future__ import annotations

import logging
import sys

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.llm.client import make_chat_client
from eip.logging_setup import setup_logging

logger = logging.getLogger("check_llm")


def main() -> int:
    setup_logging("check_llm")
    settings = get_settings()
    client = make_chat_client(settings, get_config().llm)
    if client is None:
        logger.info("LLM_PROVIDER=none: answers will show retrieved passages only.")
        return 0
    logger.info(
        "Provider %s at %s, model %s",
        settings.llm_provider,
        settings.llm_base_url,
        settings.llm_model,
    )
    try:
        client.check()
        logger.info("Model is available. Sending a test prompt (the first one loads the model)...")
        result = client.chat([{"role": "user", "content": "Reply with exactly: LLM is working"}])
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    logger.info(
        "Reply: %r in %.1f s (%s tokens/s)", result.text, result.seconds, result.tokens_per_second
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
