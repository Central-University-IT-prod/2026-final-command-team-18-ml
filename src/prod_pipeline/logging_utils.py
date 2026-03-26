from __future__ import annotations

import logging
import os


DEFAULT_LOG_LEVEL = "INFO"
NOISY_LOGGERS = (
    "sentence_transformers",
    "transformers",
    "huggingface_hub",
    "hf_xet",
    "urllib3",
    "httpx",
    "httpcore",
)


def _resolve_level(name: str) -> int:
    return getattr(logging, name.upper(), logging.INFO)


def configure_logging() -> None:
    level_name = os.getenv("PROD_PIPELINE_LOG_LEVEL", DEFAULT_LOG_LEVEL).strip() or DEFAULT_LOG_LEVEL
    level = _resolve_level(level_name)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    root_logger.setLevel(level)
    logging.getLogger("prod_pipeline").setLevel(level)
    noisy_level = level if level <= logging.DEBUG else logging.WARNING
    for logger_name in NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(noisy_level)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"prod_pipeline.{name}")
