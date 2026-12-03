import logging
import sys

from src.config import LOG_LEVEL


def configure_logging(level: str = LOG_LEVEL) -> None:
    """Configure consistent structured logging for services and API."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )
