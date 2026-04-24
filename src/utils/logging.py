from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

from .io import ensure_dir


def configure_logger(name: str, log_dir: Union[str, Path], filename: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ensure_dir(log_dir)
    file_handler = logging.FileHandler(Path(log_dir) / filename, encoding="utf-8")
    stream_handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger
