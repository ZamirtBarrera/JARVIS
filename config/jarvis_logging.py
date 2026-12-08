"""Configuración del logging de depuración JARVIS (archivo persistente)."""

from __future__ import annotations

import logging
from pathlib import Path

_LOGGER_NAME = "jarvis"


def setup_jarvis_logging(project_root: Path | None = None) -> logging.Logger:
    """
    Crea ``logs/`` si no existe y registra un handler de archivo en ``jarvis_debug.log``.
    Idempotente si ya hay handlers en el logger ``jarvis``.
    """
    root = project_root or Path(__file__).resolve().parent.parent
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger(_LOGGER_NAME)
    log.setLevel(logging.DEBUG)
    if log.handlers:
        return log

    path = log_dir / "jarvis_debug.log"
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    )
    log.addHandler(fh)
    log.propagate = False
    log.debug("Logging iniciado en %s", path.resolve())
    return log


def get_jarvis_logger() -> logging.Logger:
    """Logger nominal de la app; conviene llamar ``setup_jarvis_logging()`` antes en ``main``."""
    return logging.getLogger(_LOGGER_NAME)
